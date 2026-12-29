#!/usr/bin/env python3
"""在 Blender 5.2 Cycles GPU 中按物理种子 + 域随机化 (多光源/PBR污损/3D运动模糊/景深/局部遮挡) 渲染透明背景 3D 装甲板。

用法:
  /home/coffee/blender-5.2.2-linux-x64/blender --background blender/armor_A_B1_red.blend \
      --python tools/blender_render_3d_backfill.py -- --manifest tmp/backfill_3d_check/seeds_manifest.json --samples 24
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Vector


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--adaptive-threshold", type=float, default=0.04)
    p.add_argument("--png-compression", type=int, default=0)
    p.add_argument("--no-crop", action="store_true", help="禁用 crop_to_border（退回整图 RGBA 输出）")
    p.add_argument("--big-blend", type=str, default="", help="大装甲板 blend 路径 (如 blender/armor_big.blend)")
    p.add_argument("--big-prob", type=float, default=0.40, help="no3/no4 采样大装甲板的概率 (默认 0.40 => 60/40 小/大)")
    p.add_argument("--multi-plate-prob", type=float, default=0.0, help="4 板刚体簇绑定概率 (仅装甲板, 无外壳; PlanA3 建议 0.35)")
    p.add_argument("--plan-a3", action="store_true", help="启用 PlanA3 贴纸对比度/亮场馆曝光/电光青蓝灯条随机化")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def setup_gpu(scene, adaptive_threshold: float = 0.04):
    scene.render.engine = "CYCLES"
    scene.render.use_persistent_data = True
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = adaptive_threshold
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        prefs.compute_device_type = backend
        prefs.get_devices()
        found = False
        for d in prefs.devices:
            if d.type == backend:
                d.use = True
                found = True
            else:
                d.use = False
        if found:
            scene.cycles.device = "GPU"
            if backend == "OPTIX":
                scene.cycles.denoiser = "OPTIX"
            print(f"[blender_render_3d] Using Cycles {backend} GPU (denoiser={scene.cycles.denoiser}, persistent=True, max_bounces=4)")
            return
    scene.cycles.device = "CPU"


def kelvin_to_rgb(kelvin: float) -> tuple[float, float, float]:
    """近似将色温 (2500K-10000K) 转为线性 RGB。"""
    temp = max(1000.0, min(kelvin, 40000.0)) / 100.0
    if temp <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(max(temp, 1.0)) - 161.1195681661
        b = 0.0 if temp <= 19.0 else 138.5177312231 * math.log(temp - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * ((temp - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((temp - 60.0) ** -0.0755148492)
        b = 255.0
    srgb = [max(0.0, min(255.0, c)) / 255.0 for c in (r, g, b)]
    return tuple(c ** 2.2 for c in srgb)


def get_armor_anchor_corners(part_obj) -> tuple[list[Vector], Vector]:
    """读取 Part 局部坐标系下 4 个 Armor.KP.* 空物体 (TL, BL, BR, TR) 坐标与中心。"""
    inv_part = part_obj.matrix_world.inverted()
    corners = []
    for tag in ("TL", "BL", "BR", "TR"):
        name = f"Armor.KP.{tag}"
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "EMPTY" or obj.parent != part_obj:
            raise ValueError(f"Expected EMPTY anchor '{name}' parented to '{part_obj.name}'")
        corners.append(inv_part @ obj.matrix_world.translation)
    center = sum(corners, Vector()) / 4.0
    return corners, center


def build_part_to_armor_matrix(center_p: Vector) -> Matrix:
    """Part 局部系 (+X 前, +Y 右, +Z 上) -> Armor PnP 系 (+X 右, +Y 下, +Z 背面)。"""
    R_p2a = Matrix(
        (
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, -1.0, 0.0),
            (-1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
    )
    T_shift = Matrix.Translation(-center_p)
    return R_p2a @ T_shift


def setup_dr_materials(part_obj) -> dict:
    """为装甲板各材质挂载可复用的程序化污损/微纹理节点，返回可控节点句柄。"""
    handles = {}

    # Slot 0: 主体 | 哑光黑 (增加程序化噪点粗糙度扰动 + 轻微凹凸弹丸划痕)
    if len(part_obj.material_slots) > 0 and part_obj.material_slots[0].material:
        mat0 = part_obj.material_slots[0].material
        nt = mat0.node_tree
        bsdf0 = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf0 is not None:
            tex_coord = nt.nodes.new("ShaderNodeTexCoord")
            noise = nt.nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 45.0
            noise.inputs["Detail"].default_value = 6.0
            map_r = nt.nodes.new("ShaderNodeMapRange")
            map_r.inputs["To Min"].default_value = 0.55
            map_r.inputs["To Max"].default_value = 0.85
            bump = nt.nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = 0.03
            bump.inputs["Distance"].default_value = 0.002

            nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
            nt.links.new(noise.outputs["Fac"], map_r.inputs["Value"])
            nt.links.new(map_r.outputs["Result"], bsdf0.inputs["Roughness"])
            nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], bsdf0.inputs["Normal"])
            handles["body"] = {"bsdf": bsdf0, "noise": noise, "map_r": map_r, "bump": bump}

    # Slot 1: 灯罩 | 磨砂透光塑料
    if len(part_obj.material_slots) > 1 and part_obj.material_slots[1].material:
        mat1 = part_obj.material_slots[1].material
        bsdf1 = next((n for n in mat1.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf1 is not None:
            handles["diffuser"] = {"bsdf": bsdf1}

    # Slot 2: A_B1 | 半光塑料贴纸 (在图像纹理与 Principled BSDF 之间插入亮暗/污损混合节点)
    if len(part_obj.material_slots) > 2 and part_obj.material_slots[2].material:
        mat2 = part_obj.material_slots[2].material
        nt = mat2.node_tree
        tex_img = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
        bsdf_sticker = next(
            (n for n in nt.nodes if n.type == "BSDF_PRINCIPLED" and n.inputs["Base Color"].is_linked),
            None,
        )
        if tex_img is not None and bsdf_sticker is not None:
            bc = nt.nodes.new("ShaderNodeBrightContrast")
            mix_dirt = nt.nodes.new("ShaderNodeMix")
            mix_dirt.data_type = "RGBA"
            mix_dirt.blend_type = "MIX"
            tex_coord = nt.nodes.new("ShaderNodeTexCoord")
            dirt_noise = nt.nodes.new("ShaderNodeTexNoise")
            dirt_noise.inputs["Scale"].default_value = 28.0
            dirt_noise.inputs["Detail"].default_value = 8.0
            dirt_ramp = nt.nodes.new("ShaderNodeMapRange")
            dirt_ramp.inputs["From Min"].default_value = 0.55
            dirt_ramp.inputs["From Max"].default_value = 0.82
            dirt_ramp.inputs["To Min"].default_value = 0.0
            dirt_ramp.inputs["To Max"].default_value = 0.15
            dirt_ramp.clamp = True

            # 断开原连接并串入 BrightContrast + Dirt Mix
            for link in list(bsdf_sticker.inputs["Base Color"].links):
                nt.links.remove(link)
            nt.links.new(tex_img.outputs["Color"], bc.inputs["Color"])
            nt.links.new(tex_coord.outputs["Object"], dirt_noise.inputs["Vector"])
            nt.links.new(dirt_noise.outputs["Fac"], dirt_ramp.inputs["Value"])
            nt.links.new(dirt_ramp.outputs["Result"], mix_dirt.inputs["Factor"])
            nt.links.new(bc.outputs["Color"], mix_dirt.inputs["A"])
            mix_dirt.inputs["B"].default_value = (0.04, 0.04, 0.04, 1.0)
            nt.links.new(mix_dirt.outputs["Result"], bsdf_sticker.inputs["Base Color"])
            handles["sticker"] = {
                "tex_img": tex_img,
                "bsdf": bsdf_sticker,
                "bc": bc,
                "dirt_noise": dirt_noise,
                "dirt_ramp": dirt_ramp,
                "mix_dirt": mix_dirt,
            }

    return handles


def randomize_materials(handles: dict, rng: random.Random, plan_a3: bool = False):
    """每帧随机扰动主体黑板、灯罩磨砂和数字贴纸的 PBR 材质与污损参数。"""
    if "body" in handles:
        h = handles["body"]
        val = rng.uniform(0.002, 0.018) if plan_a3 else rng.uniform(0.005, 0.036)
        h["bsdf"].inputs["Base Color"].default_value = (
            val * rng.uniform(0.9, 1.1),
            val * rng.uniform(0.9, 1.1),
            val * rng.uniform(0.95, 1.18),
            1.0,
        )
        r_min = rng.uniform(0.35, 0.72) if plan_a3 else rng.uniform(0.28, 0.65)
        r_max = min(0.96, r_min + rng.uniform(0.12, 0.32))
        h["map_r"].inputs["To Min"].default_value = r_min
        h["map_r"].inputs["To Max"].default_value = r_max
        h["noise"].inputs["Scale"].default_value = rng.uniform(18.0, 90.0)
        h["bsdf"].inputs["Specular IOR Level"].default_value = rng.uniform(0.12, 0.55) if plan_a3 else rng.uniform(0.20, 0.85)
        h["bsdf"].inputs["Coat Weight"].default_value = rng.uniform(0.0, 0.18) if plan_a3 else rng.uniform(0.0, 0.32)
        h["bump"].inputs["Strength"].default_value = rng.uniform(0.0, 0.07)

    if "diffuser" in handles:
        bsdf1 = handles["diffuser"]["bsdf"]
        bsdf1.inputs["Roughness"].default_value = rng.uniform(0.12, 0.55)
        bsdf1.inputs["Specular IOR Level"].default_value = rng.uniform(0.28, 0.85)
        bsdf1.inputs["Coat Weight"].default_value = rng.uniform(0.0, 0.40)

    if "sticker" in handles:
        h = handles["sticker"]
        bsdf2 = h["bsdf"]
        # 抑制贴纸正面镜面过曝（PlanA3 进一步压低底板发灰长尾、拉高数字-底板对比度）
        bsdf2.inputs["Roughness"].default_value = rng.uniform(0.55, 0.90) if plan_a3 else rng.uniform(0.45, 0.85)
        bsdf2.inputs["Specular IOR Level"].default_value = rng.uniform(0.06, 0.28) if plan_a3 else rng.uniform(0.12, 0.42)
        bsdf2.inputs["Coat Weight"].default_value = rng.uniform(0.0, 0.06) if plan_a3 else rng.uniform(0.0, 0.10)
        if plan_a3:
            h["bc"].inputs["Bright"].default_value = rng.uniform(-0.14, 0.02)
            h["bc"].inputs["Contrast"].default_value = rng.uniform(0.06, 0.32)
            h["dirt_ramp"].inputs["To Max"].default_value = rng.uniform(0.0, 0.18)
            dirt_v = rng.uniform(0.008, 0.05)
        else:
            h["bc"].inputs["Bright"].default_value = rng.uniform(-0.10, 0.08)
            h["bc"].inputs["Contrast"].default_value = rng.uniform(-0.12, 0.14)
            h["dirt_ramp"].inputs["To Max"].default_value = rng.uniform(0.0, 0.25)
            dirt_v = rng.uniform(0.015, 0.10)
        h["dirt_noise"].inputs["Scale"].default_value = rng.uniform(15.0, 65.0)
        h["mix_dirt"].inputs["B"].default_value = (dirt_v, dirt_v * 0.96, dirt_v * 0.90, 1.0)


def create_dr_area_lights(scene, count: int = 3) -> list:
    """创建可复用的球壳随机面光池。"""
    lights = []
    for i in range(count):
        ldata = bpy.data.lights.new(name=f"DR_Area_{i}", type="AREA")
        ldata.shape = "RECTANGLE"
        lobj = bpy.data.objects.new(name=f"DR_Area_{i}", object_data=ldata)
        scene.collection.objects.link(lobj)
        lights.append(lobj)
    return lights


def create_dr_occluders(scene):
    """创建可复用的 3D 局部遮挡物：暗色哑光枪管/支架 + 荧光绿 RM 弹丸 (17mm/42mm)。"""
    # 1. 暗色哑光枪管/车体边缘
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.011, depth=0.13, location=(0.0, 0.0, 10.0))
    bar = bpy.context.active_object
    bar.name = "DR_Occluder"
    mat_bar = bpy.data.materials.new(name="DR_Occluder_Mat")
    bsdf_bar = next(n for n in mat_bar.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf_bar.inputs["Base Color"].default_value = (0.012, 0.012, 0.015, 1.0)
    bsdf_bar.inputs["Roughness"].default_value = 0.72
    bsdf_bar.inputs["Metallic"].default_value = 0.10
    bar.data.materials.append(mat_bar)
    bar.hide_render = True

    # 2. 荧光绿 RM 弹丸球体 (基准半径 1.0，渲染时按 17mm r=0.0085m 或 42mm r=0.021m 缩放)
    mat_pellet = bpy.data.materials.new(name="DR_Pellet_Green_Mat")
    bsdf_pellet = next(n for n in mat_pellet.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf_pellet.inputs["Base Color"].default_value = (0.18, 0.95, 0.06, 1.0)
    bsdf_pellet.inputs["Roughness"].default_value = 0.38
    bsdf_pellet.inputs["Metallic"].default_value = 0.0
    if "Emission Color" in bsdf_pellet.inputs:
        bsdf_pellet.inputs["Emission Color"].default_value = (0.22, 1.0, 0.08, 1.0)
    if "Emission Strength" in bsdf_pellet.inputs:
        bsdf_pellet.inputs["Emission Strength"].default_value = 0.6

    pellets = []
    for i in range(2):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=1.0, location=(0.0, 0.0, 10.0))
        sp = bpy.context.active_object
        sp.name = f"DR_Pellet_{i}"
        sp.data.materials.append(mat_pellet)
        sp.hide_render = True
        pellets.append(sp)

    return {"bar": bar, "bar_bsdf": bsdf_bar, "pellets": pellets, "pellet_bsdf": bsdf_pellet}


def configure_motion_blur_keyframes(
    scene,
    part_obj,
    base_matrix: Matrix,
    center_p: Vector,
    rng: random.Random,
) -> dict:
    """分桶清晰/轻模糊/中模糊/重度小陀螺模糊生成 3 帧线性关键帧，保留清晰角点同时覆盖近距高速甩枪粗灯条。"""
    u_mb = rng.random()
    if u_mb < 0.45:
        # 45% 清晰帧：短曝光、低速，灯条与数字均锐利（保护 <35px 与亚像素角点精度）
        t_exp = rng.uniform(0.0003, 0.0008)
        v_mag = rng.uniform(0.0, 1.5)
        omega = rng.uniform(0.0, 5.0) * rng.choice([-1.0, 1.0])
        max_disp = 0.011
    elif u_mb < 0.70:
        # 25% 轻模糊：可见轻微拖影，灯条边界仍完整
        t_exp = rng.uniform(0.0006, 0.0014)
        v_mag = rng.uniform(0.5, 2.2)
        omega = rng.uniform(2.0, 10.0) * rng.choice([-1.0, 1.0])
        max_disp = 0.011
    elif u_mb < 0.85:
        # 15% 中度模糊：肉眼明显有运动感
        t_exp = rng.uniform(0.0010, 0.0020)
        v_mag = rng.uniform(1.0, 2.8)
        omega = rng.uniform(4.0, 14.0) * rng.choice([-1.0, 1.0])
        max_disp = 0.016
    else:
        # 15% 重度小陀螺/甩枪模糊（恢复 v3b 覆盖范围，匹配 5013-5034 近距粗亮灯条形态）
        t_exp = rng.uniform(0.0012, 0.0028)
        v_mag = rng.uniform(1.2, 3.8)
        omega = rng.uniform(8.0, 22.0) * rng.choice([-1.0, 1.0])
        max_disp = 0.026

    # 平移方向 (以水平移动为主，附带少量竖直/前后分量)
    vx_dir = rng.uniform(-1.0, 1.0)
    vy_dir = rng.uniform(-0.35, 0.35)
    vz_dir = rng.uniform(-0.35, 0.35)
    v_dir = Vector((vx_dir, vy_dir, vz_dir))
    v_dir = v_dir.normalized() if v_dir.length > 1e-6 else Vector((1.0, 0.0, 0.0))

    # 绕机器人底盘中心竖直轴旋转 (底盘半径约 0.18~0.28m)
    spin_radius = rng.uniform(0.18, 0.28)
    est_disp = (v_mag + abs(omega) * spin_radius) * t_exp
    if est_disp > max_disp and est_disp > 1e-6:
        scale = max_disp / est_disp
        v_mag *= scale
        omega *= scale

    delta_trans = v_dir * (v_mag * t_exp)
    d_yaw = omega * t_exp
    d_pitch = rng.uniform(-1.5, 1.5) * t_exp
    d_roll = rng.uniform(-1.5, 1.5) * t_exp

    # Part 局部 +X 朝前，因此底盘旋转中心在装甲板后方 (-X 方向) spin_radius 处
    pivot_p = center_p + Vector((-spin_radius, 0.0, 0.0))
    T_to_p = Matrix.Translation(pivot_p)
    T_from_p = Matrix.Translation(-pivot_p)

    part_obj.animation_data_clear()
    part_obj.rotation_mode = "QUATERNION"

    # 清晰桶或极小位移跳过 3D 运动模糊与关键帧插值，节省子帧开销并保护灯条锐度
    use_mb = (u_mb >= 0.45) and (est_disp >= 0.0012)
    if not use_mb:
        loc, rot, sca = base_matrix.decompose()
        part_obj.location = loc
        part_obj.rotation_quaternion = rot
        part_obj.scale = sca
        scene.render.use_motion_blur = False
        scene.frame_set(2)
        bpy.context.view_layer.update()
        return {
            "t_exp_ms": round(t_exp * 1000.0, 3),
            "v_mps": round(v_mag, 3),
            "omega_rads": round(omega, 3),
            "use_mb": False,
            "frame_matrices": {2: base_matrix},
        }

    # shutter=1.0, position='CENTER' @ frame=2 -> 采样 [1.5, 2.5]
    # 因此 frame=1 放 -1.0*delta, frame=2 放 0, frame=3 放 +1.0*delta -> [1.5, 2.5] 总位移恰好等于 delta!
    frame_matrices = {}
    for frame, s in ((1, -1.0), (2, 0.0), (3, 1.0)):
        R_spin = Euler((s * d_roll, s * d_pitch, s * d_yaw), "XYZ").to_matrix().to_4x4()
        M_f = Matrix.Translation(delta_trans * s) @ base_matrix @ T_to_p @ R_spin @ T_from_p
        frame_matrices[frame] = M_f
        loc, rot, sca = M_f.decompose()
        part_obj.location = loc
        part_obj.rotation_quaternion = rot
        part_obj.scale = sca
        part_obj.keyframe_insert(data_path="location", frame=frame)
        part_obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        part_obj.keyframe_insert(data_path="scale", frame=frame)

    # 强制线性插值，保证曝光窗口内匀速运动
    if part_obj.animation_data and part_obj.animation_data.action:
        act = part_obj.animation_data.action
        fcurves = getattr(act, "fcurves", None)
        if fcurves is not None:
            for fc in fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"

    scene.render.use_motion_blur = True
    scene.render.motion_blur_position = "CENTER"
    scene.render.motion_blur_shutter = 1.0
    scene.frame_set(2)
    bpy.context.view_layer.update()

    return {
        "t_exp_ms": round(t_exp * 1000.0, 3),
        "v_mps": round(v_mag, 3),
        "omega_rads": round(omega, 3),
        "use_mb": True,
        "frame_matrices": frame_matrices,
    }


def build_armor_rig(part_obj, scene, prefix: str = "") -> dict:
    """将 Part + LED 子物体 + 4 个 Armor.KP.* 封装为统一 rig，便于大小板切换与 4 板簇复制。"""
    corners_local, center_p = get_armor_anchor_corners(part_obj)
    T_p2a = build_part_to_armor_matrix(center_p)
    leds = [c for c in part_obj.children if c.type == "MESH" and c.name.startswith("LED")]
    return {
        "name": prefix or "small",
        "part": part_obj,
        "leds": leds,
        "corners_local": corners_local,
        "center_p": center_p,
        "T_p2a": T_p2a,
        "clones": [],
    }


def set_rig_visible(rig: dict, visible: bool):
    rig["part"].hide_render = not visible
    for l in rig["leds"]:
        l.hide_render = not visible
    if not visible:
        for cl in rig.get("clones", []):
            cl["part"].hide_render = True
            for l in cl["leds"]:
                l.hide_render = True


def ensure_rig_clones(rig: dict, scene, count: int = 3) -> list[dict]:
    """懒加载创建最多 count 个共享 mesh/材质 的装甲板副本 (仅装甲板, 无外壳)，用于 4 板刚体簇。"""
    clones = rig.setdefault("clones", [])
    while len(clones) < count:
        idx = len(clones) + 1
        p_dup = bpy.data.objects.new(f"{rig['part'].name}_Cl{idx}", rig["part"].data)
        scene.collection.objects.link(p_dup)
        l_dups = []
        for l_orig in rig["leds"]:
            ld = bpy.data.objects.new(f"{l_orig.name}_{rig['name']}_Cl{idx}", l_orig.data)
            scene.collection.objects.link(ld)
            ld.parent = p_dup
            ld.matrix_parent_inverse = l_orig.matrix_parent_inverse.copy()
            ld.location = l_orig.location.copy()
            ld.rotation_euler = l_orig.rotation_euler.copy()
            ld.scale = l_orig.scale.copy()
            ld.hide_render = True
            l_dups.append(ld)
        p_dup.hide_render = True
        clones.append({"part": p_dup, "leds": l_dups})
    return clones


def load_big_armor_rig(big_blend: Path, scene) -> dict:
    """从 armor_big.blend 加载大装甲板 rig，并复用当前场景同名材质以共享 DR 与 LED 节点。"""
    names = ["Part", "LED | 左", "LED | 右", "Armor.KP.TL", "Armor.KP.BL", "Armor.KP.BR", "Armor.KP.TR"]
    existing = set(bpy.data.objects.keys())
    with bpy.data.libraries.load(str(big_blend), link=False) as (data_from, data_to):
        data_to.objects = [n for n in names if n in data_from.objects]
    loaded = [o for o in data_to.objects if o is not None]
    for o in loaded:
        if o.name not in scene.collection.objects:
            scene.collection.objects.link(o)

    part_big = next(o for o in loaded if o.type == "MESH" and not o.name.startswith("LED"))
    leds_big = [o for o in loaded if o.type == "MESH" and o.name.startswith("LED")]
    emps_big = {o.name.split(".")[2][:2]: o for o in loaded if o.type == "EMPTY" and "Armor.KP." in o.name}

    # 重命名避免与小板对象冲突（保留父子关系）
    part_big.name = "Part_Big"
    for i, lo in enumerate(leds_big):
        lo.name = f"LED_Big_{i}"
    for tag, eo in emps_big.items():
        eo.name = f"ArmorBig.KP.{tag}"

    # 共享材质引用（确保 randomize_materials 和 LED em_node 同步生效）
    for slot in part_big.material_slots:
        if slot.material is not None:
            base_name = slot.material.name.split(".")[0]
            if base_name in bpy.data.materials and bpy.data.materials[base_name] != slot.material:
                slot.material = bpy.data.materials[base_name]
    for lo in leds_big:
        for slot in lo.material_slots:
            if slot.material is not None:
                base_name = slot.material.name.split(".")[0]
                if base_name in bpy.data.materials and bpy.data.materials[base_name] != slot.material:
                    slot.material = bpy.data.materials[base_name]

    # 计算 Armor.KP.* 局部坐标（兼容重命名）
    inv_p = part_big.matrix_world.inverted()
    corners_local = [inv_p @ emps_big[t].matrix_world.translation for t in ("TL", "BL", "BR", "TR")]
    center_p = sum(corners_local, Vector()) / 4.0
    T_p2a = build_part_to_armor_matrix(center_p)

    # 标记新建对象避免意外清理
    _ = existing
    rig = {
        "name": "big",
        "part": part_big,
        "leds": leds_big,
        "corners_local": corners_local,
        "center_p": center_p,
        "T_p2a": T_p2a,
        "clones": [],
    }
    set_rig_visible(rig, False)
    return rig


def preload_big_stickers(big_blend_dir: Path):
    """预加载 blender/pic/*_big.png 到 bpy.data.images，供大板贴纸按车号切换。"""
    pic_dir = big_blend_dir / "pic"
    for fname in ("1_big.png", "3_big.png", "4_big.png", "5_big.png", "base_big.png"):
        fp = pic_dir / fname
        if fp.exists() and fname not in bpy.data.images:
            img = bpy.data.images.load(str(fp.resolve()), check_existing=True)
            img.name = fname


def place_four_plate_cluster(
    rig: dict,
    scene,
    base_mat: Matrix,
    center_p: Vector,
    rng: random.Random,
    spin_radius: float,
) -> list[Matrix]:
    """按规范绑定 4 块装甲板簇（无外壳）：法向与 -Z 锐角 75°、非灯条边 <5°、4 板 XY 投影对齐 ±X/±Y (±5°)。"""
    clones = ensure_rig_clones(rig, scene, count=3)
    # 主板局部 +X 朝前，中心在 center_p + (-spin_radius, 0, 0)
    pivot_p = center_p + Vector((-spin_radius, 0.0, 0.0))
    T_to_p = Matrix.Translation(pivot_p)
    T_from_p = Matrix.Translation(-pivot_p)

    extra_mats = []
    for k, yaw_nom_deg in enumerate((90.0, 180.0, 270.0)):
        yaw_j = math.radians(yaw_nom_deg + rng.uniform(-5.0, 5.0))
        # 非灯条边与 XY 平面夹角 <5°，法向绕主板倾角微扰
        pitch_j = math.radians(rng.uniform(-2.0, 2.0))
        roll_j = math.radians(rng.uniform(-4.0, 4.0))
        R_rel = Euler((roll_j, pitch_j, yaw_j), "XYZ").to_matrix().to_4x4()
        M_k = base_mat @ T_to_p @ R_rel @ T_from_p
        cl = clones[k]
        cl["part"].location, cl["part"].rotation_quaternion, cl["part"].scale = M_k.decompose()
        cl["part"].rotation_mode = "QUATERNION"
        cl["part"].hide_render = False
        for l in cl["leds"]:
            l.hide_render = False
        extra_mats.append(M_k)
    return extra_mats


def main():
    t_start = time.perf_counter()
    args = parse_args()
    rng = random.Random(args.seed)
    manifest_path = Path(args.manifest).resolve()
    out_dir = manifest_path.parent
    rgba_dir = out_dir / "render_rgba"
    rgba_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(manifest_path.read_text())

    scene = bpy.context.scene
    setup_gpu(scene, adaptive_threshold=args.adaptive_threshold)
    scene.cycles.samples = args.samples
    scene.render.use_compositing = False
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.compression = max(0, min(100, args.png_compression))
    use_crop = not args.no_crop

    part = bpy.data.objects["Part"]
    cam = bpy.data.objects["相机 | 装甲板"]
    scene.camera = cam

    # 相机固定在世界原点，朝 -Z 看 (+X 右, +Y 上)，完全对齐 OpenCV -> Blender 变换
    cam.location = Vector((0.0, 0.0, 0.0))
    cam.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    cam.data.type = "PERSP"
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36.0
    cam.data.clip_start = 0.05
    cam.data.clip_end = 50.0

    # Part 局部 Armor.KP.* 锚点角点与静态转换矩阵
    small_rig = build_armor_rig(part, scene, prefix="small")
    big_rig = None
    if args.big_blend:
        big_bp = Path(args.big_blend).resolve()
        if big_bp.exists():
            big_rig = load_big_armor_rig(big_bp, scene)
            preload_big_stickers(big_bp.parent)
            print(f"[blender_render_3d] Loaded big armor rig from {big_bp} (big_prob={args.big_prob:.2f} for no3/no4)")
        else:
            print(f"[blender_render_3d] WARN: --big-blend not found: {big_bp}")

    corners_local, center_p = small_rig["corners_local"], small_rig["center_p"]
    T_p2a = small_rig["T_p2a"]
    T_cv2bl = Matrix(
        (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, -1.0, 0.0, 0.0),
            (0.0, 0.0, -1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
    )

    # 初始化域随机化资产：材质污损节点、球壳面光池、局部遮挡物 (暗色支架 + 荧光绿弹丸)
    mat_handles = setup_dr_materials(part)
    dr_lights = create_dr_area_lights(scene, count=3)
    occ_assets = create_dr_occluders(scene)

    # 获取节点与原有灯光引用
    em_node = None
    mat_led = bpy.data.materials.get("LED | 红色内灯芯")
    if mat_led and mat_led.node_tree:
        for n in mat_led.node_tree.nodes:
            if n.type == "EMISSION":
                em_node = n
                break

    bg_node = None
    if scene.world and scene.world.node_tree:
        for n in scene.world.node_tree.nodes:
            if n.type == "BACKGROUND":
                bg_node = n
                break

    orig_lights = [o for o in bpy.data.objects if o.type == "LIGHT" and not o.name.startswith("DR_Area_")]
    base_light_energy = {l.name: l.data.energy for l in orig_lights}

    rendered_items = []
    reproj_diffs = []

    for idx, item in enumerate(manifest["items"]):
        w, h = int(item["width"]), int(item["height"])
        scene.render.resolution_x = w
        scene.render.resolution_y = h
        scene.render.resolution_percentage = 100

        out_armors = []
        for a_idx, armor in enumerate(item["armors"]):
            pnp = armor["pnp"]
            opt = armor["optical"]

            # 设置精确等效焦距
            cam.data.lens = float(pnp["fx"]) * cam.data.sensor_width / float(w)
            cam.data.shift_x = (0.5 * w - float(pnp["cx"])) / float(w)
            cam.data.shift_y = (float(pnp["cy"]) - 0.5 * h) / float(w)

            # 选择小板或大板 (no3/no4 按 60/40 小/大随机化; no1/base 固定大板; no2/outpost/sentry 固定小板)
            tveh = int(armor.get("target_vehicle", 3))
            armor_size_req = armor.get("armor_size", "auto")
            if big_rig is not None:
                if armor_size_req == "big" or tveh in (1, 6):
                    is_big = True
                elif armor_size_req == "small" or tveh in (0, 2, 5):
                    is_big = False
                else:
                    is_big = rng.random() < float(args.big_prob)
            else:
                is_big = False

            active_rig = big_rig if is_big else small_rig
            set_rig_visible(small_rig, not is_big)
            if big_rig is not None:
                set_rig_visible(big_rig, is_big)
            active_part = active_rig["part"]
            corners_local = active_rig["corners_local"]
            center_p = active_rig["center_p"]
            T_p2a = active_rig["T_p2a"]

            # 组装 T_A2cv 并计算基准世界矩阵
            R = pnp["R"]
            t = list(pnp["t"])
            # 大板 (0.230m) 若最近距离过近则略微后推，防止投影撑爆画面
            if is_big and t[2] < 0.90:
                scale_z = 0.90 / max(t[2], 1e-3)
                t = [t[0] * scale_z, t[1] * scale_z, t[2] * scale_z]
            T_a2cv = Matrix(
                (
                    (R[0][0], R[0][1], R[0][2], t[0]),
                    (R[1][0], R[1][1], R[1][2], t[1]),
                    (R[2][0], R[2][1], R[2][2], t[2]),
                    (0.0, 0.0, 0.0, 1.0),
                )
            )
            base_mat = T_cv2bl @ T_a2cv @ T_p2a

            # [DR-4] 物理运动模糊关键帧 (0.5-3.0ms 曝光, 0-4m/s 平移 + 0-20rad/s 自转)
            mb_info = configure_motion_blur_keyframes(scene, active_part, base_mat, center_p, rng)
            armor_world_pos = base_mat @ center_p
            armor_depth = max(0.25, float(-armor_world_pos.z))

            # [PlanA3] 可选 4 板刚体簇（仅装甲板, 无外壳），隐藏多余副本后再按概率启用
            for cl in active_rig.get("clones", []):
                cl["part"].hide_render = True
                for ld in cl["leds"]:
                    ld.hide_render = True
            extra_plates_out = []
            extra_frame_mats = []
            use_multi_plate = (args.multi_plate_prob > 0.0) and (rng.random() < float(args.multi_plate_prob))
            if use_multi_plate:
                spin_r = rng.uniform(0.18, 0.28)
                e_mats = place_four_plate_cluster(active_rig, scene, base_mat, center_p, rng, spin_r)
                bpy.context.view_layer.update()
                for m_k in e_mats:
                    # 仅标注朝向相机且大部分位于画面内的相邻装甲板
                    p_center = m_k @ center_p
                    n_world = (m_k.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()
                    to_cam = (-p_center).normalized()
                    if n_world.dot(to_cam) > 0.25 and p_center.z < -0.25:
                        k_e = []
                        for c_loc in corners_local:
                            uvw = world_to_camera_view(scene, cam, m_k @ c_loc)
                            k_e.append([round(float(uvw.x), 6), round(float(1.0 - uvw.y), 6)])
                        in_cnt = sum(1 for pt in k_e if -0.05 <= pt[0] <= 1.05 and -0.05 <= pt[1] <= 1.05)
                        if in_cnt >= 3:
                            xs_e = [pt[0] for pt in k_e]
                            ys_e = [pt[1] for pt in k_e]
                            extra_plates_out.append({
                                "gt_kpts_norm": k_e,
                                "gt_bbox_norm": [
                                    round((min(xs_e) + max(xs_e)) * 0.5, 6),
                                    round((min(ys_e) + max(ys_e)) * 0.5, 6),
                                    round(max(xs_e) - min(xs_e), 6),
                                    round(max(ys_e) - min(ys_e), 6),
                                ],
                                "armor_size": "big" if is_big else "small",
                            })
                            extra_frame_mats.append(m_k)

            # [DR-4] 随机景深 (DOF)：收敛概率与光圈下限，避免过度散焦抹掉灯条特征
            use_dof = rng.random() < 0.45
            cam.data.dof.use_dof = use_dof
            dof_fstop = None
            if use_dof:
                cam.data.dof.focus_distance = armor_depth * rng.uniform(0.94, 1.08)
                dof_fstop = round(rng.uniform(5.6, 16.0), 2)
                cam.data.dof.aperture_fstop = dof_fstop

            # 投影精确 3D Armor.KP.* 4 角点 (严格基于曝光中点 frame=2 的 base_mat)
            gt_kpts_norm = []
            for c_loc in corners_local:
                c_world = base_mat @ c_loc
                uvw = world_to_camera_view(scene, cam, c_world)
                gt_kpts_norm.append([round(float(uvw.x), 6), round(float(1.0 - uvw.y), 6)])

            orig_k = armor["orig_kpts_px"]
            err = sum(
                math.hypot(gt_kpts_norm[i][0] * w - orig_k[i][0], gt_kpts_norm[i][1] * h - orig_k[i][1])
                for i in range(4)
            ) / 4.0
            reproj_diffs.append(err)

            # [DR-5] 随机 3D 局部遮挡物 (25% 概率：65% 荧光绿 17mm/42mm 飞行弹丸，35% 暗色哑光枪管/支架)
            occ_bar = occ_assets["bar"]
            occ_bar_bsdf = occ_assets["bar_bsdf"]
            occ_pellets = occ_assets["pellets"]
            occ_pellet_bsdf = occ_assets["pellet_bsdf"]
            occ_bar.hide_render = True
            for sp in occ_pellets:
                sp.hide_render = True
                sp.animation_data_clear()

            occluder_type = "none"
            occluded = rng.random() < 0.25
            if occluded:
                cam_dir = (-armor_world_pos).normalized()
                right_axis = (base_mat.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
                up_axis = (base_mat.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()

                if rng.random() < 0.65:
                    # 荧光绿 RM 弹丸 (17mm 小弹丸或 42mm 大弹丸，附带真实高速飞行运动模糊)
                    is_42mm = rng.random() < 0.28
                    rad = 0.021 if is_42mm else 0.0085
                    occluder_type = "pellet_42mm" if is_42mm else "pellet_17mm"
                    num_p = 1 if is_42mm else rng.randint(1, 2)
                    if "Emission Strength" in occ_pellet_bsdf.inputs:
                        occ_pellet_bsdf.inputs["Emission Strength"].default_value = rng.uniform(0.25, 1.6)
                    occ_pellet_bsdf.inputs["Base Color"].default_value = (
                        rng.uniform(0.12, 0.26),
                        rng.uniform(0.85, 1.0),
                        rng.uniform(0.03, 0.12),
                        1.0,
                    )
                    t_exp_s = mb_info["t_exp_ms"] / 1000.0
                    for pi in range(num_p):
                        sp = occ_pellets[pi]
                        sp.hide_render = False
                        sp.scale = Vector((rad, rad, rad))
                        p_pos = (
                            armor_world_pos
                            + cam_dir * rng.uniform(0.04, 0.22)
                            + right_axis * rng.uniform(-0.065, 0.065)
                            + up_axis * rng.uniform(-0.040, 0.040)
                        )
                        # 弹丸高速飞行 (5~22 m/s) 产生自然绿色飞弹拖尾
                        p_vel = Vector((rng.uniform(-1.0, 1.0), rng.uniform(-0.6, 0.6), rng.uniform(-0.4, 0.4))).normalized()
                        p_disp = p_vel * (rng.uniform(5.0, 22.0) * t_exp_s)
                        for frame, s in ((1, -1.0), (2, 0.0), (3, 1.0)):
                            sp.location = p_pos + p_disp * s
                            sp.keyframe_insert(data_path="location", frame=frame)
                        if sp.animation_data and sp.animation_data.action:
                            fcs = getattr(sp.animation_data.action, "fcurves", None)
                            if fcs:
                                for fc in fcs:
                                    for kp in fc.keyframe_points:
                                        kp.interpolation = "LINEAR"
                    scene.render.use_motion_blur = True
                    scene.render.motion_blur_position = "CENTER"
                    scene.render.motion_blur_shutter = 1.0
                    scene.frame_set(2)
                    bpy.context.view_layer.update()
                else:
                    # 暗色哑光枪管/车体边缘
                    occluder_type = "dark_bar"
                    occ_bar.hide_render = False
                    edge_side = rng.choice([-1.0, 1.0])
                    if rng.random() < 0.5:
                        lat_off = right_axis * (edge_side * rng.uniform(0.055, 0.085)) + up_axis * rng.uniform(-0.045, 0.045)
                    else:
                        lat_off = right_axis * rng.uniform(-0.065, 0.065) + up_axis * (edge_side * rng.uniform(0.032, 0.055))
                    occ_bar.location = armor_world_pos + cam_dir * rng.uniform(0.06, 0.18) + lat_off
                    occ_bar.rotation_euler = Euler(
                        (rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2)),
                        "XYZ",
                    )
                    occ_bar.scale = Vector((rng.uniform(0.6, 1.4), rng.uniform(0.6, 1.4), rng.uniform(0.5, 1.0)))
                    ov = rng.uniform(0.008, 0.032)
                    occ_bar_bsdf.inputs["Base Color"].default_value = (ov, ov, ov * 1.08, 1.0)
                    occ_bar_bsdf.inputs["Roughness"].default_value = rng.uniform(0.55, 0.92)
                    occ_bar_bsdf.inputs["Metallic"].default_value = rng.uniform(0.03, 0.15)

            # 计算曝光窗口内 Part (+ 相邻可见板) 包围盒投影，像素对齐并开启 crop_to_border 局部裁剪渲染
            bb_uv = []
            for fm in mb_info["frame_matrices"].values():
                for c in active_part.bound_box:
                    bb_uv.append(world_to_camera_view(scene, cam, fm @ Vector(c)))
            for fm in extra_frame_mats:
                for c in active_part.bound_box:
                    bb_uv.append(world_to_camera_view(scene, cam, fm @ Vector(c)))
            umin_raw = min(v.x for v in bb_uv)
            umax_raw = max(v.x for v in bb_uv)
            vmin_raw = min(v.y for v in bb_uv)
            vmax_raw = max(v.y for v in bb_uv)

            pad_x = max(28, int(round(w * 0.02)))
            pad_y = max(28, int(round(h * 0.02)))
            x0 = max(0, min(w - 16, int(math.floor(umin_raw * w)) - pad_x))
            x1 = max(x0 + 16, min(w, int(math.ceil(umax_raw * w)) + pad_x))
            y0 = max(0, min(h - 16, int(math.floor((1.0 - vmax_raw) * h)) - pad_y))
            y1 = max(y0 + 16, min(h, int(math.ceil((1.0 - vmin_raw) * h)) + pad_y))

            crop_meta = None
            scene.render.use_border = True
            if use_crop:
                scene.render.use_crop_to_border = True
                # 加极小偏置避免 float32 向下截断导致 1px 偏移
                scene.render.border_min_x = 0.0 if x0 == 0 else (x0 + 0.01) / float(w)
                scene.render.border_max_x = 1.0 if x1 == w else (x1 + 0.01) / float(w)
                scene.render.border_min_y = 0.0 if y1 == h else (h - y1 + 0.01) / float(h)
                scene.render.border_max_y = 1.0 if y0 == 0 else (h - y0 + 0.01) / float(h)
                crop_meta = {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "full_w": w, "full_h": h}
            else:
                scene.render.use_crop_to_border = False
                scene.render.border_min_x = max(0.0, umin_raw - 0.06)
                scene.render.border_max_x = min(1.0, umax_raw + 0.06)
                scene.render.border_min_y = max(0.0, vmin_raw - 0.07)
                scene.render.border_max_y = min(1.0, vmax_raw + 0.07)

            # [DR-3] 切换多数字贴纸（小板 / 大板）并随机扰动 PBR 材质与程序化污损
            if is_big:
                veh_img_map = {
                    1: "1_big.png",
                    3: "3_big.png",
                    4: "4_big.png",
                    5: "5_big.png",
                    6: "base_big.png",
                }
                img_name = veh_img_map.get(tveh, "4_big.png")
            else:
                veh_img_map = {
                    0: "sentry.png",
                    2: "2.png",
                    3: "3.png",
                    4: "4.png",
                    5: "outpost.png",
                    6: "base.png",
                }
                img_name = veh_img_map.get(tveh, "3.png")
            if "sticker" in mat_handles and "tex_img" in mat_handles["sticker"] and img_name in bpy.data.images:
                mat_handles["sticker"]["tex_img"].image = bpy.data.images[img_name]
            randomize_materials(mat_handles, rng, plan_a3=args.plan_a3)

            # 应用基础曝光 + 轻微随机抖动 (PlanA3 增加亮场馆曝光桶)
            amb_r, amb_g, amb_b = opt["ambient_rgb"]
            lscale = float(opt["light_scale"])
            exp_val = float(opt["exposure"]) + rng.uniform(-0.35, 0.35)
            if args.plan_a3 and rng.random() < 0.30:
                exp_val += rng.uniform(0.35, 0.95)
            scene.view_settings.exposure = exp_val

            if bg_node is not None:
                bg_str = max(0.03, float(opt["ambient_luma"]) / 255.0 * rng.uniform(0.40, 0.95))
                bg_node.inputs[0].default_value = (amb_r * bg_str, amb_g * bg_str, amb_b * bg_str, 1.0)
                bg_node.inputs[1].default_value = 1.0

            # 弱化原有固定灯光，改由球壳随机多面光主导
            for l in orig_lights:
                l.data.color = (amb_r, amb_g, amb_b)
                l.data.energy = base_light_energy[l.name] * lscale * rng.uniform(0.05, 0.25)

            # [DR-2] 球壳随机采样 1~3 盏 AREA 发光面 (随机位置/大小/色温/能量)
            num_active_lights = rng.randint(1, len(dr_lights))
            for li, dl in enumerate(dr_lights):
                if li >= num_active_lights:
                    dl.data.energy = 0.0
                    continue
                dist = rng.uniform(0.65, 3.2)
                az = rng.uniform(-1.85, 1.85)
                el = rng.uniform(0.08, 1.35)
                offset = Vector(
                    (
                        dist * math.cos(el) * math.sin(az),
                        dist * math.sin(el),
                        dist * math.cos(el) * math.cos(az),
                    )
                )
                dl.location = armor_world_pos + offset
                direction = armor_world_pos - dl.location
                dl.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
                dl.data.size = rng.uniform(0.25, 1.6)
                dl.data.size_y = rng.uniform(0.25, 1.6)
                # 色温 2800K~9500K 与现场色偏混合
                kr, kg, kb = kelvin_to_rgb(rng.uniform(2800.0, 9500.0))
                mix_a = rng.uniform(0.35, 0.75)
                dl.data.color = (
                    mix_a * amb_r + (1.0 - mix_a) * kr,
                    mix_a * amb_g + (1.0 - mix_a) * kg,
                    mix_a * amb_b + (1.0 - mix_a) * kb,
                )
                # 能量按平方反比距离自适应，再乘宽范围随机系数
                dl.data.energy = rng.uniform(25.0, 140.0) * (dist ** 2) * lscale / max(num_active_lights, 1)

            # LED 颜色与宽范围发光强度随机化 (支持 target_color=2 不发光熄灭状态)
            if em_node is not None:
                tcol = int(armor["target_color"])
                if tcol == 2:
                    em_node.inputs[0].default_value = (0.05, 0.05, 0.05, 1.0)
                    em_node.inputs[1].default_value = 0.0
                else:
                    em_str = float(rng.uniform(2200.0, 6200.0)) * (2.0 ** (-exp_val - 2.5)) * 0.72
                    em_str = max(1000.0, min(em_str, 9500.0))
                    if tcol == 0:
                        em_node.inputs[0].default_value = (1.0, rng.uniform(0.008, 0.032), rng.uniform(0.001, 0.008), 1.0)
                    else:
                        if args.plan_a3:
                            # PlanA3: 向真实电光青蓝偏移并做色相抖动
                            em_node.inputs[0].default_value = (rng.uniform(0.004, 0.020), rng.uniform(0.22, 0.52), 1.0, 1.0)
                        else:
                            em_node.inputs[0].default_value = (rng.uniform(0.006, 0.025), rng.uniform(0.08, 0.22), 1.0, 1.0)
                    em_node.inputs[1].default_value = em_str

            rgba_path = rgba_dir / f"r3d_{item['id']}_{a_idx}.png"
            scene.render.filepath = str(rgba_path)
            bpy.ops.render.render(write_still=True)

            armor_out = dict(armor)
            armor_out["armor_size"] = "big" if is_big else "small"
            armor_out["render_rgba"] = str(rgba_path)
            if crop_meta is not None:
                armor_out["crop"] = crop_meta
            if extra_plates_out:
                armor_out["extra_plates"] = extra_plates_out
            armor_out["gt_kpts_norm"] = gt_kpts_norm
            armor_out["dr"] = {
                "t_exp_ms": mb_info["t_exp_ms"],
                "v_mps": mb_info["v_mps"],
                "omega_rads": mb_info["omega_rads"],
                "use_mb": bool(scene.render.use_motion_blur),
                "dof_fstop": dof_fstop,
                "num_lights": num_active_lights,
                "occluded": occluded,
                "occluder_type": occluder_type,
                "exposure": round(exp_val, 3),
                "armor_size": "big" if is_big else "small",
                "multi_plate_count": 1 + len(extra_plates_out),
            }
            xs = [pt[0] for pt in gt_kpts_norm]
            ys = [pt[1] for pt in gt_kpts_norm]
            armor_out["gt_bbox_norm"] = [
                round((min(xs) + max(xs)) * 0.5, 6),
                round((min(ys) + max(ys)) * 0.5, 6),
                round(max(xs) - min(xs), 6),
                round(max(ys) - min(ys), 6),
            ]
            out_armors.append(armor_out)

        rendered_items.append(
            {
                "id": item["id"],
                "track": item.get("track", ""),
                "orig_img": item["orig_img"],
                "erased_bg": item["erased_bg"],
                "width": w,
                "height": h,
                "armors": out_armors,
            }
        )
        if (idx + 1) % 15 == 0 or idx + 1 == len(manifest["items"]):
            print(f"[blender_render_3d] Progress {idx + 1}/{len(manifest['items'])}")

    elapsed_s = time.perf_counter() - t_start
    total_armors = len(reproj_diffs)
    mean_err = sum(reproj_diffs) / max(total_armors, 1)
    print(
        f"[blender_render_3d] Done! Rendered {len(rendered_items)} frames ({total_armors} armors) in {elapsed_s:.1f}s "
        f"({elapsed_s / max(total_armors, 1):.3f}s/armor). Mean 3D->2D alignment diff={mean_err:.2f}px"
    )
    (out_dir / "render_meta.json").write_text(json.dumps({"count": len(rendered_items), "items": rendered_items}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
