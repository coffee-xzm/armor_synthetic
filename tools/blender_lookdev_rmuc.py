#!/usr/bin/env python3
"""Upgrade RMUC arena materials to PBR, add an indoor hall shell, and render mixed-mood previews.

Reads  : blender/rmuc_arena_clean.blend (never modifies rmuc.blend or rmuc_arena_clean.blend)
Writes : blender/rmuc_arena_lookdev.blend (saved in Mode A by default, with Arena_Hall_Shell
         and mixed-mood lighting presets ready for rendering)
         tmp/rmuc_lookdev/rmuc_mood_matrix.jpg (4 views x 4 lighting moods, Mode B)
         tmp/rmuc_lookdev/rmuc_before_after.jpg (old flat CAD vs new PBR dark & bright)

Lighting moods (mix of dark competition hall + bright indoor lab/practice room):
  - comp_dark_blue_purple : dark competition hall, cool/purple rim, vivid LED bloom
  - comp_dark_red_vs_blue : dark competition hall, red/blue zone tint, vivid LEDs
  - lab_bright_cool       : bright indoor test lab, cool-white overhead panel grid
  - lab_bright_warm       : bright indoor gym/practice room, warm-white overhead panels

Usage:
  /home/coffee/blender-5.2.2-linux-x64/blender --background blender/rmuc_arena_clean.blend \
      --python tools/blender_lookdev_rmuc.py -- \
      --save-blend blender/rmuc_arena_lookdev.blend \
      --out-dir tmp/rmuc_lookdev --samples 24 --width 960 --height 540
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

MOODS = {
    "comp_dark_blue_purple": {
        "label": "Comp Dark / Blue-Purple",
        "world_color": (0.016, 0.014, 0.036, 1.0),
        "world_str": 0.35,
        "exposure": -1.15,
        "panel_color": (0.62, 0.68, 1.0),
        "panel_energy": 680.0,
        "west_color": (0.72, 0.32, 1.0),
        "west_energy": 950.0,
        "east_color": (0.28, 0.56, 1.0),
        "east_energy": 950.0,
        "fixture_em": 5.5,
        "fixture_color": (0.68, 0.74, 1.0),
        "led_scale": 1.0,
        "led_base_em": 6.5,
        "led_bounce_em": 18.0,
        "wall_tint": (0.018, 0.018, 0.028, 1.0),
        "floor_coat": 0.24,
        "floor_r_min": 0.16,
        "floor_r_max": 0.44,
    },
    "comp_dark_red_vs_blue": {
        "label": "Comp Dark / Red vs Blue",
        "world_color": (0.014, 0.015, 0.022, 1.0),
        "world_str": 0.28,
        "exposure": -1.05,
        "panel_color": (0.86, 0.88, 0.96),
        "panel_energy": 560.0,
        "west_color": (1.0, 0.22, 0.16),
        "west_energy": 1400.0,
        "east_color": (0.14, 0.46, 1.0),
        "east_energy": 1400.0,
        "fixture_em": 4.8,
        "fixture_color": (0.88, 0.90, 0.98),
        "led_scale": 1.0,
        "led_base_em": 7.0,
        "led_bounce_em": 20.0,
        "wall_tint": (0.015, 0.016, 0.022, 1.0),
        "floor_coat": 0.26,
        "floor_r_min": 0.15,
        "floor_r_max": 0.40,
    },
    "lab_bright_cool": {
        "label": "Lab Bright / Cool White",
        "world_color": (0.13, 0.15, 0.18, 1.0),
        "world_str": 0.55,
        "exposure": -0.58,
        "panel_color": (0.90, 0.95, 1.0),
        "panel_energy": 1580.0,
        "west_color": (0.88, 0.94, 1.0),
        "west_energy": 820.0,
        "east_color": (0.88, 0.94, 1.0),
        "east_energy": 820.0,
        "fixture_em": 9.5,
        "fixture_color": (0.92, 0.96, 1.0),
        "led_scale": 1.0,
        "led_base_em": 5.5,
        "led_bounce_em": 12.0,
        "wall_tint": (0.13, 0.14, 0.16, 1.0),
        "floor_coat": 0.10,
        "floor_r_min": 0.28,
        "floor_r_max": 0.56,
    },
    "lab_bright_warm": {
        "label": "Gym Bright / Warm White",
        "world_color": (0.14, 0.125, 0.105, 1.0),
        "world_str": 0.50,
        "exposure": -0.62,
        "panel_color": (1.0, 0.87, 0.70),
        "panel_energy": 1460.0,
        "west_color": (1.0, 0.84, 0.66),
        "west_energy": 760.0,
        "east_color": (0.84, 0.90, 1.0),
        "east_energy": 620.0,
        "fixture_em": 8.5,
        "fixture_color": (1.0, 0.89, 0.74),
        "led_scale": 1.0,
        "led_base_em": 6.0,
        "led_bounce_em": 13.0,
        "wall_tint": (0.11, 0.105, 0.095, 1.0),
        "floor_coat": 0.11,
        "floor_r_min": 0.26,
        "floor_r_max": 0.54,
    },
}


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-blend", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--skip-render", action="store_true")
    return ap.parse_args(argv)


def setup_gpu(scene, width: int, height: int, samples: int):
    scene.render.engine = "CYCLES"
    scene.render.use_persistent_data = True
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass

    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.035
    scene.cycles.max_bounces = 5
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 2
    scene.cycles.volume_bounces = 0
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False

    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        prefs.compute_device_type = backend
        prefs.get_devices()
        found = False
        for d in prefs.devices:
            d.use = (d.type == backend)
            found = found or d.use
        if found:
            scene.cycles.device = "GPU"
            if backend == "OPTIX":
                scene.cycles.denoiser = "OPTIX"
            print(f"[lookdev] Cycles {backend} GPU enabled")
            return
    scene.cycles.device = "CPU"
    print("[lookdev] Cycles CPU fallback")


def clear_and_init_principled(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (260, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return nt, bsdf, out


def add_procedural_pbr(mat, base_rgb, rough_min, rough_max, metallic=0.0, noise_scale=3.5,
                       bump_strength=0.03, spec_ior=0.5, coat=0.0, coat_rough=0.25,
                       dirt_amount=0.10, dirt_scale=1.8):
    nt, bsdf, _ = clear_and_init_principled(mat)
    if noise_scale > 0.0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-850, 0)

        n1 = nt.nodes.new("ShaderNodeTexNoise")
        n1.location = (-600, -120)
        n1.inputs["Scale"].default_value = noise_scale
        n1.inputs["Detail"].default_value = 6.0
        n1.inputs["Roughness"].default_value = 0.62
        nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])

        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.location = (-280, -120)
        mr.inputs["From Min"].default_value = 0.25
        mr.inputs["From Max"].default_value = 0.78
        mr.inputs["To Min"].default_value = rough_min
        mr.inputs["To Max"].default_value = rough_max
        mr.clamp = True
        nt.links.new(n1.outputs["Fac"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        tc = None
        n1 = None
        mr = None
        bsdf.inputs["Roughness"].default_value = 0.5 * (rough_min + rough_max)

    if dirt_amount > 0.0 and tc is not None:
        n2 = nt.nodes.new("ShaderNodeTexNoise")
        n2.location = (-600, 180)
        n2.inputs["Scale"].default_value = dirt_scale
        n2.inputs["Detail"].default_value = 5.0
        nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])

        dm = nt.nodes.new("ShaderNodeMapRange")
        dm.location = (-360, 180)
        dm.inputs["From Min"].default_value = 0.35
        dm.inputs["From Max"].default_value = 0.80
        dm.inputs["To Min"].default_value = 0.0
        dm.inputs["To Max"].default_value = dirt_amount
        dm.clamp = True
        nt.links.new(n2.outputs["Fac"], dm.inputs["Value"])

        mix = nt.nodes.new("ShaderNodeMix")
        mix.location = (-60, 180)
        mix.data_type = "RGBA"
        mix.blend_type = "MIX"
        mix.inputs["A"].default_value = (*base_rgb, 1.0)
        dark = (base_rgb[0] * 0.52, base_rgb[1] * 0.52, base_rgb[2] * 0.54, 1.0)
        mix.inputs["B"].default_value = dark
        nt.links.new(dm.outputs["Result"], mix.inputs["Factor"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (*base_rgb, 1.0)

    bsdf.inputs["Metallic"].default_value = metallic
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = coat_rough

    if bump_strength > 0.0 and n1 is not None:
        bump = nt.nodes.new("ShaderNodeBump")
        bump.location = (-20, -280)
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.008
        nt.links.new(n1.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return bsdf, mr


def is_emissive_name(name: str):
    if not name.startswith("Arena."):
        return None
    if "FF0000" in name or "FF0707" in name:
        return ("red", (1.0, 0.008, 0.004))
    if "0000FF" in name:
        return ("blue", (0.006, 0.06, 1.0))
    if "00FFFF" in name:
        return ("cyan", (0.0, 0.65, 1.0))
    if "11FA10" in name:
        return ("green", (0.02, 1.0, 0.04))
    return None


def make_emissive_led_shader(mat, rgb, cam_strength: float, bounce_strength: float):
    """Split camera ray vs bounce ray emission so LEDs stay vivid red/blue under AgX
    while still casting rich colored reflections onto the EVA floor mat."""
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (620, 0)
    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (-260, 220)
    em_cam = nt.nodes.new("ShaderNodeEmission")
    em_cam.location = (40, 80)
    em_cam.inputs["Color"].default_value = (*rgb, 1.0)
    em_cam.inputs["Strength"].default_value = cam_strength
    em_bnc = nt.nodes.new("ShaderNodeEmission")
    em_bnc.location = (40, -100)
    em_bnc.inputs["Color"].default_value = (*rgb, 1.0)
    em_bnc.inputs["Strength"].default_value = bounce_strength
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.location = (340, 0)
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(em_bnc.outputs["Emission"], mix.inputs[1])
    nt.links.new(em_cam.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return em_cam, em_bnc


def upgrade_arena_materials():
    """Upgrade all Arena.* materials in-place while leaving raw armor plates untouched."""
    counts = {"floor": 0, "emissive": 0, "metal": 0, "dark": 0, "light": 0, "accent": 0}
    emissive_mats = []
    floor_mats = []

    for m in bpy.data.materials:
        if not m.name.startswith("Arena.") or not m.node_tree:
            continue
        bsdf_old = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf_old is None:
            continue
        bc = tuple(bsdf_old.inputs["Base Color"].default_value[:3])
        old_m = float(bsdf_old.inputs["Metallic"].default_value)

        # 1. Floor EVA mat (proto.012)
        if m.name == "Arena.Color_333333.004":
            bsdf, mr = add_procedural_pbr(
                m, (0.022, 0.024, 0.030), rough_min=0.16, rough_max=0.46,
                metallic=0.05, noise_scale=1.9, bump_strength=0.05,
                spec_ior=0.65, coat=0.20, coat_rough=0.24, dirt_amount=0.24, dirt_scale=0.65,
            )
            floor_mats.append((m.name, bsdf, mr))
            counts["floor"] += 1
            continue

        # 2. Glowing LED strips, rune blades, green status lights
        em_info = is_emissive_name(m.name)
        if em_info is not None:
            cname, rgb = em_info
            mult = 0.52 if cname == "cyan" else (0.78 if cname == "green" else 1.0)
            em_cam, em_bnc = make_emissive_led_shader(m, rgb, 6.5 * mult, 18.0 * mult)
            emissive_mats.append((m.name, cname, em_cam, em_bnc))
            counts["emissive"] += 1
            continue

        # 3. Metallic trims / aluminum extrusions
        if old_m >= 0.45 or any(k in m.name for k in ("C0C0C0", "999999", "6B6B6B")):
            scaled = tuple(min(0.85, c * 0.88) for c in bc)
            add_procedural_pbr(
                m, scaled, rough_min=0.22, rough_max=0.46,
                metallic=0.78, noise_scale=6.5, bump_strength=0.025,
                spec_ior=0.6, dirt_amount=0.12, dirt_scale=2.2,
            )
            counts["metal"] += 1
            continue

        # 4. Dark housings (base, outpost, rune frame, black strips)
        if max(bc) < 0.14:
            scaled = tuple(max(0.010, c * 0.78) for c in bc)
            add_procedural_pbr(
                m, scaled, rough_min=0.30, rough_max=0.58,
                metallic=0.22, noise_scale=5.0, bump_strength=0.035,
                spec_ior=0.58, coat=0.08, coat_rough=0.35, dirt_amount=0.14, dirt_scale=2.0,
            )
            counts["dark"] += 1
            continue

        # 5. Light barriers / ramps / bunkers / white markings
        if min(bc) > 0.42:
            is_marking = "FFFFFF" in m.name
            if is_marking:
                add_procedural_pbr(
                    m, (0.64, 0.66, 0.68), rough_min=0.38, rough_max=0.62,
                    metallic=0.0, noise_scale=4.0, bump_strength=0.018,
                    spec_ior=0.45, dirt_amount=0.14, dirt_scale=1.2,
                )
            else:
                scaled = tuple(c * 0.58 for c in bc)
                add_procedural_pbr(
                    m, scaled, rough_min=0.44, rough_max=0.74,
                    metallic=0.04, noise_scale=3.2, bump_strength=0.045,
                    spec_ior=0.46, dirt_amount=0.18, dirt_scale=1.1,
                )
            counts["light"] += 1
            continue

        # 6. Colored painted accents / trims
        scaled = tuple(c * 0.88 for c in bc)
        add_procedural_pbr(
            m, scaled, rough_min=0.28, rough_max=0.52,
            metallic=0.10, noise_scale=4.5, bump_strength=0.028,
            spec_ior=0.55, coat=0.10, coat_rough=0.28, dirt_amount=0.12, dirt_scale=1.6,
        )
        counts["accent"] += 1

    # Also darken Slot matte slightly so Mode B covers blend cleanly under indoor lighting
    slot_m = bpy.data.materials.get("Slot matte")
    if slot_m:
        add_procedural_pbr(
            slot_m, (0.018, 0.020, 0.025), rough_min=0.55, rough_max=0.78,
            metallic=0.10, noise_scale=8.0, bump_strength=0.02, dirt_amount=0.05,
        )

    print(f"[lookdev] upgraded Arena.* materials: {counts}")
    return emissive_mats, floor_mats


def compute_arena_bbox():
    depsgraph = bpy.context.evaluated_depsgraph_get()
    xs, ys, zs = [], [], []
    for inst in depsgraph.object_instances:
        obj = inst.object
        if obj.type != "MESH":
            continue
        if any(c.name == "Arena_Hall_Shell" for c in obj.users_collection):
            continue
        for corner in obj.bound_box:
            w = inst.matrix_world @ Vector(corner)
            xs.append(w.x)
            ys.append(w.y)
            zs.append(w.z)
    return (Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs))))


def build_hall_shell(bmin: Vector, bmax: Vector):
    """Add an enclosed indoor exhibition hall shell + overhead light fixture strips."""
    old = bpy.data.collections.get("Arena_Hall_Shell")
    if old:
        for o in list(old.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(old)

    col = bpy.data.collections.new("Arena_Hall_Shell")
    bpy.context.scene.collection.children.link(col)

    cx = 0.5 * (bmin.x + bmax.x)
    cy = 0.5 * (bmin.y + bmax.y)
    floor_z = bmin.z - 0.05
    hall_w = (bmax.x - bmin.x) + 12.0   # ~40 m
    hall_d = (bmax.y - bmin.y) + 12.0   # ~28 m
    hall_h = 9.5
    ceil_z = floor_z + hall_h

    wall_mat = bpy.data.materials.get("Hall_Wall") or bpy.data.materials.new("Hall_Wall")
    wall_bsdf, _ = add_procedural_pbr(
        wall_mat, (0.04, 0.042, 0.052), rough_min=0.55, rough_max=0.82,
        metallic=0.12, noise_scale=0.8, bump_strength=0.04, dirt_amount=0.20, dirt_scale=0.4,
    )

    fix_mat = bpy.data.materials.get("Hall_Fixture") or bpy.data.materials.new("Hall_Fixture")
    fix_mat.use_nodes = True
    nt = fix_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.85, 0.90, 1.0, 1.0)
    em.inputs["Strength"].default_value = 8.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    def add_box(name, size, loc, mat):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = size
        obj.data.materials.append(mat)
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)
        return obj

    # Surrounding floor apron, ceiling, 4 dark hall walls
    add_box("Hall_FloorApron", (hall_w + 1.0, hall_d + 1.0, 0.1), (cx, cy, floor_z - 0.10), wall_mat)
    add_box("Hall_Ceiling", (hall_w + 1.0, hall_d + 1.0, 0.2), (cx, cy, ceil_z + 0.10), wall_mat)
    add_box("Hall_Wall_N", (hall_w + 1.0, 0.3, hall_h + 0.6), (cx, cy + hall_d * 0.5, floor_z + hall_h * 0.5), wall_mat)
    add_box("Hall_Wall_S", (hall_w + 1.0, 0.3, hall_h + 0.6), (cx, cy - hall_d * 0.5, floor_z + hall_h * 0.5), wall_mat)
    add_box("Hall_Wall_E", (0.3, hall_d + 1.0, hall_h + 0.6), (cx + hall_w * 0.5, cy, floor_z + hall_h * 0.5), wall_mat)
    add_box("Hall_Wall_W", (0.3, hall_d + 1.0, hall_h + 0.6), (cx - hall_w * 0.5, cy, floor_z + hall_h * 0.5), wall_mat)

    # Overhead truss ribs + luminous fixture strips (for realistic floor/metal reflections!)
    for ix, fx in enumerate((-10.5, -3.5, 3.5, 10.5)):
        add_box(f"Hall_Truss_{ix}", (0.32, hall_d - 1.0, 0.35), (cx + fx, cy, ceil_z - 0.65), wall_mat)
        for iy, fy in enumerate((-5.5, 0.0, 5.5)):
            add_box(f"Hall_LightStrip_{ix}_{iy}", (0.28, 3.2, 0.06), (cx + fx, cy + fy, ceil_z - 0.85), fix_mat)

    print(f"[lookdev] built Arena_Hall_Shell centered ({cx:.2f}, {cy:.2f}), z=[{floor_z:.2f}, {ceil_z:.2f}]")
    return col, wall_bsdf, em, Vector((cx, cy, floor_z)), ceil_z


def build_rig_lights(center: Vector, ceil_z: float):
    """Replace flat default Key SUN with a controllable indoor overhead + side-zone light rig."""
    # Hide old outdoor Key SUN
    for o in list(bpy.data.objects):
        if o.type == "LIGHT" and not o.name.startswith("RMUC_Rig_"):
            o.hide_render = True
            o.hide_viewport = True

    old = bpy.data.collections.get("Arena_Lights")
    if old:
        for o in list(old.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(old)

    col = bpy.data.collections.new("Arena_Lights")
    bpy.context.scene.collection.children.link(col)

    panels = []
    z_pan = ceil_z - 1.05
    for ix, dx in enumerate((-9.5, -3.2, 3.2, 9.5)):
        for iy, dy in enumerate((-4.2, 4.2)):
            ld = bpy.data.lights.new(name=f"RMUC_Rig_Panel_{ix}_{iy}", type="AREA")
            ld.shape = "RECTANGLE"
            ld.size = 3.6
            ld.size_y = 2.0
            ld.energy = 1200.0
            ld.color = (0.9, 0.94, 1.0)
            lo = bpy.data.objects.new(name=ld.name, object_data=ld)
            lo.location = Vector((center.x + dx, center.y + dy, z_pan))
            lo.rotation_euler = (0.0, 0.0, 0.0)  # straight down (-Z)
            lo.visible_camera = False
            col.objects.link(lo)
            panels.append(ld)

    side_lights = {}
    for side, dx, target_dx in (("west", -14.5, -6.5), ("east", 14.5, 6.5)):
        ld = bpy.data.lights.new(name=f"RMUC_Rig_{side.title()}", type="AREA")
        ld.shape = "RECTANGLE"
        ld.size = 8.0
        ld.size_y = 2.8
        ld.energy = 1000.0
        lo = bpy.data.objects.new(name=ld.name, object_data=ld)
        lo.location = Vector((center.x + dx, center.y, center.z + 4.8))
        direction = (Vector((center.x + target_dx, center.y, center.z + 0.6)) - lo.location).normalized()
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        lo.visible_camera = False
        col.objects.link(lo)
        side_lights[side] = ld

    return col, panels, side_lights


def apply_mood(scene, mood_name: str, emissive_mats, floor_mats, wall_bsdf, fix_em, panels, side_lights):
    cfg = MOODS[mood_name]
    scene.view_settings.exposure = cfg["exposure"]
    if scene.world and scene.world.node_tree:
        bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg:
            bg.inputs["Color"].default_value = cfg["world_color"]
            bg.inputs["Strength"].default_value = cfg["world_str"]

    for ld in panels:
        ld.color = cfg["panel_color"]
        ld.energy = cfg["panel_energy"]
    side_lights["west"].color = cfg["west_color"]
    side_lights["west"].energy = cfg["west_energy"]
    side_lights["east"].color = cfg["east_color"]
    side_lights["east"].energy = cfg["east_energy"]

    wall_bsdf.inputs["Base Color"].default_value = cfg["wall_tint"]
    fix_em.inputs["Color"].default_value = (*cfg["fixture_color"], 1.0)
    fix_em.inputs["Strength"].default_value = cfg["fixture_em"]

    for _, cname, em_cam, em_bnc in emissive_mats:
        mult = 0.52 if cname == "cyan" else (0.78 if cname == "green" else 1.0)
        em_cam.inputs["Strength"].default_value = cfg["led_base_em"] * mult * cfg["led_scale"]
        em_bnc.inputs["Strength"].default_value = cfg["led_bounce_em"] * mult * cfg["led_scale"]

    for _, bsdf, mr in floor_mats:
        mr.inputs["To Min"].default_value = cfg["floor_r_min"]
        mr.inputs["To Max"].default_value = cfg["floor_r_max"]
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = cfg["floor_coat"]


def set_camera_look_at(cam, loc: Vector, target: Vector, lens_mm: float = 32.0):
    cam.location = loc
    direction = (target - loc).normalized()
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens_mm
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36.0
    cam.data.clip_start = 0.05
    cam.data.clip_end = 100.0


def set_mode_b(enable_b: bool):
    raw = bpy.data.collections.get("Armor_Base_Outpost_Raw")
    cov = bpy.data.collections.get("Armor_Slot_Covers")
    if raw:
        raw.hide_render = enable_b
        raw.hide_viewport = enable_b
    if cov:
        cov.hide_render = not enable_b
        cov.hide_viewport = not enable_b


def main():
    t0 = time.perf_counter()
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    raw_dir = out_dir / "renders"
    raw_dir.mkdir(parents=True, exist_ok=True)
    save_blend = Path(args.save_blend).resolve()
    save_blend.parent.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    setup_gpu(scene, args.width, args.height, args.samples)

    emissive_mats, floor_mats = upgrade_arena_materials()
    bmin, bmax = compute_arena_bbox()
    hall_col, wall_bsdf, fix_em, center, ceil_z = build_hall_shell(bmin, bmax)
    _, panels, side_lights = build_rig_lights(center, ceil_z)

    # Save master blend in Mode A with a balanced default (lab_bright_cool or comp_dark_red_vs_blue)
    apply_mood(scene, "comp_dark_blue_purple", emissive_mats, floor_mats, wall_bsdf, fix_em, panels, side_lights)
    set_mode_b(False)
    bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))
    print(f"[lookdev] saved {save_blend} (Mode A default, with Arena_Hall_Shell + Arena_Lights)")

    if args.skip_render:
        return

    # Switch to Mode B (0% armor geometry) for look-dev verification matrix
    set_mode_b(True)
    cam = scene.camera
    if cam is None:
        cam_data = bpy.data.cameras.new("InspectCam")
        cam = bpy.data.objects.new("InspectCam", cam_data)
        scene.collection.objects.link(cam)
        scene.camera = cam

    # 4 representative RMUC ground-level turret views (exact coords from blender_clean_rmuc.py for 1:1 before/after)
    views = [
        ("east_base", Vector((7.0, 2.0, -1.12)), Vector((11.6, 1.62, -0.84)), 32.0),
        ("rune", Vector((4.0, -1.8, -0.92)), Vector((0.0, 1.62, 0.12)), 24.0),
        ("north_outpost", Vector((5.6, 6.0, -0.86)), Vector((3.1, 5.49, -0.50)), 27.0),
        ("corner_ramp", Vector((7.0, -3.0, -0.93)), Vector((12.7, -4.9, -0.54)), 31.0),
    ]

    records = []
    for v_name, loc, target, lens in views:
        set_camera_look_at(cam, loc, target, lens_mm=lens)
        for m_name in MOODS.keys():
            apply_mood(scene, m_name, emissive_mats, floor_mats, wall_bsdf, fix_em, panels, side_lights)
            fname = f"{v_name}__{m_name}.png"
            scene.render.filepath = str(raw_dir / fname)
            bpy.ops.render.render(write_still=True)
            records.append({"view": v_name, "mood": m_name, "label": MOODS[m_name]["label"], "filename": fname})
            print(f"[lookdev] rendered {len(records)}/{len(views)*len(MOODS)}: {fname}")

    (out_dir / "metadata.json").write_text(json.dumps({
        "views": [v[0] for v in views],
        "moods": list(MOODS.keys()),
        "records": records,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }, indent=2))
    print(f"[lookdev] DONE! {len(records)} renders in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
