#!/usr/bin/env python3
"""Render 100% pure-synthetic RoboMaster hard-negative frames in Blender 5.2 Cycles GPU.

Every frame is rendered from procedural arena geometry + synthetic distractors
with ZERO real photographs, guaranteeing 0% unlabeled-real-armor poisoning.

Categories (equal mix unless filtered):
  - empty_arena: dark tiled floor, barrier walls, rails, posts, arena light mood
  - single_led_bars: isolated glowing LED bars (red/blue/cyan/purple/white/amber)
  - mismatched_bars: horizontal parallel, L/T/cross, mixed red+blue, unequal lengths
  - robot_chassis_clutter: matte black beams, barrels, wheels, green RM pellets, small dots
  - one_sided_armor_half: real Part + ONE LED only (other hidden, blank/striped center)
  - non_armor_signage: dark panels carrying non-armor decals (7/8/9/A/H/RM/stripes/cross)

Usage:
  blender --background blender/armor_A_B1_red.blend \
      --python tools/blender_render_hard_negs.py -- \
      --out-dir tmp/synth_hard_negs/raw \
      --decals-json tmp/synth_hard_negs/decals/decals.json \
      --per-cat 4 --width 960 --height 600 --samples 16 --seed 42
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
from mathutils import Euler, Vector

CATEGORIES = [
    "empty_arena",
    "single_led_bars",
    "mismatched_bars",
    "robot_chassis_clutter",
    "one_sided_armor_half",
    "non_armor_signage",
]

LIGHT_MOODS = {
    "blue_purple": {
        "world": (0.04, 0.025, 0.10, 1.0),
        "world_str": 0.9,
        "key": (0.55, 0.45, 1.0),
        "fill": (0.85, 0.35, 0.95),
        "strip": (0.28, 0.42, 1.0),
    },
    "cool_arena": {
        "world": (0.04, 0.055, 0.08, 1.0),
        "world_str": 0.85,
        "key": (0.80, 0.90, 1.0),
        "fill": (0.35, 0.65, 1.0),
        "strip": (0.45, 0.78, 1.0),
    },
    "red_zone": {
        "world": (0.06, 0.025, 0.035, 1.0),
        "world_str": 0.7,
        "key": (1.0, 0.78, 0.68),
        "fill": (1.0, 0.22, 0.18),
        "strip": (1.0, 0.18, 0.15),
    },
    "dark_night": {
        "world": (0.015, 0.018, 0.028, 1.0),
        "world_str": 0.45,
        "key": (0.75, 0.82, 0.96),
        "fill": (0.28, 0.32, 0.50),
        "strip": (0.95, 0.72, 0.35),
    },
}

LED_PALETTE = {
    "red": (1.0, 0.06, 0.05),
    "blue": (0.06, 0.35, 1.0),
    "cyan": (0.06, 0.92, 1.0),
    "purple": (0.72, 0.12, 1.0),
    "white": (0.98, 0.98, 1.0),
    "amber": (1.0, 0.52, 0.06),
}


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--decals-json", type=str, default="")
    ap.add_argument("--per-cat", type=int, default=4)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def setup_gpu(scene, samples: int, width: int, height: int):
    scene.render.engine = "CYCLES"
    scene.render.use_persistent_data = True
    scene.render.use_compositing = False
    scene.render.film_transparent = False
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15

    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.04
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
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
            print(f"[hard_negs] Using Cycles {backend} GPU")
            return
    scene.cycles.device = "CPU"


def make_principled_mat(name: str, color=(0.08, 0.08, 0.10), rough=0.55, metal=0.1, tex_scale=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if tex_scale > 0.0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = tex_scale
        noise.inputs["Detail"].default_value = 6.0
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = max(0.08, rough - 0.18)
        mr.inputs["To Max"].default_value = min(0.95, rough + 0.18)
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.05
        bump.inputs["Distance"].default_value = 0.008
        nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat, bsdf


def make_floor_grid_mat():
    mat = bpy.data.materials.new(name="HN_Floor")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = 1.6
    brick.inputs["Mortar Size"].default_value = 0.018
    brick.inputs["Mortar Smooth"].default_value = 0.15
    brick.inputs["Color1"].default_value = (0.045, 0.048, 0.058, 1.0)
    brick.inputs["Color2"].default_value = (0.062, 0.065, 0.078, 1.0)
    brick.inputs["Mortar"].default_value = (0.015, 0.016, 0.020, 1.0)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.0
    noise.inputs["Detail"].default_value = 5.0
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = 0.22
    mr.inputs["To Max"].default_value = 0.62
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    bsdf.inputs["Specular IOR Level"].default_value = 0.65
    return mat, brick, mr


def make_emission_mat(name: str, color=(1.0, 0.1, 0.1), strength=14.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat, em


def make_decal_mat(name: str):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tex = nt.nodes.new("ShaderNodeTexImage")
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.58
    bsdf.inputs["Specular IOR Level"].default_value = 0.25
    return mat, tex, bsdf


def link_box(col, name: str, size=(1.0, 1.0, 1.0), loc=(0, 0, 0), rot=(0, 0, 0), mat=None):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    if mat is not None:
        obj.data.materials.append(mat)
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


def link_cyl(col, name: str, radius=0.05, depth=0.5, loc=(0, 0, 0), rot=(0, 0, 0), mat=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=radius, depth=depth, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    if mat is not None:
        obj.data.materials.append(mat)
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


def link_plane(col, name: str, size_x=0.3, size_y=0.3, loc=(0, 0, 0), rot=(0, 0, 0), mat=None):
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (size_x, size_y, 1.0)
    if mat is not None:
        obj.data.materials.append(mat)
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


def link_sphere(col, name: str, radius=0.021, loc=(0, 0, 0), mat=None):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=radius, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    if mat is not None:
        obj.data.materials.append(mat)
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


def clear_collection(col):
    for obj in list(col.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def set_camera_look_at(cam, loc: Vector, target: Vector, lens_mm: float = 38.0):
    cam.location = loc
    direction = (target - loc).normalized()
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens_mm
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36.0
    cam.data.clip_start = 0.05
    cam.data.clip_end = 50.0


def build_arena(arena_col, mats, mood_cfg, rng: random.Random):
    clear_collection(arena_col)
    floor_mat, brick, floor_mr = mats["floor"]
    v1 = rng.uniform(0.025, 0.075)
    v2 = v1 * rng.uniform(1.15, 1.55)
    brick.inputs["Color1"].default_value = (v1, v1 * 1.02, v1 * 1.15, 1.0)
    brick.inputs["Color2"].default_value = (v2, v2 * 1.02, v2 * 1.12, 1.0)
    brick.inputs["Scale"].default_value = rng.uniform(1.1, 2.8)
    r_min = rng.uniform(0.16, 0.42)
    floor_mr.inputs["To Min"].default_value = r_min
    floor_mr.inputs["To Max"].default_value = min(0.85, r_min + rng.uniform(0.20, 0.38))

    # Floor & back/side barrier walls
    link_box(arena_col, "HN_Floor", size=(18.0, 18.0, 0.08), loc=(0.0, 0.0, -0.04), mat=floor_mat)

    wall_mat, wall_bsdf = mats["wall"]
    wv = rng.uniform(0.02, 0.09)
    wall_bsdf.inputs["Base Color"].default_value = (wv, wv * 1.03, wv * 1.18, 1.0)
    wall_bsdf.inputs["Roughness"].default_value = rng.uniform(0.35, 0.78)
    wall_y = rng.uniform(3.2, 6.2)
    link_box(arena_col, "HN_WallBack", size=(18.0, 0.2, 4.0), loc=(0.0, wall_y, 2.0), mat=wall_mat)
    link_box(arena_col, "HN_WallLeft", size=(0.2, 18.0, 4.0), loc=(-rng.uniform(3.4, 5.5), 0.0, 2.0), mat=wall_mat)
    link_box(arena_col, "HN_WallRight", size=(0.2, 18.0, 4.0), loc=(rng.uniform(3.4, 5.5), 0.0, 2.0), mat=wall_mat)

    # Structural barrier ribs / vertical posts / horizontal rails (very common false-alarm cues)
    metal_mat, _ = mats["metal"]
    for i in range(rng.randint(3, 6)):
        px = rng.uniform(-3.6, 3.6)
        link_box(
            arena_col, f"HN_Post_{i}",
            size=(rng.uniform(0.08, 0.22), rng.uniform(0.08, 0.22), rng.uniform(1.0, 3.2)),
            loc=(px, wall_y - 0.18, 1.0),
            mat=metal_mat,
        )
    # Horizontal arena low barrier rail
    rail_z = rng.uniform(0.28, 0.72)
    link_box(arena_col, "HN_Rail", size=(14.0, 0.12, 0.10), loc=(0.0, wall_y - rng.uniform(0.3, 1.4), rail_z), mat=metal_mat)
    if rng.random() < 0.7:
        link_box(arena_col, "HN_Bunker", size=(rng.uniform(0.6, 1.5), rng.uniform(0.4, 0.8), rng.uniform(0.35, 0.9)),
                 loc=(rng.uniform(-2.2, 2.2), rng.uniform(2.5, max(2.7, wall_y - 0.8)), 0.3),
                 rot=(0.0, 0.0, rng.uniform(-0.4, 0.4)), mat=wall_mat)

    # Subtle colored LED ribbon strip on the far arena barrier
    strip_mat, strip_em = mats["arena_strip"]
    strip_col = mood_cfg["strip"]
    if rng.random() < 0.85:
        strip_em.inputs["Color"].default_value = (*strip_col, 1.0)
        strip_em.inputs["Strength"].default_value = rng.uniform(4.0, 14.0)
        strip_len = rng.uniform(2.5, 9.0)
        strip_z = rng.uniform(0.10, 1.25)
        link_box(arena_col, "HN_ArenaStrip", size=(strip_len, 0.03, rng.uniform(0.015, 0.045)),
                 loc=(rng.uniform(-1.5, 1.5), wall_y - 0.14, strip_z), mat=strip_mat)
    # Occasional vertical background beacon strip
    if rng.random() < 0.5:
        link_box(arena_col, "HN_VertStrip", size=(0.025, 0.03, rng.uniform(0.35, 1.2)),
                 loc=(rng.uniform(-2.8, 2.8), wall_y - 0.14, rng.uniform(0.5, 1.5)), mat=strip_mat)

    # Scattered small arena background bokeh lights (pure emission spheres far back)
    if rng.random() < 0.75:
        for j in range(rng.randint(2, 6)):
            col_rgb = rng.choice(list(LED_PALETTE.values()))
            bm, _ = make_emission_mat(f"HN_Bokeh_{j}", col_rgb, rng.uniform(6.0, 20.0))
            link_sphere(arena_col, f"HN_BokehSphere_{j}", radius=rng.uniform(0.025, 0.065),
                        loc=(rng.uniform(-3.0, 3.0), wall_y - 0.12, rng.uniform(0.25, 2.2)), mat=bm)


def setup_mood_lights(scene, lights_col, mood_cfg, rng: random.Random):
    clear_collection(lights_col)
    if scene.world and scene.world.node_tree:
        bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg:
            bg.inputs["Color"].default_value = mood_cfg["world"]
            bg.inputs["Strength"].default_value = mood_cfg["world_str"] * rng.uniform(0.7, 1.35)

    for idx, (col_rgb, energy_range, z_range, x_range, y_range) in enumerate([
        (mood_cfg["key"], (300, 680), (2.2, 3.6), (-2.2, 2.2), (-1.8, 1.4)),
        (mood_cfg["fill"], (160, 420), (1.3, 2.6), (-3.0, 3.0), (-0.8, 2.8)),
        ((0.92, 0.94, 1.0), (55, 130), (0.8, 1.5), (-1.2, 1.2), (-1.2, -0.4)),
    ]):
        ld = bpy.data.lights.new(name=f"HN_Area_{idx}", type="AREA")
        ld.shape = "RECTANGLE"
        ld.size = rng.uniform(0.8, 2.2)
        ld.size_y = rng.uniform(0.6, 1.8)
        ld.color = col_rgb
        ld.energy = rng.uniform(*energy_range)
        lo = bpy.data.objects.new(name=f"HN_Area_{idx}", object_data=ld)
        lo.location = Vector((rng.uniform(*x_range), rng.uniform(*y_range), rng.uniform(*z_range)))
        direction = (Vector((0.0, 1.2, 0.45)) - lo.location).normalized()
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        lights_col.objects.link(lo)


def hide_orig_armor(orig_objs, hide: bool):
    for o in orig_objs:
        o.hide_render = hide


def build_category_props(cat: str, prop_col, orig_armor, orig_leds, orig_sticker_node, decal_paths: list[str], mats, rng: random.Random) -> Vector:
    clear_collection(prop_col)
    hide_orig_armor(orig_armor, True)
    body_mat, body_bsdf = mats["matte_black"]
    bv = rng.uniform(0.012, 0.040)
    body_bsdf.inputs["Base Color"].default_value = (bv, bv, bv * 1.08, 1.0)
    metal_mat, _ = mats["metal"]
    pellet_mat, _ = mats["pellet"]

    if cat == "empty_arena":
        return Vector((rng.uniform(-0.8, 0.8), rng.uniform(2.5, 4.5), rng.uniform(0.35, 1.15)))

    if cat == "single_led_bars":
        n_bars = rng.randint(1, 3)
        centers = []
        for i in range(n_bars):
            cname, crgb = rng.choice(list(LED_PALETTE.items()))
            em_mat, _ = make_emission_mat(f"HN_SingleLED_{i}_{cname}", crgb, rng.uniform(10.0, 26.0))
            bx = rng.uniform(-0.45, 0.45)
            by = rng.uniform(0.85, 1.85)
            bz = rng.uniform(0.34, 0.82)
            bar_len = rng.uniform(0.10, 0.32)
            bar_w = rng.uniform(0.011, 0.024)
            rot = (rng.uniform(-0.50, 0.50), rng.uniform(-0.60, 0.60), rng.uniform(-0.45, 0.45))
            if rng.random() < 0.75:
                link_box(prop_col, f"HN_BarBack_{i}", size=(bar_w * 2.4, bar_w * 1.6, bar_len * 1.18),
                         loc=(bx, by + 0.016, bz), rot=rot, mat=body_mat)
            link_box(prop_col, f"HN_SingleBar_{i}", size=(bar_w, bar_w * 0.85, bar_len),
                     loc=(bx, by, bz), rot=rot, mat=em_mat)
            centers.append(Vector((bx, by, bz)))
        return sum(centers, Vector()) / len(centers)

    if cat == "mismatched_bars":
        mode = rng.choice(["horizontal_pair", "l_or_t_shape", "mixed_color_pair", "unequal_skewed"])
        by = rng.uniform(0.85, 1.8)
        bz = rng.uniform(0.42, 0.78)
        cx = rng.uniform(-0.22, 0.22)
        if mode == "horizontal_pair":
            _, rgb1 = rng.choice(list(LED_PALETTE.items()))
            em1, _ = make_emission_mat("HN_Mis_H1", rgb1, rng.uniform(12.0, 24.0))
            w_bar = rng.uniform(0.20, 0.42)
            gap = rng.uniform(0.09, 0.22)
            link_box(prop_col, "HN_HBack", size=(w_bar * 1.15, 0.04, gap * 1.35), loc=(cx, by + 0.02, bz), mat=body_mat)
            link_box(prop_col, "HN_HBar1", size=(w_bar, 0.016, 0.018), loc=(cx, by, bz + gap * 0.5), mat=em1)
            link_box(prop_col, "HN_HBar2", size=(w_bar, 0.016, 0.018), loc=(cx, by, bz - gap * 0.5), mat=em1)
        elif mode == "l_or_t_shape":
            _, rgb1 = rng.choice(list(LED_PALETTE.items()))
            em1, _ = make_emission_mat("HN_Mis_LT", rgb1, rng.uniform(12.0, 24.0))
            link_box(prop_col, "HN_LT_V", size=(0.018, 0.016, 0.20), loc=(cx - 0.08, by, bz), mat=em1)
            link_box(prop_col, "HN_LT_H", size=(0.24, 0.016, 0.018), loc=(cx + 0.02, by, bz + rng.choice([-0.09, 0.0, 0.09])), mat=em1)
            link_box(prop_col, "HN_LT_Back", size=(0.30, 0.04, 0.26), loc=(cx, by + 0.025, bz), mat=metal_mat)
        elif mode == "mixed_color_pair":
            em_r, _ = make_emission_mat("HN_Mis_R", LED_PALETTE["red"], rng.uniform(12.0, 22.0))
            em_b, _ = make_emission_mat("HN_Mis_B", rng.choice([LED_PALETTE["blue"], LED_PALETTE["cyan"], LED_PALETTE["amber"]]), rng.uniform(12.0, 22.0))
            sep = rng.uniform(0.28, 0.50)
            link_box(prop_col, "HN_MC_Back", size=(sep + 0.14, 0.04, 0.18), loc=(cx, by + 0.025, bz), mat=body_mat)
            link_box(prop_col, "HN_MC_1", size=(0.016, 0.015, 0.12), loc=(cx - sep * 0.5, by, bz), rot=(0, 0.35, 0), mat=em_r)
            link_box(prop_col, "HN_MC_2", size=(0.016, 0.015, 0.16), loc=(cx + sep * 0.5, by, bz + 0.04), rot=(0, -0.45, 0), mat=em_b)
        else:
            _, rgb1 = rng.choice(list(LED_PALETTE.items()))
            em1, _ = make_emission_mat("HN_Mis_U", rgb1, rng.uniform(12.0, 24.0))
            link_box(prop_col, "HN_U_1", size=(0.015, 0.015, 0.07), loc=(cx - 0.14, by, bz - 0.06), rot=(0, 0.65, 0), mat=em1)
            link_box(prop_col, "HN_U_2", size=(0.018, 0.015, 0.28), loc=(cx + 0.12, by, bz + 0.05), rot=(0, -0.10, 0), mat=em1)
            link_box(prop_col, "HN_U_Back", size=(0.38, 0.05, 0.30), loc=(cx, by + 0.03, bz), mat=metal_mat)
        return Vector((cx, by, bz))

    if cat == "robot_chassis_clutter":
        cx = rng.uniform(-0.25, 0.25)
        cy = rng.uniform(1.05, 1.85)
        link_box(prop_col, "HN_Chassis", size=(rng.uniform(0.42, 0.62), rng.uniform(0.35, 0.52), rng.uniform(0.14, 0.22)),
                 loc=(cx, cy, 0.22), rot=(0, 0, rng.uniform(-0.55, 0.55)), mat=body_mat)
        for sx in (-0.26, 0.26):
            for sy in (-0.18, 0.18):
                link_cyl(prop_col, f"HN_Wheel_{sx}_{sy}", radius=0.078, depth=0.065,
                         loc=(cx + sx, cy + sy, 0.08), rot=(0.0, math.pi / 2.0, 0.0), mat=metal_mat)
        link_cyl(prop_col, "HN_Barrel", radius=0.018, depth=0.46,
                 loc=(cx + rng.uniform(-0.08, 0.08), cy - 0.16, 0.48),
                 rot=(math.pi / 2.0 + rng.uniform(-0.25, 0.25), 0.0, rng.uniform(-0.45, 0.45)), mat=metal_mat)
        link_box(prop_col, "HN_Turret", size=(0.24, 0.24, 0.20), loc=(cx, cy, 0.44),
                 rot=(0, 0, rng.uniform(-0.6, 0.6)), mat=body_mat)
        dot_mat, _ = make_emission_mat("HN_Dot", rng.choice([(0.1, 1.0, 0.2), (1.0, 0.1, 0.1), (0.1, 0.5, 1.0)]), 14.0)
        link_sphere(prop_col, "HN_Indicator", radius=0.012, loc=(cx + rng.uniform(-0.1, 0.1), cy - 0.13, 0.46), mat=dot_mat)
        for k in range(rng.randint(4, 9)):
            pr = rng.choice([0.009, 0.021])
            link_sphere(prop_col, f"HN_Pellet_{k}", radius=pr,
                        loc=(cx + rng.uniform(-0.6, 0.6), cy - rng.uniform(0.25, 0.85), pr), mat=pellet_mat)
        return Vector((cx, cy, 0.28))

    if cat == "one_sided_armor_half":
        # Verified in .blend: CAM sits at x=+1.41, sticker at x=-0.0079 (max X), LEDs at x=-0.0119
        # with normal (+1, 0, 0) -> armor FRONT is +X!
        # Rotating Z by -pi/2 maps +X -> -Y (facing our camera at y < 0).
        part = orig_armor[0]
        part.hide_render = False
        hide_left = rng.random() < 0.5
        for led_obj in orig_leds:
            if "左" in led_obj.name:
                led_obj.hide_render = hide_left
            else:
                led_obj.hide_render = not hide_left

        if orig_sticker_node["slot"] is not None:
            orig_sticker_node["slot"].material = body_mat

        led_mat = bpy.data.materials.get("LED | 红色内灯芯")
        if led_mat and led_mat.node_tree:
            em = next((n for n in led_mat.node_tree.nodes if n.type == "EMISSION"), None)
            if em:
                if rng.random() < 0.5:
                    rgb = (1.0, rng.uniform(0.008, 0.032), rng.uniform(0.001, 0.008))
                else:
                    rgb = (rng.uniform(0.006, 0.025), rng.uniform(0.08, 0.22), 1.0)
                exp_v = float(bpy.context.scene.view_settings.exposure)
                em_str = max(180.0, min(6000.0, rng.uniform(1800.0, 4200.0) * (2.0 ** (-exp_v - 2.5)) * 0.65))
                em.inputs["Color"].default_value = (*rgb, 1.0)
                em.inputs["Strength"].default_value = em_str
                print(f"[hard_negs] one_sided_half em_str={em_str:.1f} (exp={exp_v:.2f}) hide_left={hide_left}")

        target_pos = Vector((rng.uniform(-0.18, 0.18), rng.uniform(0.55, 0.95), rng.uniform(0.46, 0.64)))
        rot_e = Euler((rng.uniform(-0.08, 0.08), rng.uniform(-0.10, 0.10), -math.pi / 2.0 + rng.uniform(-0.35, 0.35)), "XYZ")
        part.animation_data_clear()
        part.rotation_mode = "XYZ"
        part.rotation_euler = rot_e
        local_center = Vector((-0.0079, 0.045, 0.064))
        part.location = target_pos - (rot_e.to_matrix() @ local_center)
        bpy.context.view_layer.update()

        # Occluder blocks ONLY the hidden LED edge (shifted slightly outward), leaving the visible LED & plate clear
        hidden_local = Vector((0.016, -0.042 if hide_left else 0.132, 0.064))
        hidden_world = part.matrix_world @ hidden_local
        link_box(prop_col, "HN_HalfOccluder", size=(0.048, 0.042, 0.17),
                 loc=(hidden_world.x, hidden_world.y, hidden_world.z),
                 rot=(0, 0, rot_e.z + math.pi / 2.0), mat=metal_mat)
        link_box(prop_col, "HN_Stand", size=(0.09, 0.08, max(0.20, target_pos.z - 0.04)),
                 loc=(target_pos.x, target_pos.y + 0.08, target_pos.z * 0.5 - 0.08), mat=body_mat)
        return target_pos

    if cat == "non_armor_signage":
        decal_mat, decal_tex, d_bsdf = mats["decal"]
        if decal_paths:
            dp = rng.choice(decal_paths)
            img = bpy.data.images.load(dp, check_existing=True)
            decal_tex.image = img
        if "Emission Color" in d_bsdf.inputs:
            decal_mat.node_tree.links.new(decal_tex.outputs["Color"], d_bsdf.inputs["Emission Color"])
            d_bsdf.inputs["Emission Strength"].default_value = rng.uniform(0.18, 0.50)
        cx = rng.uniform(-0.22, 0.22)
        cy = rng.uniform(0.85, 1.55)
        cz = rng.uniform(0.46, 0.70)
        yaw = rng.uniform(-0.42, 0.42)
        pitch = rng.uniform(-0.14, 0.14)
        sz = rng.uniform(0.20, 0.32)
        link_box(prop_col, "HN_SignBack", size=(sz * 1.15, 0.03, sz * 1.15),
                 loc=(cx, cy + 0.018, cz), rot=(pitch, 0.0, yaw), mat=body_mat)
        link_plane(prop_col, "HN_SignFace", size_x=sz, size_y=sz,
                   loc=(cx, cy - 0.002, cz), rot=(math.pi / 2.0 + pitch, 0.0, yaw), mat=decal_mat)
        if rng.random() < 0.6:
            _, rgb = rng.choice(list(LED_PALETTE.items()))
            em, _ = make_emission_mat("HN_SignStrip", rgb, rng.uniform(8.0, 18.0))
            link_box(prop_col, "HN_SignTopBar", size=(sz * 1.4, 0.018, 0.016),
                     loc=(cx, cy - 0.005, cz + sz * 0.72), rot=(0.0, 0.0, yaw), mat=em)
        return Vector((cx, cy, cz))

    return Vector((0.0, 1.4, 0.5))


def main():
    t0 = time.perf_counter()
    args = parse_args()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    decal_paths: list[str] = []
    if args.decals_json:
        dj = Path(args.decals_json)
        if dj.exists():
            decal_paths = json.loads(dj.read_text()).get("decals", [])

    scene = bpy.context.scene
    setup_gpu(scene, args.samples, args.width, args.height)

    # Collect original armor objects & hide default lights
    part = bpy.data.objects["Part"]
    led_l = bpy.data.objects["LED | 左"]
    led_r = bpy.data.objects["LED | 右"]
    orig_armor = [part, led_l, led_r]
    orig_leds = [led_l, led_r]
    orig_sticker_slot = part.material_slots[2] if len(part.material_slots) > 2 else None
    orig_sticker_mat = orig_sticker_slot.material if orig_sticker_slot else None
    orig_sticker_node = {"slot": orig_sticker_slot, "orig_mat": orig_sticker_mat}

    for o in bpy.data.objects:
        if o.type == "LIGHT":
            o.hide_render = True

    cam = bpy.data.objects["相机 | 装甲板"]
    scene.camera = cam

    arena_col = bpy.data.collections.new("HN_Arena")
    lights_col = bpy.data.collections.new("HN_Lights")
    prop_col = bpy.data.collections.new("HN_Props")
    scene.collection.children.link(arena_col)
    scene.collection.children.link(lights_col)
    scene.collection.children.link(prop_col)

    mats = {
        "floor": make_floor_grid_mat(),
        "wall": make_principled_mat("HN_Wall", (0.04, 0.045, 0.055), rough=0.55, metal=0.15, tex_scale=4.0),
        "metal": make_principled_mat("HN_Metal", (0.08, 0.09, 0.11), rough=0.38, metal=0.72, tex_scale=12.0),
        "matte_black": make_principled_mat("HN_MatteBlack", (0.02, 0.02, 0.024), rough=0.68, metal=0.08, tex_scale=30.0),
        "arena_strip": make_emission_mat("HN_ArenaStripMat", (0.3, 0.5, 1.0), 10.0),
        "pellet": make_principled_mat("HN_Pellet", (0.20, 0.96, 0.06), rough=0.35, metal=0.0),
        "decal": make_decal_mat("HN_DecalMat"),
    }
    # Slight emission on RM pellets so they pop like real ones
    p_bsdf = next(n for n in mats["pellet"][0].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    if "Emission Color" in p_bsdf.inputs:
        p_bsdf.inputs["Emission Color"].default_value = (0.20, 1.0, 0.08, 1.0)
        p_bsdf.inputs["Emission Strength"].default_value = 0.5

    mood_keys = list(LIGHT_MOODS.keys())
    items = []
    idx = 0
    for cat in CATEGORIES:
        for k in range(args.per_cat):
            # Cycle through all 4 moods (guarantees blue_purple appears in every category!)
            mood_name = mood_keys[k % len(mood_keys)]
            mood_cfg = LIGHT_MOODS[mood_name]

            build_arena(arena_col, mats, mood_cfg, rng)
            setup_mood_lights(scene, lights_col, mood_cfg, rng)
            focus_pt = build_category_props(cat, prop_col, orig_armor, orig_leds, orig_sticker_node, decal_paths, mats, rng)

            # Camera placed at realistic RM turret height, framing focus_pt with natural jitter
            if cat == "empty_arena":
                cam_loc = Vector((rng.uniform(-0.8, 0.8), rng.uniform(-0.9, 0.0), rng.uniform(0.45, 0.95)))
                target = focus_pt
                lens = rng.uniform(28.0, 44.0)
            else:
                cam_loc = Vector((rng.uniform(-0.30, 0.30), rng.uniform(-0.52, -0.10), rng.uniform(0.46, 0.74)))
                jitter = Vector((rng.uniform(-0.12, 0.12), 0.0, rng.uniform(-0.07, 0.07)))
                target = focus_pt + jitter
                lens = rng.uniform(32.0, 44.0)
            set_camera_look_at(cam, cam_loc, target, lens_mm=lens)

            # Optional mild depth of field
            cam.data.dof.use_dof = rng.random() < 0.45
            if cam.data.dof.use_dof:
                cam.data.dof.focus_distance = rng.uniform(1.2, 3.2)
                cam.data.dof.aperture_fstop = rng.uniform(4.0, 11.0)

            fname = f"hn_{idx:04d}_{cat}_{mood_name}.png"
            scene.render.filepath = str(out_dir / fname)
            bpy.ops.render.render(write_still=True)

            # Restore sticker material slot after one_sided_armor_half
            if orig_sticker_slot is not None and orig_sticker_mat is not None:
                orig_sticker_slot.material = orig_sticker_mat

            items.append({
                "index": idx,
                "filename": fname,
                "category": cat,
                "lighting_mood": mood_name,
                "width": args.width,
                "height": args.height,
            })
            print(f"[hard_negs] rendered {idx+1}/{len(CATEGORIES)*args.per_cat}: {fname}")
            idx += 1

    (out_dir / "metadata.json").write_text(json.dumps({"items": items, "elapsed_s": round(time.perf_counter() - t0, 2)}, indent=2))
    print(f"[hard_negs] DONE! {len(items)} pure-synthetic hard negatives in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
