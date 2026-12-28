#!/usr/bin/env python3
"""Render orthographic front-view Blender armor seeds for ArmorDatasetConverter backfill.

Renders Red-3 and Blue-3 orthographic templates from blender/armor_A_B1_red.blend
with exact outer light-bar diffuser 4-keypoint GT (lt, lb, rb, rt) and calibrated
low-exposure optical appearance matching real RM industrial cameras.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default="tmp/blender_seeds_3")
    p.add_argument("--per-color", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--samples", type=int, default=24)
    return p.parse_args(argv)


def setup_gpu(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.use_denoising = True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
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
                print(f"[render_blender_seeds] Using Cycles {backend} GPU")
                return
        except Exception:
            continue
    scene.cycles.device = "CPU"


def get_diffuser_bounds(part_obj):
    """Extract exact outer frosted diffuser (material index 1) Y/Z bounds in Part local space."""
    mesh = part_obj.data
    mid_y = 0.045
    left_v, right_v = [], []
    for poly in mesh.polygons:
        if poly.material_index == 1:
            for vi in poly.vertices:
                co = mesh.vertices[vi].co
                (left_v if co.y < mid_y else right_v).append(co)
    ly = (min(v.y for v in left_v) + max(v.y for v in left_v)) * 0.5
    ry = (min(v.y for v in right_v) + max(v.y for v in right_v)) * 0.5
    z_min = min(v.z for v in left_v + right_v)
    z_max = max(v.z for v in left_v + right_v)
    return ly, ry, z_min, z_max


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    setup_gpu(scene)
    scene.cycles.samples = args.samples
    scene.render.use_compositing = False
    scene.render.image_settings.file_format = "PNG"

    part = bpy.data.objects["Part"]
    cam = bpy.data.objects["相机 | 装甲板"]
    scene.camera = cam

    # Place Part cleanly at origin with front facing +X
    part.location = Vector((0.0, 0.0, 0.0))
    part.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    bpy.context.view_layer.update()

    # Exact physical bounds of Part in Y (width) and Z (height)
    bb = [Vector(c) for c in part.bound_box]
    y_min = min(v.y for v in bb)
    y_max = max(v.y for v in bb)
    z_min = min(v.z for v in bb)
    z_max = max(v.z for v in bb)
    width_m = y_max - y_min   # ~0.141 m
    height_m = z_max - z_min  # ~0.130 m
    cy = (y_min + y_max) * 0.5
    cz = (z_min + z_max) * 0.5

    # Orthographic camera looking from +X toward -X, aligned with Part center
    # Resolution preserves exact physical aspect ratio (3000 px/m -> ~423 x 390)
    res_x = 424
    res_y = int(round(res_x * (height_m / width_m)))
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100

    cam.data.type = "ORTHO"
    cam.data.ortho_scale = width_m
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.dof.use_dof = False
    cam.location = Vector((1.0, cy, cz))
    # Look along -X with +Z up and +Y to the right:
    # In Blender camera local space, -Z is view dir, +Y is up, +X is right.
    # Euler (pi/2, 0, pi/2) maps local +X -> world +Y, local +Y -> world +Z, local -Z -> world -X.
    cam.rotation_euler = Euler((1.57079632679, 0.0, 1.57079632679), "XYZ")
    bpy.context.view_layer.update()

    # Exact normalized 4-corner GT keypoints on the orthographic seed (lt, lb, rb, rt)
    # In image coords: u = (y - y_min) / width_m, v = (z_max - z) / height_m
    ly, ry, dz_min, dz_max = get_diffuser_bounds(part)
    u_l = (ly - y_min) / width_m
    u_r = (ry - y_min) / width_m
    v_t = (z_max - dz_max) / height_m
    v_b = (z_max - dz_min) / height_m
    kpts_norm = [
        [round(u_l, 5), round(v_t, 5)],  # lt
        [round(u_l, 5), round(v_b, 5)],  # lb
        [round(u_r, 5), round(v_b, 5)],  # rb
        [round(u_r, 5), round(v_t, 5)],  # rt
    ]

    lights = [o for o in bpy.data.objects if o.type == "LIGHT"]
    base_light_energies = {l.name: l.data.energy for l in lights}

    em_node = None
    mat = bpy.data.materials.get("LED | 红色内灯芯")
    if mat and mat.node_tree:
        for n in mat.node_tree.nodes:
            if n.type == "EMISSION":
                em_node = n
                break

    bg_node = None
    if scene.world and scene.world.node_tree:
        for n in scene.world.node_tree.nodes:
            if n.type == "BACKGROUND":
                bg_node = n
                break
    if bg_node is not None:
        bg_node.inputs[0].default_value = (0.002, 0.002, 0.002, 1.0)
        bg_node.inputs[1].default_value = 1.0

    seeds = []
    for color_name in ("red", "blue"):
        for k in range(args.per_color):
            # Cover both low-exposure competition cameras and brighter XJTLU lab frames
            light_scale = rng.uniform(0.25, 1.8)
            for l in lights:
                l.data.energy = base_light_energies[l.name] * light_scale * rng.uniform(0.75, 1.25)

            exposure = rng.uniform(-4.2, -1.6)
            scene.view_settings.exposure = exposure
            emission_str = rng.uniform(800.0, 2200.0)

            if em_node is not None:
                if color_name == "red":
                    # Crimson outer rim with warm orange-white overexposed core
                    em_node.inputs[0].default_value = (1.0, rng.uniform(0.015, 0.045), rng.uniform(0.002, 0.008), 1.0)
                else:
                    # Cyan-white overexposed core matching real blue LED RGB profile
                    em_node.inputs[0].default_value = (rng.uniform(0.01, 0.05), rng.uniform(0.20, 0.38), 1.0, 1.0)
                em_node.inputs[1].default_value = emission_str

            fname = f"seed_{color_name}_3_{k:02d}.png"
            scene.render.filepath = str(out_dir / fname)
            bpy.ops.render.render(write_still=True)

            seeds.append(
                {
                    "file": fname,
                    "color": color_name,
                    "color_id": 0 if color_name == "red" else 1,
                    "vehicle_id": 3,
                    "width_m": round(width_m, 5),
                    "height_m": round(height_m, 5),
                    "keypoints_norm": kpts_norm,
                    "exposure": round(exposure, 2),
                    "emission": round(emission_str, 1),
                    "light_scale": round(light_scale, 3),
                }
            )
            print(f"[render_blender_seeds] Rendered {fname} exp={exposure:.2f} light={light_scale:.2f}")

    meta = {
        "width_m": round(width_m, 5),
        "height_m": round(height_m, 5),
        "res_x": res_x,
        "res_y": res_y,
        "keypoints_norm": kpts_norm,
        "seeds": seeds,
    }
    (out_dir / "seeds_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"[render_blender_seeds] Done! Saved {len(seeds)} seeds to {out_dir}")


if __name__ == "__main__":
    main()
