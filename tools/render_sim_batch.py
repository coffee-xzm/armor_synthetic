#!/usr/bin/env python3
"""Procedural randomized armor synthesis using Blender 5.x Cycles (GPU/OPTIX).

Designed to work natively with blender/armor_A_B1_red.blend (Blender 5.2+),
exporting RGB renders + exact sub-pixel 3D->2D Ground Truth 4 keypoints + metadata.

Usage:
  /home/coffee/blender-5.2.2-linux-x64/blender --background \
      blender/armor_A_B1_red.blend --python tools/render_sim_batch.py -- \
      --out tmp/sim_batch_3 --num 36 --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Vector


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default="tmp/sim_batch_3")
    p.add_argument("--num", type=int, default=36)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--samples", type=int, default=32)
    return p.parse_args(argv)


def setup_gpu(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpu_found = False
            for d in prefs.devices:
                if d.type == backend:
                    d.use = True
                    gpu_found = True
                else:
                    d.use = False
            if gpu_found:
                scene.cycles.device = "GPU"
                print(f"[render_sim_batch] Using Cycles {backend} GPU")
                return
        except Exception:
            continue
    scene.cycles.device = "CPU"
    print("[render_sim_batch] Falling back to CPU")


def get_led_emission_node():
    mat = bpy.data.materials.get("LED | 红色内灯芯")
    if mat and mat.node_tree:
        for n in mat.node_tree.nodes:
            if n.type == "EMISSION":
                return n
    return None


def get_world_bg_node(scene):
    if scene.world and scene.world.node_tree:
        for n in scene.world.node_tree.nodes:
            if n.type == "BACKGROUND":
                return n
    return None


def look_at(obj, target: Vector, roll_rad: float = 0.0):
    direction = target - obj.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    mat = rot_quat.to_matrix().to_4x4()
    if abs(roll_rad) > 1e-6:
        mat = mat @ Matrix.Rotation(roll_rad, 4, "Z")
    obj.rotation_euler = mat.to_euler()


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    out_dir = Path(args.out).resolve()
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    at_dir = out_dir / 'labels_at'
    rm_dir = out_dir / 'labels_rm'
    for directory in (at_dir, rm_dir):
        directory.mkdir(exist_ok=True)

    scene = bpy.context.scene
    setup_gpu(scene)
    scene.cycles.samples = args.samples
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x = 1440
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100

    part = bpy.data.objects["Part"]
    anchors = [scene.objects['Armor.KP.' + corner] for corner in ('TL', 'BL', 'BR', 'TR')]
    # world_to_camera_view projects before compositor distortion.
    if scene.compositing_node_group:
        for node in scene.compositing_node_group.nodes:
            if node.type == 'LENSDIST':
                node.mute = True
    cam = bpy.data.objects["相机 | 装甲板"]
    scene.camera = cam

    lights = [o for o in bpy.data.objects if o.type == "LIGHT"]
    base_light_energies = {l.name: l.data.energy for l in lights}
    em_node = get_led_emission_node()
    bg_node = get_world_bg_node(scene)

    armor_local_center = sum((obj.location for obj in anchors), Vector()) / 4

    # Stratified distance buckets: near (1.0-2.0m), mid (2.0-3.5m), far (3.5-5.5m)
    dist_buckets = [
        ("near", 1.0, 2.0),
        ("mid", 2.0, 3.5),
        ("far", 3.5, 5.5),
    ]

    records = []
    w = scene.render.resolution_x
    h = scene.render.resolution_y

    for i in range(args.num):
        bucket_name, d_min, d_max = dist_buckets[i % len(dist_buckets)]
        dist = rng.uniform(d_min, d_max)
        color_name = "red" if (i % 2 == 0) else "blue"

        # Armor pose randomization:
        # In armor_A_B1_red.blend, Part front faces +X.
        yaw_deg = rng.uniform(-48.0, 48.0)
        pitch_deg = rng.uniform(-22.0, 22.0)  # around 0 (armor has slight built-in tilt or flat)
        roll_deg = rng.uniform(-12.0, 12.0)

        part.location = Vector((0.0, 0.0, 0.0))
        part.rotation_euler = Euler(
            (math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)),
            "XYZ",
        )
        bpy.context.view_layer.update()

        armor_world_center = part.matrix_world @ armor_local_center

        # Place camera at +X = dist, with slight vertical offset, aiming near armor center
        # Add random aim offset so armor lands across [0.18, 0.82] of the image
        cam_z_offset = rng.uniform(-0.18, 0.28) * dist
        cam.location = Vector(
            (armor_world_center.x + dist, armor_world_center.y, armor_world_center.z + cam_z_offset)
        )

        # Compute FOV half-extents at distance `dist` to keep armor inside [0.18, 0.82]
        # focal_length = 8mm, sensor_w = 4.97mm -> half_w = dist * (4.97 / 2 / 8)
        half_w = dist * (cam.data.sensor_width * 0.5 / cam.data.lens)
        half_h = half_w * (h / w)
        aim_offset_y = rng.uniform(-0.55, 0.55) * half_w
        aim_offset_z = rng.uniform(-0.50, 0.50) * half_h
        aim_target = armor_world_center + Vector((0.0, aim_offset_y, aim_offset_z))
        cam_roll_deg = rng.uniform(-6.0, 6.0)
        look_at(cam, aim_target, math.radians(cam_roll_deg))

        # Appearance & camera physics randomization
        emission_str = rng.uniform(600.0, 2600.0)
        exposure = rng.uniform(-4.8, -2.6)
        scene.view_settings.exposure = exposure

        if em_node is not None:
            if color_name == "red":
                em_node.inputs[0].default_value = (1.0, rng.uniform(0.01, 0.05), rng.uniform(0.005, 0.025), 1.0)
            else:
                em_node.inputs[0].default_value = (rng.uniform(0.005, 0.04), rng.uniform(0.12, 0.28), 1.0, 1.0)
            em_node.inputs[1].default_value = emission_str

        # Randomize ambient lights
        light_scale = rng.uniform(0.3, 2.2)
        for l in lights:
            l.data.energy = base_light_energies[l.name] * light_scale * rng.uniform(0.6, 1.4)

        # Randomize dark arena background
        if bg_node is not None:
            bg_val = rng.uniform(0.004, 0.045)
            bg_node.inputs[0].default_value = (
                bg_val * rng.uniform(0.85, 1.15),
                bg_val * rng.uniform(0.85, 1.15),
                bg_val * rng.uniform(0.85, 1.15),
                1.0,
            )
            bg_node.inputs[1].default_value = 1.0

        bpy.context.view_layer.update()

        kpts_2d = []
        normalized = []
        for anchor in anchors:
            co = world_to_camera_view(scene, cam, anchor.matrix_world.translation)
            if co.z <= 0 or not (0 <= co.x <= 1 and 0 <= co.y <= 1):
                raise ValueError(f'Frame {i}: {anchor.name} outside camera view')
            normalized.extend((co.x, 1.0 - co.y))
            px = float(co.x * w)
            py = float((1.0 - co.y) * h)
            kpts_2d.append([round(px, 3), round(py, 3)])

        img_name = f"sim_{i:03d}_{bucket_name}_{color_name}.png"
        scene.render.filepath = str(img_dir / img_name)
        bpy.ops.render.render(write_still=True)
        label_name = Path(img_name).with_suffix('.txt')
        coords = ' '.join(f'{value:.9f}' for value in normalized)
        color_id = 1 if color_name == 'red' else 0
        (at_dir / label_name).write_text(f'{color_id} 3 {coords}\n')
        (rm_dir / label_name).write_text(f'{coords} 3 {color_id}\n')

        records.append(
            {
                "id": i,
                "file": f"images/{img_name}",
                "width": w,
                "height": h,
                "bucket": bucket_name,
                "color": color_name,
                "class_gt": "3",
                "distance_m": round(dist, 3),
                "yaw_deg": round(yaw_deg, 2),
                "pitch_deg": round(pitch_deg, 2),
                "roll_deg": round(roll_deg, 2),
                "emission": round(emission_str, 1),
                "exposure": round(exposure, 2),
                "gt_keypoints": kpts_2d,
            }
        )
        print(f"[{i+1}/{args.num}] Rendered {img_name} dist={dist:.2f}m yaw={yaw_deg:.1f}deg")

    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps({"samples": records}, indent=2, ensure_ascii=False))
    print(f"[render_sim_batch] Done! Saved {len(records)} images and {meta_path}")


if __name__ == "__main__":
    main()
