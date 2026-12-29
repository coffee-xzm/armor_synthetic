#!/usr/bin/env python3
"""Domain-randomized Mode B (0% armor) RMUC hard-negative generator.

Uses blender/rmuc_arena_lookdev.blend in STRICT Mode B:
  - Armor_Base_Outpost_Raw.hide_render = True
  - Armor_Slot_Covers.hide_render = False
  - Raycast clearance checks so no frame stares into a blank wall.
  - Weighted sampling over high-value arena hard negatives:
      rune_housing, base_surround, outpost_surround, led_floor, ramps_corners, free_turret
  - Mixed lighting moods (dark competition + bright lab/gym) with continuous DR jitter.
  - Never saves edits back to the .blend file.

Usage (on RTX 4090):
  blender --background blender/rmuc_arena_lookdev.blend --python-exit-code 1 \
      --python tools/blender_render_rmuc_negs.py -- \
      --out-dir tmp/rmuc_neg_pool --count 1200 --val-count 200 \
      --width 960 --height 576 --samples 16 --seed 42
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from blender_lookdev_rmuc import MOODS, set_camera_look_at, set_mode_b, setup_gpu
from blender_scan_rmuc_modeB import collect_mood_handles

MOOD_WEIGHTS = [
    ("comp_dark_blue_purple", 0.28),
    ("comp_dark_red_vs_blue", 0.28),
    ("lab_bright_cool", 0.24),
    ("lab_bright_warm", 0.20),
]

CATEGORY_WEIGHTS = [
    ("rune_housing", 0.20),
    ("base_surround", 0.18),
    ("outpost_surround", 0.16),
    ("led_floor", 0.16),
    ("ramps_corners", 0.15),
    ("free_turret", 0.15),
]

# Key arena landmark centers (from rmuc_audit.md, floor ~ z=-1.60, center y=1.62)
BASES = [Vector((11.58, 1.62, -0.58)), Vector((-11.58, 1.62, -0.58))]
OUTPOSTS = [Vector((3.08, 5.52, -0.22)), Vector((-3.08, -2.27, -0.22))]
RUNE_CENTER = Vector((0.0, 1.62, 0.05))
RUNE_SUB = Vector((0.0, 1.62, -0.58))
CORNERS = [
    Vector((12.6, -4.9, -0.60)),
    Vector((-12.6, 8.2, -0.60)),
    Vector((12.4, 8.0, -0.62)),
    Vector((-12.4, -4.8, -0.62)),
]


def weighted_choice(rng: random.Random, pairs):
    r = rng.random()
    acc = 0.0
    for k, w in pairs:
        acc += w
        if r <= acc:
            return k
    return pairs[-1][0]


def has_clearance(scene, depsgraph, loc: Vector, target: Vector, min_dist: float = 2.0) -> bool:
    """Reject poses clipped inside/behind walls or staring closely at a blank surface."""
    fwd = target - loc
    dist_tgt = fwd.length
    if dist_tgt < 0.8:
        return False
    fwd_n = fwd / dist_tgt

    # Center ray + ±10 deg horizontal rays
    req = min(min_dist, max(1.0, dist_tgt * 0.72))
    for yaw_deg in (0.0, -10.0, 10.0):
        d = Euler((0.0, 0.0, math.radians(yaw_deg))).to_matrix() @ fwd_n
        hit, hit_loc, _, _, obj, _ = scene.ray_cast(depsgraph, loc, d, distance=req)
        if hit:
            # Allow hitting the actual intended close-up object if it's already >= 1.1 m away
            if yaw_deg == 0.0 and (hit_loc - loc).length < min(min_dist, dist_tgt * 0.55):
                return False
            if yaw_deg != 0.0 and (hit_loc - loc).length < 1.15:
                return False

    # Avoid clipping inside low obstacles or under the floor
    hit_up, hit_loc_u, _, _, _, _ = scene.ray_cast(depsgraph, loc, Vector((0, 0, 1)), distance=1.0)
    if hit_up and (hit_loc_u - loc).length < 0.35:
        return False
    hit_dn, hit_loc_d, _, _, _, _ = scene.ray_cast(depsgraph, loc, Vector((0, 0, -1)), distance=6.0)
    if not hit_dn or (loc - hit_loc_d).length < 0.22:
        return False

    return True


def jitter_point_polar(rng: random.Random, center: Vector, r_min: float, r_max: float, z_min: float, z_max: float) -> Vector:
    ang = rng.uniform(0.0, 2.0 * math.pi)
    r = rng.uniform(r_min, r_max)
    return Vector((center.x + r * math.cos(ang), center.y + r * math.sin(ang), rng.uniform(z_min, z_max)))


def sample_camera_pose(rng: random.Random, scene, depsgraph, cat: str):
    """Sample a valid camera (loc, target, lens_mm, roll_deg) with clearance checking."""
    for _ in range(40):
        roll = rng.uniform(-6.0, 6.0)
        if cat == "rune_housing":
            tgt = (RUNE_SUB if rng.random() < 0.55 else RUNE_CENTER) + Vector((
                rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7), rng.uniform(-0.35, 0.45)
            ))
            loc = jitter_point_polar(rng, RUNE_CENTER, 2.0, 6.5, -1.25, 0.45)
            lens = rng.uniform(22.0, 44.0)
            min_d = 1.65

        elif cat == "base_surround":
            base = rng.choice(BASES)
            tgt = base + Vector((rng.uniform(-1.3, 1.3), rng.uniform(-1.6, 1.6), rng.uniform(-0.45, 0.45)))
            loc = jitter_point_polar(rng, base, 2.2, 6.8, -1.28, 0.30)
            # Keep inside arena hall
            loc.x = max(-13.1, min(13.1, loc.x))
            loc.y = max(-5.5, min(8.7, loc.y))
            lens = rng.uniform(22.0, 46.0)
            min_d = 1.7

        elif cat == "outpost_surround":
            op = rng.choice(OUTPOSTS)
            tgt = op + Vector((rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9), rng.uniform(-0.55, 0.45)))
            loc = jitter_point_polar(rng, op, 1.8, 5.8, -1.25, 0.55)
            lens = rng.uniform(22.0, 44.0)
            min_d = 1.4

        elif cat == "led_floor":
            # Low grazing turret angles across floor strips, raised-lane step LEDs, and reflections
            anchor = Vector((rng.uniform(-10.5, 10.5), rng.uniform(-4.0, 7.2), rng.uniform(-1.48, -1.10)))
            ang = rng.uniform(0.0, 2.0 * math.pi)
            dist = rng.uniform(2.8, 7.5)
            loc = Vector((anchor.x + dist * math.cos(ang), anchor.y + dist * math.sin(ang), rng.uniform(-1.28, -0.72)))
            loc.x = max(-12.9, min(12.9, loc.x))
            loc.y = max(-5.3, min(8.5, loc.y))
            tgt = anchor
            lens = rng.uniform(20.0, 40.0)
            min_d = 1.8

        elif cat == "ramps_corners":
            if rng.random() < 0.55:
                c = rng.choice(CORNERS)
                tgt = c + Vector((rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2), rng.uniform(-0.35, 0.45)))
                loc = jitter_point_polar(rng, c, 3.0, 7.5, -1.25, -0.25)
                loc.x = max(-12.8, min(12.8, loc.x))
                loc.y = max(-5.2, min(8.4, loc.y))
            else:
                tgt = Vector((rng.uniform(-8.0, 8.0), rng.uniform(-2.0, 6.0), rng.uniform(-1.35, -0.45)))
                loc = Vector((rng.uniform(-11.8, 11.8), rng.uniform(-4.5, 7.8), rng.uniform(-1.22, -0.35)))
            lens = rng.uniform(20.0, 38.0)
            min_d = 2.0

        else:  # free_turret
            elevated = rng.random() < 0.12
            loc = Vector((
                rng.uniform(-12.4, 12.4),
                rng.uniform(-5.0, 8.2),
                rng.uniform(0.3, 2.8) if elevated else rng.uniform(-1.28, -0.42),
            ))
            ang = rng.uniform(0.0, 2.0 * math.pi)
            dist = rng.uniform(3.5, 11.0)
            tgt = Vector((
                max(-13.2, min(13.2, loc.x + dist * math.cos(ang))),
                max(-5.6, min(8.8, loc.y + dist * math.sin(ang))),
                rng.uniform(-1.25, 0.35),
            ))
            lens = rng.uniform(18.0, 42.0)
            min_d = 2.2

        if has_clearance(scene, depsgraph, loc, tgt, min_dist=min_d):
            return loc, tgt, lens, roll

    # Safe fallback (center diagonal)
    return Vector((-5.5, -1.5, -0.82)), Vector((4.5, 3.8, -0.55)), 26.0, 0.0


def apply_mood_dr(scene, rng: random.Random, mood_name: str, handles):
    emissive_mats, floor_mats, wall_bsdf, fix_em, panels, side_lights = handles
    cfg = MOODS[mood_name]

    is_bright = mood_name.startswith("lab_")
    exp_jit = rng.uniform(-0.35, 0.18) if is_bright else rng.uniform(-0.42, 0.42)
    scene.view_settings.exposure = cfg["exposure"] + exp_jit

    if scene.world and scene.world.node_tree:
        bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg:
            ws = rng.uniform(0.65, 1.35)
            bg.inputs["Color"].default_value = cfg["world_color"]
            bg.inputs["Strength"].default_value = cfg["world_str"] * ws

    p_scale = rng.uniform(0.65, 1.18) if is_bright else rng.uniform(0.62, 1.42)
    for ld in panels:
        tint = (rng.uniform(0.92, 1.08), rng.uniform(0.92, 1.08), rng.uniform(0.92, 1.08))
        ld.color = tuple(max(0.05, min(1.0, c * t)) for c, t in zip(cfg["panel_color"], tint))
        ld.energy = cfg["panel_energy"] * p_scale * rng.uniform(0.85, 1.15)

    # Occasional red/blue side-light swap for color diversity
    wc, ec = cfg["west_color"], cfg["east_color"]
    if rng.random() < 0.35:
        wc, ec = ec, wc
    side_lights["west"].color = wc
    side_lights["west"].energy = cfg["west_energy"] * rng.uniform(0.55, 1.45)
    side_lights["east"].color = ec
    side_lights["east"].energy = cfg["east_energy"] * rng.uniform(0.55, 1.45)

    wall_bsdf.inputs["Base Color"].default_value = cfg["wall_tint"]
    fix_em.inputs["Color"].default_value = (*cfg["fixture_color"], 1.0)
    fix_em.inputs["Strength"].default_value = cfg["fixture_em"] * rng.uniform(0.55, 1.45)

    # Span deep saturated crimson (2.8) up to slightly brighter/bloomy LEDs (8.5)
    led_cam = rng.uniform(2.8, 8.5)
    led_bnc = led_cam * rng.uniform(2.0, 3.3)
    for _, cname, em_cam, em_bnc in emissive_mats:
        mult = 0.52 if cname == "cyan" else (0.78 if cname == "green" else 1.0)
        em_cam.inputs["Strength"].default_value = led_cam * mult
        em_bnc.inputs["Strength"].default_value = led_bnc * mult

    r_shift = rng.uniform(-0.04, 0.08)
    coat_jit = rng.uniform(0.75, 1.30)
    for _, bsdf, mr in floor_mats:
        mr.inputs["To Min"].default_value = max(0.08, cfg["floor_r_min"] + r_shift)
        mr.inputs["To Max"].default_value = min(0.72, cfg["floor_r_max"] + r_shift)
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = min(0.45, cfg["floor_coat"] * coat_jit)


def main():
    t0 = time.perf_counter()
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--count", type=int, default=1200, help="Total frames (last --val-count go to val/)")
    ap.add_argument("--val-count", type=int, default=200)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=576)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir).resolve()
    raw_train = out_dir / "raw_train"
    raw_val = out_dir / "raw_val"
    raw_train.mkdir(parents=True, exist_ok=True)
    raw_val.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    setup_gpu(scene, args.width, args.height, args.samples)
    set_mode_b(True)

    raw_col = bpy.data.collections["Armor_Base_Outpost_Raw"]
    cov_col = bpy.data.collections["Armor_Slot_Covers"]
    assert raw_col.hide_render is True and cov_col.hide_render is False, "Mode B verification failed!"

    handles = collect_mood_handles()
    cam = scene.camera
    if cam is None:
        cam = bpy.data.objects.new("NegCam", bpy.data.cameras.new("NegCam"))
        scene.collection.objects.link(cam)
        scene.camera = cam

    depsgraph = bpy.context.evaluated_depsgraph_get()
    n_train = args.count - args.val_count
    rng = random.Random(args.seed)
    records = []

    for i in range(args.count):
        split = "train" if i < n_train else "val"
        cat = weighted_choice(rng, CATEGORY_WEIGHTS)
        mood = weighted_choice(rng, MOOD_WEIGHTS)
        loc, tgt, lens, roll_deg = sample_camera_pose(rng, scene, depsgraph, cat)
        apply_mood_dr(scene, rng, mood, handles)
        set_camera_look_at(cam, loc, tgt, lens_mm=lens)
        if abs(roll_deg) > 0.05:
            q_roll = Euler((0.0, 0.0, math.radians(roll_deg))).to_quaternion()
            cam.rotation_euler = (cam.rotation_euler.to_quaternion() @ q_roll).to_euler()

        dst_dir = raw_train if split == "train" else raw_val
        fname = f"rmuc_neg_{split}_{i:05d}_{cat}.png"
        scene.render.filepath = str(dst_dir / fname)
        bpy.ops.render.render(write_still=True)

        records.append({
            "idx": i,
            "split": split,
            "category": cat,
            "mood": mood,
            "filename": fname,
            "raw_path": str(dst_dir / fname),
            "loc": [round(x, 3) for x in loc],
            "tgt": [round(x, 3) for x in tgt],
            "lens_mm": round(lens, 2),
        })
        if (i + 1) % 50 == 0 or i < 5 or i + 1 == args.count:
            el = time.perf_counter() - t0
            rate = (i + 1) / max(1e-3, el)
            print(f"[rmuc_neg] {i+1}/{args.count} ({split}/{cat}/{mood}) {el:.1f}s ({rate:.2f} img/s)")

    (out_dir / "manifest.json").write_text(json.dumps({
        "mode": "B",
        "armor_raw_hidden": True,
        "slot_covers_visible": True,
        "seed": args.seed,
        "total": args.count,
        "n_train": n_train,
        "n_val": args.val_count,
        "resolution": [args.width, args.height],
        "samples": args.samples,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "records": records,
    }, indent=2))
    print(f"[rmuc_neg] DONE {args.count} images in {time.perf_counter() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
