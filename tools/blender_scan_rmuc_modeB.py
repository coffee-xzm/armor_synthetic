#!/usr/bin/env python3
"""Render a thorough Mode B (0% armor) sweep of blender/rmuc_arena_lookdev.blend
for v3b_8000 leakage/hard-negative scanning.

Mode B guarantees:
  - Armor_Base_Outpost_Raw.hide_render = True
  - Armor_Slot_Covers.hide_render = False
  - Zero edits saved back to the .blend file.

Views (32 total):
  - 4 close-ups on East Base (3 side angles + 1 elevated top angle)
  - 4 close-ups on West Base (3 side angles + 1 elevated top angle)
  - 4 close-ups on North Outpost (3 side angles + 1 elevated top angle)
  - 4 close-ups on South Outpost (3 side angles + 1 elevated top angle)
  - 16 arena-wide turret & overview shots (rune, ramps, barriers, corners, lanes, top-down)
Mixed across all 4 lighting moods (comp_dark_blue_purple, comp_dark_red_vs_blue,
lab_bright_cool, lab_bright_warm).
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from blender_lookdev_rmuc import MOODS, is_emissive_name, set_camera_look_at, set_mode_b, setup_gpu


def collect_mood_handles():
    panels = [o.data for o in bpy.data.objects if o.type == "LIGHT" and o.name.startswith("RMUC_Rig_Panel_")]
    side_lights = {
        "west": bpy.data.objects["RMUC_Rig_West"].data,
        "east": bpy.data.objects["RMUC_Rig_East"].data,
    }
    wall_mat = bpy.data.materials["Hall_Wall"]
    wall_bsdf = next(n for n in wall_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    fix_mat = bpy.data.materials["Hall_Fixture"]
    fix_em = next(n for n in fix_mat.node_tree.nodes if n.type == "EMISSION")

    emissive_mats = []
    floor_mats = []
    for m in bpy.data.materials:
        if not m.node_tree:
            continue
        em_info = is_emissive_name(m.name)
        if em_info is not None:
            cname = em_info[0]
            mix = next((n for n in m.node_tree.nodes if n.type == "MIX_SHADER"), None)
            if mix and mix.inputs[1].is_linked and mix.inputs[2].is_linked:
                em_bnc = mix.inputs[1].links[0].from_node
                em_cam = mix.inputs[2].links[0].from_node
                emissive_mats.append((m.name, cname, em_cam, em_bnc))
        elif m.name == "Arena.Color_333333.004":
            bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            mr = next((n for n in m.node_tree.nodes if n.type == "MAP_RANGE" and n.outputs["Result"].is_linked and any(l.to_socket.name == "Roughness" for l in n.outputs["Result"].links)), None)
            if bsdf and mr:
                floor_mats.append((m.name, bsdf, mr))

    return emissive_mats, floor_mats, wall_bsdf, fix_em, panels, side_lights


def apply_mood_loaded(scene, mood_name: str, handles):
    emissive_mats, floor_mats, wall_bsdf, fix_em, panels, side_lights = handles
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


def build_views():
    views = []

    def add_cluster(prefix, cx, cy, z_side, z_top, r_side, lens_side=36.0, angle_deg_list=(0, 120, 240)):
        tgt = Vector((cx, cy, z_side))
        for i, ang in enumerate(angle_deg_list):
            rad = math.radians(ang)
            loc = Vector((cx + r_side * math.cos(rad), cy + r_side * math.sin(rad), z_side + 0.08))
            views.append((f"{prefix}_side{i}", loc, tgt, lens_side, "cluster_closeup"))
        # Elevated angle inspecting top armor mount
        loc_top = Vector((cx - 0.55 * r_side, cy - 0.35 * r_side, z_top))
        views.append((f"{prefix}_top", loc_top, Vector((cx, cy, z_side + 0.16)), 34.0, "cluster_closeup"))

    # East Base (11.58, 1.62, -0.50) — faces at 180°, 60°, 300°
    add_cluster("east_base", 11.58, 1.62, -0.52, 0.25, 1.05, lens_side=32.0, angle_deg_list=(180, 60, 300))
    # West Base (-11.58, 1.62, -0.50) — faces at 0°, 120°, 240°
    add_cluster("west_base", -11.58, 1.62, -0.52, 0.25, 1.05, lens_side=32.0, angle_deg_list=(0, 120, 240))
    # North Outpost (3.08, 5.52, -0.18) — faces at 0°, 120°, 240°
    add_cluster("north_outpost", 3.08, 5.52, -0.18, 0.62, 1.15, lens_side=34.0, angle_deg_list=(0, 120, 240))
    # South Outpost (-3.08, -2.27, -0.18) — faces at 180°, 300°, 60°
    add_cluster("south_outpost", -3.08, -2.27, -0.18, 0.62, 1.15, lens_side=34.0, angle_deg_list=(180, 300, 60))

    # 16 arena-wide turret & overview perspectives
    wide = [
        ("east_base_mid", (7.0, 2.0, -1.12), (11.6, 1.62, -0.84), 32.0),
        ("west_base_mid", (-7.0, 2.0, -1.10), (-11.6, 1.62, -0.85), 32.0),
        ("north_outpost_mid", (5.6, 6.0, -0.86), (3.1, 5.49, -0.50), 27.0),
        ("south_outpost_mid", (-5.0, -2.6, -0.86), (-3.1, -2.24, -0.52), 26.0),
        ("rune_front", (4.0, -1.8, -0.92), (0.0, 1.62, 0.12), 24.0),
        ("rune_back", (-4.0, 5.0, -0.92), (0.0, 1.62, 0.12), 24.0),
        ("rune_close", (1.6, -0.6, -0.70), (0.0, 1.62, 0.30), 26.0),
        ("corner_se", (7.0, -3.0, -0.93), (12.7, -4.9, -0.54), 31.0),
        ("corner_nw", (-7.0, 6.2, -0.93), (-12.7, 8.2, -0.54), 31.0),
        ("corner_ne", (7.5, 6.8, -0.95), (12.5, 8.0, -0.60), 28.0),
        ("corner_sw", (-7.5, -3.2, -0.95), (-12.5, -4.8, -0.60), 28.0),
        ("ramp_north", (-4.0, 6.6, -0.90), (1.0, 8.2, -1.15), 26.0),
        ("lane_east", (8.0, 3.7, -1.15), (3.0, 3.1, -1.21), 24.0),
        ("lane_west", (-8.0, 0.0, -1.07), (-13.0, -1.0, -1.10), 24.0),
        ("center_diag", (-6.0, -1.5, -0.80), (6.0, 4.5, -0.90), 22.0),
        ("overhead_hall", (0.0, 1.62, 5.95), (0.0, 1.62, -1.50), 19.0),
    ]
    for name, loc, tgt, lens in wide:
        views.append((name, Vector(loc), Vector(tgt), lens, "arena_wide"))
    return views


def main():
    t0 = time.perf_counter()
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--samples", type=int, default=20)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir).resolve()
    rdir = out_dir / "renders"
    rdir.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    setup_gpu(scene, args.width, args.height, args.samples)
    set_mode_b(True)

    # Sanity verify Mode B state
    raw = bpy.data.collections["Armor_Base_Outpost_Raw"]
    cov = bpy.data.collections["Armor_Slot_Covers"]
    assert raw.hide_render is True and cov.hide_render is False, "Mode B toggle failed!"

    handles = collect_mood_handles()
    cam = scene.camera
    if cam is None:
        cam = bpy.data.objects.new("ScanCam", bpy.data.cameras.new("ScanCam"))
        scene.collection.objects.link(cam)
        scene.camera = cam

    mood_names = list(MOODS.keys())
    views = build_views()
    records = []
    for idx, (vname, loc, tgt, lens, group) in enumerate(views):
        mood = mood_names[idx % len(mood_names)]
        apply_mood_loaded(scene, mood, handles)
        set_camera_look_at(cam, loc, tgt, lens_mm=lens)
        fname = f"{idx:02d}_{vname}__{mood}.png"
        scene.render.filepath = str(rdir / fname)
        bpy.ops.render.render(write_still=True)
        records.append({
            "idx": idx,
            "view": vname,
            "group": group,
            "mood": mood,
            "filename": fname,
            "loc": [round(x, 3) for x in loc],
            "tgt": [round(x, 3) for x in tgt],
        })
        print(f"[scan] {idx+1}/{len(views)}: {fname}")

    (out_dir / "scan_manifest.json").write_text(json.dumps({
        "mode": "B",
        "armor_raw_hidden": True,
        "slot_covers_visible": True,
        "count": len(records),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "records": records,
    }, indent=2))
    print(f"[scan] DONE {len(records)} Mode B renders in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
