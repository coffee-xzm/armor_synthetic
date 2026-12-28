#!/usr/bin/env python3
"""Backfill Blender orthographic armor seeds into real XJTLU images via ArmorDatasetConverter
and measure DINOv3 Domain Gap (Pure Blender vs Backfilled vs Real XJTLU Control).

Usage:
  source ~/.zshrc
  python3 tools/run_backfill_and_gap.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "thirdparty" / "ArmorDatasetConverter"))
sys.path.insert(0, str(ROOT / "tools"))

from armor import PlateSynth  # noqa: E402
import measure_domain_gap as mdg  # noqa: E402
import recognize_all as ra  # noqa: E402


def make_blender_paste_fn(seeds_dir: Path, seed: int = 42):
    meta = json.loads((seeds_dir / "seeds_meta.json").read_text())
    by_color = {0: [], 1: []}  # 0=red, 1=blue (matches ArmorDatasetConverter)
    for s in meta["seeds"]:
        im = cv2.imread(str(seeds_dir / s["file"]))
        if im is None:
            raise FileNotFoundError(seeds_dir / s["file"])
        by_color[int(s["color_id"])].append((im, s))

    rng = random.Random(seed)
    width_m = float(meta["width_m"])
    height_m = float(meta["height_m"])
    kpts = [tuple(pt) for pt in meta["keypoints_norm"]]

    def paste_fn(armor_type: int, color: int):
        cid = 0 if int(color) == 0 else 1
        im, _ = rng.choice(by_color[cid])
        # Mild gain + camera PSF blur matching real XJTLU frames
        gain = rng.uniform(0.90, 1.35)
        blur_sigma = rng.uniform(0.45, 1.15)
        # obj_type encodes color_id (0=red_3, 1=blue_3)
        return (width_m, height_m, im, list(kpts), cid, gain, blur_sigma)

    return paste_fn


def parse_xjtlu_label(lbl_path: Path, classes: list[str]):
    objs = []
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 13:
            continue
        cid = int(parts[0])
        cname = classes[cid]
        cx, cy, bw, bh = map(float, parts[1:5])
        kpts = np.array([float(x) for x in parts[5:13]], dtype=np.float64).reshape(4, 2)
        objs.append({"class": cname, "bbox": [cx, cy, bw, bh], "kpts": kpts})
    return objs


def crop_from_norm_kpts(img: np.ndarray, kpts_norm: np.ndarray, expand: float = 1.6) -> np.ndarray:
    h, w = img.shape[:2]
    px = kpts_norm[:, 0] * w
    py = kpts_norm[:, 1] * h
    box = [float(px.min()), float(py.min()), float(px.max()), float(py.max())]
    return mdg.crop_armor(img, box, expand=expand)


def main():
    xjtlu_dir = ROOT / "data/xjtlu_2023/XJTLU_2023_Keypoints_ALL"
    seeds_dir = ROOT / "tmp/blender_seeds_3"
    out_dir = ROOT / "tmp/backfill_gap_check"
    (out_dir / "images").mkdir(parents=True, exist_ok=True)

    classes = (xjtlu_dir / "classes.txt").read_text().splitlines()
    rng = random.Random(42)

    # Separate real XJTLU images containing B3/R3 vs images with only other classes (for clean backfill)
    real_3_paths = []
    donor_paths = []
    for lbl_p in sorted((xjtlu_dir / "labels").glob("*.txt")):
        img_p = xjtlu_dir / "images" / f"{lbl_p.stem}.jpg"
        if not img_p.exists():
            continue
        objs = parse_xjtlu_label(lbl_p, classes)
        if not objs:
            continue
        cnames = {o["class"] for o in objs}
        if "B3" in cnames or "R3" in cnames:
            real_3_paths.append((img_p, lbl_p, objs))
        else:
            donor_paths.append((img_p, lbl_p, objs))

    rng.shuffle(real_3_paths)
    rng.shuffle(donor_paths)

    # 1. Backfill 60 donor XJTLU images with Blender Red-3 / Blue-3 via ArmorDatasetConverter PlateSynth
    paste_fn = make_blender_paste_fn(seeds_dir, seed=42)
    synth = PlateSynth(paste_fn, seed=42)

    backfill_full = []
    backfill_crops = []
    sanity_panels = []

    for img_p, _, _ in donor_paths:
        if len(backfill_full) >= 60:
            break
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        res, objs = synth.process(im)
        if not objs:
            continue
        out_img = out_dir / "images" / f"bf_{img_p.stem}.jpg"
        cv2.imwrite(str(out_img), res)
        backfill_full.append(res)
        kpts_arr = np.array(objs[0]["keypoints"], dtype=np.float64)
        backfill_crops.append(crop_from_norm_kpts(res, kpts_arr, expand=1.6))

        if len(sanity_panels) < 6:
            h, w = res.shape[:2]
            vis = res.copy()
            for o in objs:
                pts = (np.array(o["keypoints"]) * np.array([w, h])).astype(int)
                cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
                for pt in pts:
                    cv2.circle(vis, tuple(pt), 3, (0, 255, 0), -1)
            # Crop around first pasted armor for clear inspection
            crop_b = crop_from_norm_kpts(im, kpts_arr, expand=2.2)
            crop_a = crop_from_norm_kpts(vis, kpts_arr, expand=2.2)
            pair = np.hstack([cv2.resize(crop_b, (280, 280)), cv2.resize(crop_a, (280, 280))])
            cv2.putText(pair, "Original -> Blender Backfill + GT", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            sanity_panels.append(pair)

    if len(sanity_panels) == 6:
        grid = np.vstack([
            np.hstack(sanity_panels[0:2]),
            np.hstack(sanity_panels[2:4]),
            np.hstack(sanity_panels[4:6]),
        ])
        cv2.imwrite(str(out_dir / "backfill_sanity_grid.jpg"), grid)

    # 2. Sample 60 real XJTLU B3/R3 images (split into Real-A 30 + Real-B 30 for control)
    real_full = []
    real_crops = []
    for img_p, _, objs in real_3_paths[:60]:
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        o3 = [o for o in objs if o["class"] in ("B3", "R3")][0]
        real_full.append(im)
        real_crops.append(crop_from_norm_kpts(im, o3["kpts"], expand=1.6))

    # 3. Also load Pure Blender (tmp/sim_batch_3, 36 images) for apples-to-apples comparison
    pure_dir = ROOT / "tmp/sim_batch_3"
    pure_meta = json.loads((pure_dir / "meta.json").read_text())
    pure_full = [cv2.imread(str(pure_dir / s["file"])) for s in pure_meta["samples"]]
    v8_spec = [m for m in ra.MODELS if m.key == "nn-v8n-armor"][0]
    det_v8 = ra.Runner(v8_spec, conf=0.25)
    pure_crops = []
    for im in pure_full:
        dets, _ = det_v8.infer(im)
        top = max(dets, key=lambda d: d["score"])
        pure_crops.append(mdg.crop_armor(im, top["box"], expand=1.6))

    # 4. Run 8-model Reverse Probe on the 60 Backfilled images (quick check on armor-ulm-640 + nn-v8n-armor)
    ulm_spec = [m for m in ra.MODELS if m.key == "armor-ulm-640"][0]
    det_ulm = ra.Runner(ulm_spec, conf=0.25)
    probe_det, probe_cls3, probe_confs = 0, 0, []
    for im in backfill_full:
        dets, _ = det_ulm.infer(im)
        if dets:
            top = max(dets, key=lambda d: d["score"])
            probe_det += 1
            probe_confs.append(top["score"])
            if top["class_name"] == "no3":
                probe_cls3 += 1
    print(f"\n[Reverse Probe armor-ulm-640 on {len(backfill_full)} Backfilled XJTLU images]")
    print(f"  DetRate={probe_det}/{len(backfill_full)} ({probe_det/len(backfill_full)*100:.1f}%), "
          f"Cls3Acc={probe_cls3/max(probe_det,1)*100:.1f}%, MeanConf={np.mean(probe_confs):.3f}")

    # 5. Extract DINOv3 features & compute Domain Gap
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "facebook/dinov3-vits16-pretrain-lvd1689m"
    print(f"\n[DINOv3 Domain Gap] Loading {model_id} on {device}...")
    proc = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()

    f_real_full = mdg.extract_features(real_full, proc, model, device)
    f_pure_full = mdg.extract_features(pure_full, proc, model, device)
    f_bf_full = mdg.extract_features(backfill_full, proc, model, device)

    f_real_crop = mdg.extract_features(real_crops, proc, model, device)
    f_pure_crop = mdg.extract_features(pure_crops, proc, model, device)
    f_bf_crop = mdg.extract_features(backfill_crops, proc, model, device)

    mid = len(f_real_full) // 2
    print(f"\n=== DINOv3 DOMAIN GAP vs REAL XJTLU (B3/R3) ===")
    print(f"{'Comparison':36s} | {'FDD':>11s} | {'PAD (Domain Cls)':>19s} | {'CosNN':>11s} | {'Dens':>9s} | {'Cov':>10s}")
    print("-" * 114)
    mdg.report_pair("Control: Real-A vs Real-B (Full)", f_real_full[:mid], f_real_full[mid:])
    mdg.report_pair("Pure Blender vs Real XJTLU (Full)", f_pure_full, f_real_full)
    mdg.report_pair("Blender+Backfill vs Real (Full)", f_bf_full, f_real_full)
    print("-" * 114)
    mdg.report_pair("Control: Real-A vs Real-B (Crop)", f_real_crop[:mid], f_real_crop[mid:])
    mdg.report_pair("Pure Blender vs Real XJTLU (Crop)", f_pure_crop, f_real_crop)
    mdg.report_pair("Blender+Backfill vs Real (Crop)", f_bf_crop, f_real_crop)
    print(f"\nSaved sanity grid: {out_dir / 'backfill_sanity_grid.jpg'}")


if __name__ == "__main__":
    main()
