#!/usr/bin/env python3
"""Quantitative Sim2Real Reverse Probe (Real-trained ONNX models on Blender Synthetic Batch).

Measures:
  - Per-model and per-slice (near/mid/far, red/blue, |yaw|<=25 vs >25) detection rate
  - Color accuracy & class-3 accuracy
  - Exact 4-keypoint pixel error (Mean px, NME% of diagonal, PCK@2px, PCK@5px) vs Blender 3D->2D GT
  - Visual sanity-check grid overlaying GT (green) vs predictions (yellow/cyan)

Usage:
  python3 tools/probe_sim2real.py --dir tmp/sim_batch_3
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import recognize_all as ra  # noqa: E402


CLASS3_NAMES = {"no3", "s0_o3", "s1_o3", "infantry3"}


def match_keypoint_error(pred_kpts: np.ndarray, gt_kpts: np.ndarray) -> tuple[float, float]:
    """Return (ordered_mean_err_px, best_perm_mean_err_px) between 4 predicted and 4 GT keypoints."""
    ordered = float(np.linalg.norm(pred_kpts - gt_kpts, axis=1).mean())
    # Also compute nearest-point matching error in case a model uses a different corner order
    used = set()
    errs = []
    for p in pred_kpts:
        dists = [float(np.linalg.norm(p - gt_kpts[j])) if j not in used else 1e9 for j in range(4)]
        best_j = int(np.argmin(dists))
        used.add(best_j)
        errs.append(dists[best_j])
    return ordered, float(np.mean(errs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=str, default="tmp/sim_batch_3")
    p.add_argument("--conf", type=float, default=0.25)
    args = p.parse_args()

    batch_dir = Path(args.dir).resolve()
    meta = json.loads((batch_dir / "meta.json").read_text())
    samples = meta["samples"]

    armor_models = [m for m in ra.MODELS if m.kind != "rune"]
    runners = {m.key: ra.Runner(m, conf=args.conf) for m in armor_models}

    # Accumulators
    per_model = defaultdict(lambda: {
        "n": 0, "det": 0, "color_ok": 0, "cls_ok": 0,
        "confs": [], "ord_errs": [], "min_errs": [], "nmes": [],
        "pck2": 0, "pck5": 0,
    })
    per_slice = defaultdict(lambda: {
        "n": 0, "det": 0, "color_ok": 0, "cls_ok": 0,
        "confs": [], "min_errs": [], "nmes": [], "pck2": 0, "pck5": 0,
    })

    crop_panels = []
    img_stats = {"mean_l": [], "p99": [], "sat_pct": [], "lap_var": []}
    bad_cases = []

    for idx, s in enumerate(samples):
        img_path = batch_dir / s["file"]
        img = cv2.imread(str(img_path))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_stats["mean_l"].append(float(gray.mean()))
        img_stats["p99"].append(float(np.percentile(gray, 99)))
        img_stats["sat_pct"].append(float((img.max(axis=2) >= 250).mean()) * 100.0)
        img_stats["lap_var"].append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

        gt = np.array(s["gt_keypoints"], dtype=np.float64)  # (4, 2) lt, lb, rb, rt
        diag = float(np.linalg.norm(gt[2] - gt[0]) + np.linalg.norm(gt[3] - gt[1])) * 0.5
        yaw_slice = "yaw_small(<=25)" if abs(s["yaw_deg"]) <= 25.0 else "yaw_large(>25)"
        slices = [
            f"dist:{s['bucket']}",
            f"color:{s['color']}",
            yaw_slice,
        ]

        det_count_this_img = 0
        vis_preds = {}

        for mkey, runner in runners.items():
            dets, _ = runner.infer(img)
            st = per_model[mkey]
            st["n"] += 1
            for sl in slices:
                per_slice[sl]["n"] += 1

            if dets:
                top = max(dets, key=lambda d: d["score"])
                det_count_this_img += 1
                st["det"] += 1
                st["confs"].append(top["score"])
                c_ok = (top["color_name"] == s["color"])
                k_ok = (top["class_name"] in CLASS3_NAMES)
                if c_ok:
                    st["color_ok"] += 1
                if k_ok:
                    st["cls_ok"] += 1

                pred_kp = np.array(top["keypoints"], dtype=np.float64)
                ord_err, min_err = match_keypoint_error(pred_kp, gt)
                nme = (min_err / max(diag, 1e-6)) * 100.0
                st["ord_errs"].append(ord_err)
                st["min_errs"].append(min_err)
                st["nmes"].append(nme)
                if min_err <= 2.0:
                    st["pck2"] += 1
                if min_err <= 5.0:
                    st["pck5"] += 1

                for sl in slices:
                    sl_st = per_slice[sl]
                    sl_st["det"] += 1
                    sl_st["confs"].append(top["score"])
                    if c_ok:
                        sl_st["color_ok"] += 1
                    if k_ok:
                        sl_st["cls_ok"] += 1
                    sl_st["min_errs"].append(min_err)
                    sl_st["nmes"].append(nme)
                    if min_err <= 2.0:
                        sl_st["pck2"] += 1
                    if min_err <= 5.0:
                        sl_st["pck5"] += 1

                if mkey in ("armor-ulm-640", "nn-v8n-armor", "at-c2psa-e2e-576x768"):
                    vis_preds[mkey] = pred_kp

        if det_count_this_img < len(runners):
            bad_cases.append((s["file"], det_count_this_img, len(runners), s["distance_m"], s["yaw_deg"], s["color"], s["exposure"], s["emission"]))

        # Save 6 representative crops for visual sanity check (2 near, 2 mid, 2 far)
        if idx in (0, 1, 2, 3, 4, 5):
            vis = img.copy()
            # Draw GT in green
            pts_gt = gt.astype(int)
            cv2.polylines(vis, [pts_gt], True, (0, 255, 0), 2)
            for pi, pt in enumerate(pts_gt):
                cv2.circle(vis, tuple(pt), 4, (0, 255, 0), -1)
                cv2.putText(vis, str(pi), (pt[0] + 4, pt[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            # Draw armor-ulm-640 in cyan, nn-v8n-armor in yellow
            colors_vis = {"armor-ulm-640": (255, 255, 0), "nn-v8n-armor": (0, 255, 255), "at-c2psa-e2e-576x768": (255, 0, 255)}
            for mk, pkp in vis_preds.items():
                cv2.polylines(vis, [pkp.astype(int)], True, colors_vis[mk], 1)
                for pt in pkp.astype(int):
                    cv2.circle(vis, tuple(pt), 2, colors_vis[mk], -1)

            cx, cy = int(gt[:, 0].mean()), int(gt[:, 1].mean())
            half = max(120, int(diag * 1.1))
            x1, y1 = max(0, cx - half), max(0, cy - half)
            x2, y2 = min(img.shape[1], cx + half), min(img.shape[0], cy + half)
            crop = cv2.resize(vis[y1:y2, x1:x2], (360, 360))
            label = f"{s['bucket']} {s['color']} d={s['distance_m']}m yaw={s['yaw_deg']} det={det_count_this_img}/8"
            cv2.putText(crop, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            crop_panels.append(crop)

    if len(crop_panels) == 6:
        row1 = np.hstack(crop_panels[:3])
        row2 = np.hstack(crop_panels[3:6])
        grid = np.vstack([row1, row2])
        cv2.imwrite(str(batch_dir / "probe_sanity_grid.jpg"), grid)

    print(f"\n=== SIM BATCH SUMMARY ({len(samples)} images, {len(runners)} real models) ===")
    print(f"Low-level stats: MeanL={np.mean(img_stats['mean_l']):.1f}, P99={np.mean(img_stats['p99']):.1f}, "
          f"Sat>=250={np.mean(img_stats['sat_pct']):.2f}%, LapVar={np.mean(img_stats['lap_var']):.1f}")

    print("\n--- Per-Model Results (vs Exact Blender 3D->2D GT) ---")
    print(f"{'Model':22s} | {'DetRate':>7s} | {'Conf':>5s} | {'ColorAcc':>8s} | {'Cls3Acc':>7s} | {'OrdErr':>7s} | {'KptErr':>7s} | {'NME%':>6s} | {'PCK@2':>6s} | {'PCK@5':>6s}")
    print("-" * 108)
    for mkey, st in per_model.items():
        d = max(st["det"], 1)
        print(f"{mkey:22s} | {st['det']:2d}/{st['n']:2d}   | {np.mean(st['confs']) if st['confs'] else 0:5.3f} | "
              f"{st['color_ok']/d*100:7.1f}% | {st['cls_ok']/d*100:6.1f}% | "
              f"{np.mean(st['ord_errs']) if st['ord_errs'] else 0:5.2f}px | "
              f"{np.mean(st['min_errs']) if st['min_errs'] else 0:5.2f}px | "
              f"{np.mean(st['nmes']) if st['nmes'] else 0:5.2f}% | "
              f"{st['pck2']/d*100:5.1f}% | {st['pck5']/d*100:5.1f}%")

    print("\n--- Per-Slice Results (Aggregated across all 8 models) ---")
    print(f"{'Slice':18s} | {'DetRate':>9s} | {'Conf':>5s} | {'ColorAcc':>8s} | {'Cls3Acc':>7s} | {'KptErr':>7s} | {'NME%':>6s} | {'PCK@2':>6s} | {'PCK@5':>6s}")
    print("-" * 98)
    for sl in ["dist:near", "dist:mid", "dist:far", "color:red", "color:blue", "yaw_small(<=25)", "yaw_large(>25)"]:
        st = per_slice[sl]
        d = max(st["det"], 1)
        print(f"{sl:18s} | {st['det']:3d}/{st['n']:3d}   | {np.mean(st['confs']) if st['confs'] else 0:5.3f} | "
              f"{st['color_ok']/d*100:7.1f}% | {st['cls_ok']/d*100:6.1f}% | "
              f"{np.mean(st['min_errs']) if st['min_errs'] else 0:5.2f}px | "
              f"{np.mean(st['nmes']) if st['nmes'] else 0:5.2f}% | "
              f"{st['pck2']/d*100:5.1f}% | {st['pck5']/d*100:5.1f}%")

    print(f"\n--- Partial/Miss Bad Cases ({len(bad_cases)}/{len(samples)} images had <8/8 detections) ---")
    for bc in bad_cases[:15]:
        print(f"  {bc[0]:30s} det={bc[1]}/{bc[2]} dist={bc[3]}m yaw={bc[4]}deg color={bc[5]} exp={bc[6]} em={bc[7]}")


if __name__ == "__main__":
    main()
