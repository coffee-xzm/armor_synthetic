#!/usr/bin/env python3
"""定量对比 3D 物理渲染回填 vs 2D 正交贴图回填 vs Pure Blender vs Real XJTLU (DINOv3 Domain Gap + 反向探针)。"""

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
sys.path.insert(0, str(ROOT / "tools"))

import measure_domain_gap as mdg  # noqa: E402
import recognize_all as ra  # noqa: E402


def parse_xjtlu_label(lbl_path: Path, classes: list[str]):
    objs = []
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 13:
            continue
        cname = classes[int(parts[0])]
        kpts = np.array([float(x) for x in parts[5:13]], dtype=np.float64).reshape(4, 2)
        objs.append({"class": cname, "kpts": kpts})
    return objs


def crop_from_norm_kpts(img: np.ndarray, kpts_norm: np.ndarray, expand: float = 1.6) -> np.ndarray:
    h, w = img.shape[:2]
    px = kpts_norm[:, 0] * w
    py = kpts_norm[:, 1] * h
    box = [float(px.min()), float(py.min()), float(px.max()), float(py.max())]
    return mdg.crop_armor(img, box, expand=expand)


def main():
    xjtlu_dir = ROOT / "data/xjtlu_2023/XJTLU_2023_Keypoints_ALL"
    classes = (xjtlu_dir / "classes.txt").read_text().splitlines()

    # 1. 加载 60 张真实 XJTLU B3/R3
    real_3_paths = []
    for lbl_p in sorted((xjtlu_dir / "labels").glob("*.txt")):
        img_p = xjtlu_dir / "images" / f"{lbl_p.stem}.jpg"
        if not img_p.exists():
            continue
        objs = parse_xjtlu_label(lbl_p, classes)
        o3 = [o for o in objs if o["class"] in ("B3", "R3")]
        if o3:
            real_3_paths.append((img_p, o3[0]["kpts"]))
    rng = random.Random(42)
    rng.shuffle(real_3_paths)
    real_full, real_crops = [], []
    for img_p, kpts in real_3_paths[:60]:
        im = cv2.imread(str(img_p))
        real_full.append(im)
        real_crops.append(crop_from_norm_kpts(im, kpts, expand=1.6))

    # 2. 加载 3D 物理渲染回填 (60 张)
    meta_3d = json.loads((ROOT / "tmp/backfill_3d_check/final_meta.json").read_text())
    bf3d_full, bf3d_crops = [], []
    bf3d_gt_list = []
    for item in meta_3d["items"]:
        im = cv2.imread(item["comp_img"])
        bf3d_full.append(im)
        k0 = np.array(item["armors"][0]["gt_kpts_norm"], dtype=np.float64)
        bf3d_crops.append(crop_from_norm_kpts(im, k0, expand=1.6))
        bf3d_gt_list.append((im, item["armors"]))

    # 3. 反向探针 (armor-ulm-640 + nn-v8n-armor): 检出率、类别 3 准确率、4 角点像素误差
    for mkey in ("armor-ulm-640", "nn-v8n-armor"):
        spec = [m for m in ra.MODELS if m.key == mkey][0]
        runner = ra.Runner(spec, conf=0.25)
        det_ok, cls3_ok, col_ok, total_gt = 0, 0, 0, 0
        kpt_errs, confs = [], []
        for im, armors in bf3d_gt_list:
            h, w = im.shape[:2]
            dets, _ = runner.infer(im)
            for a in armors:
                total_gt += 1
                gk = np.array(a["gt_kpts_norm"], dtype=np.float64) * np.array([w, h])
                gc = gk.mean(axis=0)
                diag = float(np.linalg.norm(gk[2] - gk[0]))
                best_d, best_dist = None, 1e9
                for d in dets:
                    pts = d.get("points")
                    if pts is not None and len(pts) == 4:
                        pk = np.asarray(pts, dtype=np.float64)
                        pc = pk.mean(axis=0)
                    else:
                        x1, y1, x2, y2 = d["box"]
                        pc = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5])
                    dist = float(np.linalg.norm(pc - gc))
                    if dist < max(25.0, diag * 0.45) and dist < best_dist:
                        best_dist = dist
                        best_d = d
                if best_d is not None:
                    det_ok += 1
                    confs.append(best_d["score"])
                    cname = str(best_d.get("class_name", ""))
                    if "3" in cname:
                        cls3_ok += 1
                    exp_col = "red" if int(a["target_color"]) == 0 else "blue"
                    if str(best_d.get("color_name", "")).lower() == exp_col:
                        col_ok += 1
                    pts = best_d.get("points")
                    if pts is not None and len(pts) == 4:
                        pk = np.asarray(pts, dtype=np.float64)
                        err = float(np.mean([np.min(np.linalg.norm(pk - g, axis=1)) for g in gk]))
                        kpt_errs.append(err)
        mean_err = float(np.mean(kpt_errs)) if kpt_errs else -1.0
        print(
            f"[Reverse Probe {mkey:14s}] Det={det_ok}/{total_gt} ({det_ok/max(total_gt,1)*100:.1f}%), "
            f"ColAcc={col_ok/max(det_ok,1)*100:.1f}%, Cls3Acc={cls3_ok/max(det_ok,1)*100:.1f}%, "
            f"MeanConf={np.mean(confs):.3f}, KptErr={mean_err:.2f}px"
        )

    # 4. DINOv3 Domain Gap
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "facebook/dinov3-vits16-pretrain-lvd1689m"
    print(f"\n[DINOv3 Domain Gap] Loading {model_id} on {device}...")
    proc = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()

    f_real_full = mdg.extract_features(real_full, proc, model, device)
    f_bf3d_full = mdg.extract_features(bf3d_full, proc, model, device)
    f_real_crop = mdg.extract_features(real_crops, proc, model, device)
    f_bf3d_crop = mdg.extract_features(bf3d_crops, proc, model, device)

    mid = len(f_real_full) // 2
    print("\n=== DINOv3 DOMAIN GAP: 3D PHYSICAL BACKFILL vs REAL XJTLU (B3/R3) ===")
    print(f"{'Comparison':38s} | {'FDD':>11s} | {'PAD (Domain Cls)':>19s} | {'CosNN':>11s} | {'Dens':>9s} | {'Cov':>10s}")
    print("-" * 116)
    mdg.report_pair("Control: Real-A vs Real-B (Full)", f_real_full[:mid], f_real_full[mid:])
    mdg.report_pair("3D Physical Backfill vs Real (Full)", f_bf3d_full, f_real_full)
    print("-" * 116)
    mdg.report_pair("Control: Real-A vs Real-B (Crop)", f_real_crop[:mid], f_real_crop[mid:])
    mdg.report_pair("3D Physical Backfill vs Real (Crop)", f_bf3d_crop, f_real_crop)


if __name__ == "__main__":
    main()
