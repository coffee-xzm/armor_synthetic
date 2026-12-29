#!/usr/bin/env python3
"""定量拆解角点误差来源:
1) XJTLU 2023 全量标签按帧号区间的缠绕方向(CCW/CW)与起点错误分布
2) 近正对真实小装甲板的宽高比(w/h)分布，对比 Blender ARMOR_KP_W/ARMOR_KP_H
3) 用现成 armor-ulm-640.pt 在干净 763 张验证集上对比:
   - 原始 GT 顺序 vs 规范化 LT-LB-RB-RT 顺序 的 KptErr 与 PCK@2/@5/@10
   - 规范化后预测框相对 GT 的宽高比偏差(判断灯条长/宽定义差异)
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import synth_3d_backfill as s3d  # noqa: E402
import zero_shot_3d_eval as zse  # noqa: E402


def signed_area2(kpts: np.ndarray) -> float:
    return float(
        sum(
            kpts[i, 0] * kpts[(i + 1) % 4, 1] - kpts[(i + 1) % 4, 0] * kpts[i, 1]
            for i in range(4)
        )
    )


def canonicalize_lt_lb_rb_rt(kpts: np.ndarray) -> np.ndarray:
    """将任意顺序的 4 个角点规范化为 [lt, lb, rb, rt] (左2点按y排序, 右2点按y排序)。"""
    idx_x = np.argsort(kpts[:, 0])
    left = kpts[idx_x[:2]]
    right = kpts[idx_x[2:]]
    left = left[np.argsort(left[:, 1])]   # lt, lb
    right = right[np.argsort(right[:, 1])]  # rt, rb
    return np.array([left[0], left[1], right[1], right[0]], dtype=np.float64)


def frame_bucket(stem: str) -> str:
    if not stem.isdigit():
        return "other"
    fid = int(stem)
    if fid <= 2214:
        return "0001-2214_old"
    if fid <= 2314:
        return "2215-2314_RS"
    if fid <= 2508:
        return "2315-2508_BS"
    if fid <= 2596:
        return "2509-2596_R4"
    if fid <= 2948:
        return "2597-2948_R1B1"
    if fid <= 3180:
        return "2949-3180_B4"
    if fid <= 3599:
        return "3181-3599_B3R3_BIG"
    if fid <= 6796:
        return "5000-6796_manual"
    return "6797+_outpost"


def is_exact_order(kpts: np.ndarray) -> bool:
    """判断 kpts 是否严格满足 canonical [lt, lb, rb, rt] 顺序。"""
    canon = canonicalize_lt_lb_rb_rt(kpts)
    return float(np.linalg.norm(kpts - canon, axis=1).max()) < 1e-3


def audit_xjtlu_winding() -> None:
    lbl_dir = ROOT / "data/xjtlu_2023/XJTLU_2023_Keypoints_ALL/labels"
    classes = (lbl_dir.parent / "classes.txt").read_text().splitlines()
    by_bucket = defaultdict(lambda: Counter())
    front_ar = defaultdict(list)
    all_ar_small = []
    for lp in sorted(lbl_dir.glob("*.txt")):
        fb = frame_bucket(lp.stem)
        img_p = lbl_dir.parent / "images" / f"{lp.stem}.jpg"
        if not img_p.exists():
            continue
        # 仅按 1280x720 粗略估计宽高比，精确处读取尺寸
        im = None
        for line in lp.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 13:
                continue
            cname = classes[int(parts[0])]
            kpts_n = np.array([float(x) for x in parts[5:13]], dtype=np.float64).reshape(4, 2)
            a2 = signed_area2(kpts_n)
            by_bucket[fb]["CW" if a2 > 0 else "CCW"] += 1
            if not is_exact_order(kpts_n):
                by_bucket[fb]["BAD_ORDER"] += 1
            by_bucket[fb]["TOTAL"] += 1

            if cname in ("B3", "R3", "B4", "R4", "B5", "R5", "BS", "RS", "B2", "R2", "BO", "RO"):
                if fb in ("2597-2948_R1B1", "3181-3599_B3R3_BIG"):
                    continue
                if im is None:
                    im = cv2.imread(str(img_p))
                    if im is None:
                        continue
                h, w = im.shape[:2]
                c = canonicalize_lt_lb_rb_rt(kpts_n * np.array([w, h]))
                hl = float(np.linalg.norm(c[1] - c[0]))
                hr = float(np.linalg.norm(c[2] - c[3]))
                wt = float(np.linalg.norm(c[3] - c[0]))
                wb = float(np.linalg.norm(c[2] - c[1]))
                if min(hl, hr) < 15.0:
                    continue
                ar = ((wt + wb) * 0.5) / ((hl + hr) * 0.5)
                if ar <= 3.0:
                    all_ar_small.append(ar)
                    # 近正对: 左右灯条高度比 > 0.94 且上下边倾角接近水平
                    if min(hl, hr) / max(hl, hr) > 0.94 and abs(c[3, 1] - c[0, 1]) < 0.08 * wt and abs(c[2, 1] - c[1, 1]) < 0.08 * wb:
                        front_ar[fb].append(ar)

    print("=== XJTLU 2023 全量标签角点顺序统计 ===")
    for fb in sorted(by_bucket):
        d = by_bucket[fb]
        tot = d["TOTAL"]
        print(f"  {fb:20s}: n={tot:4d}  CW={d['CW']:4d} ({d['CW']/tot*100:4.1f}%)  BAD_ORDER={d['BAD_ORDER']:4d} ({d['BAD_ORDER']/tot*100:4.1f}%)")

    print("\n=== 近正对真实小装甲板宽高比 w/h (排除 1 号和大装甲区间) ===")
    print(f"  Blender ARMOR_KP_W / ARMOR_KP_H = {s3d.ARMOR_KP_W:.6f} / {s3d.ARMOR_KP_H:.6f} = {s3d.ARMOR_KP_W / s3d.ARMOR_KP_H:.4f}")
    all_front = []
    for fb in sorted(front_ar):
        vals = front_ar[fb]
        all_front.extend(vals)
        print(f"  {fb:20s}: n={len(vals):4d}  p10={np.percentile(vals,10):.3f}  med={np.median(vals):.3f}  p90={np.percentile(vals,90):.3f}")
    if all_front:
        print(f"  {'ALL_FRONT':20s}: n={len(all_front):4d}  p10={np.percentile(all_front,10):.3f}  med={np.median(all_front):.3f}  p90={np.percentile(all_front,90):.3f}")
    if all_ar_small:
        print(f"  {'ALL_SMALL(any_yaw)':20s}: n={len(all_ar_small):4d}  p50={np.percentile(all_ar_small,50):.3f}  p90={np.percentile(all_ar_small,90):.3f}  p95={np.percentile(all_ar_small,95):.3f}")


def eval_ulm_pretrained_on_clean_val() -> None:
    pt = ROOT / "thirdparty/armor-ulm/weights/armor-ulm-640.pt"
    if not pt.exists():
        print("Missing armor-ulm-640.pt")
        return
    YOLO, _, _ = zse.load_ultralytics_ulm()
    model = YOLO(str(pt))
    vi = ROOT / "tmp/zs_3d_eval/ds_pure_synth_1000/images/val"
    vl = ROOT / "tmp/zs_3d_eval/ds_pure_synth_1000/labels/val"

    def iou(b1, b2):
        x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
        a2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
        return inter / max(1e-6, a1 + a2 - inter)

    raw_errs, canon_errs = [], []
    raw_errs_ok_gt, raw_errs_bad_gt = [], []
    w_ratios, h_ratios = [], []
    norm_corner_dx = [[] for _ in range(4)]
    norm_corner_dy = [[] for _ in range(4)]
    diag_buckets = defaultdict(list)

    img_paths = [p for p in sorted(vi.glob("*.jpg")) if not s3d.is_skip_frame_id(p.stem)]
    for i in range(0, len(img_paths), 32):
        batch = img_paths[i : i + 32]
        results = model.predict([str(p) for p in batch], imgsz=640, conf=0.25, iou=0.5, verbose=False, device="cpu")
        for p, res in zip(batch, results):
            h, w = res.orig_shape
            lp = vl / f"{p.stem}.txt"
            if not lp.exists():
                continue
            gts = []
            for line in lp.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) < 18:
                    continue
                veh = int(parts[1])
                if veh == 1:
                    continue
                kpts = np.array(
                    [
                        [float(parts[6]) * w, float(parts[7]) * h],
                        [float(parts[9]) * w, float(parts[10]) * h],
                        [float(parts[12]) * w, float(parts[13]) * h],
                        [float(parts[15]) * w, float(parts[16]) * h],
                    ],
                    dtype=np.float64,
                )
                if s3d.armor_aspect_ratio(kpts) > 3.0:
                    continue
                cx, cy, bw, bh = [float(parts[k]) for k in (2, 3, 4, 5)]
                box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                gts.append((box, kpts))

            if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            pkps = res.keypoints.xy.cpu().numpy()
            order = np.argsort(-confs)
            used = set()
            for idx in order:
                best_j, best_iv = -1, 0.5
                for j, (gb, _) in enumerate(gts):
                    if j in used:
                        continue
                    iv = iou(xyxy[idx], gb)
                    if iv > best_iv:
                        best_iv, best_j = iv, j
                if best_j < 0:
                    continue
                used.add(best_j)
                gk = gts[best_j][1]
                pk = pkps[idx].astype(np.float64)
                e_raw = float(np.linalg.norm(pk - gk, axis=1).mean())
                gk_c = canonicalize_lt_lb_rb_rt(gk)
                pk_c = canonicalize_lt_lb_rb_rt(pk)
                e_canon = float(np.linalg.norm(pk_c - gk_c, axis=1).mean())
                raw_errs.append(e_raw)
                canon_errs.append(e_canon)
                if is_exact_order(gk):
                    raw_errs_ok_gt.append(e_raw)
                else:
                    raw_errs_bad_gt.append(e_raw)

                diag = float(np.linalg.norm(gk_c[2] - gk_c[0]))
                db = "<35" if diag < 35 else ("35-65" if diag < 65 else ("65-110" if diag < 110 else ">110"))
                diag_buckets[db].append(e_canon)

                # 预测框 vs GT 框的宽/高比
                gw = 0.5 * (np.linalg.norm(gk_c[3] - gk_c[0]) + np.linalg.norm(gk_c[2] - gk_c[1]))
                gh = 0.5 * (np.linalg.norm(gk_c[1] - gk_c[0]) + np.linalg.norm(gk_c[2] - gk_c[3]))
                pw = 0.5 * (np.linalg.norm(pk_c[3] - pk_c[0]) + np.linalg.norm(pk_c[2] - pk_c[1]))
                ph = 0.5 * (np.linalg.norm(pk_c[1] - pk_c[0]) + np.linalg.norm(pk_c[2] - pk_c[3]))
                if gw > 10 and gh > 6:
                    w_ratios.append(pw / gw)
                    h_ratios.append(ph / gh)
                    for ci in range(4):
                        norm_corner_dx[ci].append((pk_c[ci, 0] - gk_c[ci, 0]) / gw)
                        norm_corner_dy[ci].append((pk_c[ci, 1] - gk_c[ci, 1]) / gh)

    def fmt(arr):
        a = np.asarray(arr)
        return f"n={len(a):3d}  mean={a.mean():5.2f}px  med={np.median(a):4.2f}px  PCK@2={(a<=2).mean()*100:4.1f}%  PCK@5={(a<=5).mean()*100:4.1f}%  PCK@10={(a<=10).mean()*100:4.1f}%"

    print("\n=== armor-ulm-640.pt 在干净 763 张验证集上的角点误差拆解 ===")
    print(f"  RAW_GT_ORDER       : {fmt(raw_errs)}")
    print(f"  CANON_LT_LB_RB_RT  : {fmt(canon_errs)}")
    print(f"  (仅原顺序正确 GT)  : {fmt(raw_errs_ok_gt)}")
    print(f"  (仅原顺序错误 GT)  : {fmt(raw_errs_bad_gt)}")
    print("  按尺度 (规范化后):")
    for db in ("<35", "35-65", "65-110", ">110"):
        if diag_buckets[db]:
            print(f"    {db:8s}: {fmt(diag_buckets[db])}")
    print(f"  宽高比 Pred/GT: W_ratio={np.median(w_ratios):.3f} (IQR {np.percentile(w_ratios,25):.3f}-{np.percentile(w_ratios,75):.3f}), "
          f"H_ratio={np.median(h_ratios):.3f} (IQR {np.percentile(h_ratios,25):.3f}-{np.percentile(h_ratios,75):.3f})")
    print("  规范化角点相对系统偏移 (Pred - GT, 以 GT 宽高归一化):")
    for ci, nm in enumerate(("lt", "lb", "rb", "rt")):
        print(f"    {nm}: dx={np.median(norm_corner_dx[ci]):+.3f}  dy={np.median(norm_corner_dy[ci]):+.3f}")


def main() -> None:
    audit_xjtlu_winding()
    eval_ulm_pretrained_on_clean_val()


if __name__ == "__main__":
    main()
