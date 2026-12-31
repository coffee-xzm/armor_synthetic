#!/usr/bin/env python3
"""Convert RoboMaster-GKD-Datasets (2022) to DualPose format and build a disjoint SimRealMix dataset.

Strict hygiene rules:
  1. Keep only clean lit Red/Blue 7-class armor plates (drop c=5 B5, c=14 R5, c>=17 dirty/purple).
     Verified visually on tmp/gkd_class_audit.jpg and via HSV light-bar saturation check.
  2. Drop annotations with out-of-bounds keypoints (min < -0.005 or max > 1.005).
  3. Never filter big plates by W/H <= 3.0 (balanced-infantry R4 ar=3.5..4.5 are preserved).
  4. Exclude any GKD image with dHash Hamming distance <= --dhash-thr against the union of
     frozen val sets (val_763, val_full, pure_synth_1000) and real eval videos (raw1, raw2, szu_blue).
  5. Convert 9-token GKD quad (cls x0 y0 x1 y1 x2 y2 x3 y3, verified [LT, LB, RB, RT] CCW)
     to 18-token DualPose label (color_id cls_id cx cy w h x0 y0 2 x1 y1 2 x2 y2 2 x3 y3 2).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path

import cv2
import numpy as np
import yaml

# GKD class_id -> (dualpose_color_id, dualpose_vehicle_id)
# color: 0=red, 1=blue, 2=gray_off
# vehicle: 0=sentry, 1=no1, 2=no2, 3=no3, 4=no4, 5=outpost, 6=base
# Note: c=5 (blue_5), c=14 (red_5), and c>=17 (dirty/purple/README-excluded) are dropped.
GKD_CLEAN_MAP: dict[int, tuple[int, int]] = {
    0: (1, 0),   # B_sentry
    1: (1, 1),   # B_1
    2: (1, 2),   # B_2
    3: (1, 3),   # B_3
    4: (1, 4),   # B_4
    6: (1, 5),   # B_outpost
    8: (1, 6),   # B_base
    9: (0, 0),   # R_sentry
    10: (0, 1),  # R_1
    11: (0, 2),  # R_2
    12: (0, 3),  # R_3
    13: (0, 4),  # R_4
    15: (0, 5),  # R_outpost
}

COL_NAME = {0: "R", 1: "B", 2: "G"}
VEH_NAME = {0: "S", 1: "1", 2: "2", 3: "3", 4: "4", 5: "O", 6: "Bs"}


def dhash(im: np.ndarray) -> np.ndarray:
    g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (9, 8))
    return (g[:, 1:] > g[:, :-1]).flatten().astype(np.uint8)


def load_ref_hashes(val_dirs: list[Path], videos: list[Path], vid_step: int = 10, vid_max: int = 2500) -> tuple[np.ndarray, dict[str, int]]:
    hs: list[np.ndarray] = []
    counts: dict[str, int] = {}
    for vd in val_dirs:
        if not vd.exists():
            raise FileNotFoundError(f"Reference val dir missing: {vd}")
        ps = sorted(vd.glob("*.jpg")) + sorted(vd.glob("*.png"))
        n = 0
        for p in ps:
            im = cv2.imread(str(p))
            if im is not None:
                hs.append(dhash(im))
                n += 1
        counts[str(vd)] = n
    for vp in videos:
        if not vp.exists():
            raise FileNotFoundError(f"Reference eval video missing: {vp}")
        cap = cv2.VideoCapture(str(vp))
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        n = 0
        for fi in range(0, min(n_total, vid_max), vid_step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if ok:
                hs.append(dhash(frame))
                n += 1
        cap.release()
        counts[str(vp)] = n
    return np.stack(hs, axis=0), counts


def convert_line(tokens: list[str], oob_tol: float = 0.005) -> tuple[str, int, int, np.ndarray] | None:
    if len(tokens) != 9:
        return None
    cid = int(tokens[0])
    if cid not in GKD_CLEAN_MAP:
        return None
    pts = np.array([float(x) for x in tokens[1:]], dtype=np.float64).reshape(4, 2)
    if pts.min() < -oob_tol or pts.max() > 1.0 + oob_tol:
        return None
    pts = np.clip(pts, 0.0, 1.0)
    # Verify CCW winding in image coords (LT->LB->RB->RT => signed area < 0)
    area2 = sum(pts[i, 0] * pts[(i + 1) % 4, 1] - pts[(i + 1) % 4, 0] * pts[i, 1] for i in range(4))
    if area2 >= 0.0:
        return None
    x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
    bw, bh = x2 - x1, y2 - y1
    if bw <= 1e-4 or bh <= 1e-4:
        return None
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    col, veh = GKD_CLEAN_MAP[cid]
    kpt_str = " ".join(f"{pts[k, 0]:.6f} {pts[k, 1]:.6f} 2" for k in range(4))
    line = f"{col} {veh} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kpt_str}"
    return line, col, veh, pts


def symlink_or_copy(src: Path, dst: Path, copy: bool = False) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        import shutil
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gkd-root", type=Path, default=Path("/home/coffee/下载/已标注数据集/已标注数据集"))
    ap.add_argument("--base-ds", type=Path, default=Path("tmp/zs_3d_eval_plan_a3f_8000/ds_plan_a3f_8000"))
    ap.add_argument("--out-ds", type=Path, default=Path("tmp/zs_3d_eval_simreal_gkd_mix/ds_simreal_gkd_mix"))
    ap.add_argument("--dhash-thr", type=int, default=10, help="Drop GKD images with min dHash Hamming dist <= thr")
    ap.add_argument("--copy", action="store_true", help="Copy files instead of symlinking")
    ap.add_argument("--overlay", type=Path, default=Path("tmp/gkd_clean_overlay.jpg"))
    ap.add_argument("--stats-json", type=Path, default=Path("tmp/zs_3d_eval_simreal_gkd_mix/prepare_summary.json"))
    args = ap.parse_args()

    val_dirs = [
        Path("tmp/zs_3d_eval/ds_clean_val_763/images/val"),
        Path("tmp/zs_3d_eval/ds_clean_val_full/images/val"),
        Path("tmp/zs_3d_eval/ds_pure_synth_1000/images/val"),
    ]
    eval_videos = [
        Path("deploy/outputs/hikrobot_raw1.mp4"),
        Path("deploy/outputs/hikrobot_raw2.mp4"),
        Path("thirdparty/26_NNDeployment_Lib_and_Detection_Models/测试视频/装甲板.mp4"),
    ]
    print(f"Loading reference dHashes (thr={args.dhash_thr})...", flush=True)
    ref_h, ref_counts = load_ref_hashes(val_dirs, eval_videos)
    print(f"Loaded {len(ref_h)} reference hashes: {ref_counts}", flush=True)

    tr_img = args.out_ds / "images/train"
    tr_lbl = args.out_ds / "labels/train"
    va_img = args.out_ds / "images/val"
    va_lbl = args.out_ds / "labels/val"
    for d in (tr_img, tr_lbl, va_img, va_lbl):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Link/copy base synthetic + negative train set & frozen val_763
    base_col = collections.Counter()
    base_veh = collections.Counter()
    base_pos = 0
    base_neg = 0
    for lp in sorted((args.base_ds / "labels/train").glob("*.txt")):
        stem = lp.stem
        src_img = None
        for ext in (".jpg", ".png", ".jpeg"):
            cand = args.base_ds / "images/train" / f"{stem}{ext}"
            if cand.exists():
                src_img = cand
                break
        if src_img is None:
            continue
        symlink_or_copy(src_img, tr_img / src_img.name, copy=args.copy)
        symlink_or_copy(lp, tr_lbl / lp.name, copy=args.copy)
        txt = lp.read_text().strip()
        if not txt:
            base_neg += 1
        else:
            base_pos += 1
            for ln in txt.splitlines():
                ps = ln.split()
                base_col[int(ps[0])] += 1
                base_veh[int(ps[1])] += 1

    val_n = 0
    for lp in sorted((args.base_ds / "labels/val").glob("*.txt")):
        stem = lp.stem
        src_img = None
        for ext in (".jpg", ".png", ".jpeg"):
            cand = args.base_ds / "images/val" / f"{stem}{ext}"
            if cand.exists():
                src_img = cand
                break
        if src_img is None:
            continue
        symlink_or_copy(src_img, va_img / src_img.name, copy=args.copy)
        symlink_or_copy(lp, va_lbl / lp.name, copy=args.copy)
        val_n += 1

    # 2. Convert and filter GKD real images
    gkd_kept = 0
    gkd_inst = 0
    gkd_col = collections.Counter()
    gkd_veh = collections.Counter()
    gkd_split = collections.Counter()
    dropped = collections.Counter()
    overlay_samples: list[tuple[Path, list[tuple[int, int, np.ndarray]]]] = []
    min_dist_kept = 999

    for split in ("train", "test"):
        idir = args.gkd_root / split / "image"
        ldir = args.gkd_root / split / "label"
        for lp in sorted(ldir.glob("*.txt")):
            ip = idir / f"{lp.stem}.jpg"
            if not ip.exists():
                dropped["missing_img"] += 1
                continue
            lines = [ln.strip().split() for ln in lp.read_text().splitlines() if ln.strip()]
            if not lines:
                dropped["empty_lbl"] += 1
                continue
            out_lines: list[str] = []
            objs: list[tuple[int, int, np.ndarray]] = []
            ok = True
            for ps in lines:
                res = convert_line(ps)
                if res is None:
                    c_raw = int(ps[0]) if ps and ps[0].isdigit() else -1
                    if c_raw not in GKD_CLEAN_MAP:
                        dropped["class_excluded"] += 1
                    else:
                        dropped["oob_or_winding"] += 1
                    ok = False
                    break
                ln, col, veh, pts = res
                out_lines.append(ln)
                objs.append((col, veh, pts))
            if not ok:
                continue
            im = cv2.imread(str(ip))
            if im is None:
                dropped["unreadable_img"] += 1
                continue
            md = int(np.min(np.sum(ref_h != dhash(im), axis=1)))
            if md <= args.dhash_thr:
                dropped["ref_overlap"] += 1
                continue
            min_dist_kept = min(min_dist_kept, md)
            out_stem = f"gkd_{split}_{lp.stem}"
            symlink_or_copy(ip, tr_img / f"{out_stem}.jpg", copy=args.copy)
            (tr_lbl / f"{out_stem}.txt").write_text("\n".join(out_lines) + "\n")
            gkd_kept += 1
            gkd_split[split] += 1
            gkd_inst += len(objs)
            for col, veh, _ in objs:
                gkd_col[col] += 1
                gkd_veh[veh] += 1
            if len(overlay_samples) < 16 and gkd_kept % 190 == 1:
                overlay_samples.append((ip, objs))

    # 3. Write data.yaml matching PlanA3f_8000 schema (and flip_idx=[3,2,1,0])
    base_yaml = yaml.safe_load((args.base_ds / "data.yaml").read_text())
    base_yaml["path"] = str(args.out_ds.resolve())
    base_yaml["train"] = "images/train"
    base_yaml["val"] = "images/val"
    (args.out_ds / "data.yaml").write_text(yaml.safe_dump(base_yaml, sort_keys=False))

    # 4. Build visual verification overlay (16 converted samples)
    if overlay_samples:
        tiles = []
        dot_cols = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
        for ip, objs in overlay_samples[:16]:
            im = cv2.imread(str(ip))
            h, w = im.shape[:2]
            for col, veh, pts in objs:
                px = (pts * np.array([w, h])).astype(np.int32)
                cv2.polylines(im, [px], True, (0, 255, 255), 2)
                for k in range(4):
                    cv2.circle(im, (int(px[k, 0]), int(px[k, 1])), 4, dot_cols[k], -1)
                x1, y1 = int(px[:, 0].min()), int(px[:, 1].min())
                cv2.putText(im, f"{COL_NAME[col]}{VEH_NAME[veh]}", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            tiles.append(cv2.resize(im, (360, 225)))
        while len(tiles) < 16:
            tiles.append(np.zeros((225, 360, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(tiles[i * 4 : (i + 1) * 4]) for i in range(4)])
        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.overlay), grid)

    total_col = {k: base_col[k] + gkd_col[k] for k in (0, 1, 2)}
    total_veh = {k: base_veh[k] + gkd_veh[k] for k in range(7)}
    summary = {
        "out_ds": str(args.out_ds),
        "dhash_thr": args.dhash_thr,
        "min_dhash_kept": min_dist_kept,
        "ref_counts": ref_counts,
        "base_synth_pos": base_pos,
        "base_neg": base_neg,
        "base_col": dict(sorted(base_col.items())),
        "base_veh": dict(sorted(base_veh.items())),
        "gkd_kept": gkd_kept,
        "gkd_split": dict(gkd_split),
        "gkd_inst": gkd_inst,
        "gkd_col": dict(sorted(gkd_col.items())),
        "gkd_veh": dict(sorted(gkd_veh.items())),
        "gkd_dropped": dict(dropped),
        "total_train_imgs": base_pos + base_neg + gkd_kept,
        "total_pos_imgs": base_pos + gkd_kept,
        "real_pos_share_pct": round(100.0 * gkd_kept / max(1, base_pos + gkd_kept), 2),
        "total_inst": sum(total_col.values()),
        "total_col": total_col,
        "total_veh": total_veh,
        "val_imgs": val_n,
        "overlay": str(args.overlay),
    }
    args.stats_json.parent.mkdir(parents=True, exist_ok=True)
    args.stats_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
