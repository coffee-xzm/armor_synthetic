#!/usr/bin/env python3
"""Evaluate false-positive rate (FP / 100 empty images) for DualPose checkpoints
on held-out zero-armor negative sets (e.g. rmuc_neg_pool/images_val, neg_ext_val).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import zero_shot_3d_eval as zse  # noqa: E402


def eval_dir(model, img_dir: Path, imgsz: int = 640, iou: float = 0.5, confs=(0.10, 0.25, 0.35, 0.50)) -> dict:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in exts])
    if not imgs:
        return {"dir": str(img_dir), "n_imgs": 0}

    min_conf = min(confs)
    per_img_confs = []
    for p in imgs:
        res = model.predict(source=str(p), imgsz=imgsz, conf=min_conf, iou=iou, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            per_img_confs.append([float(c) for c in res.boxes.conf.cpu().numpy()])
        else:
            per_img_confs.append([])

    n = len(imgs)
    stats = {"dir": str(img_dir), "n_imgs": n, "imgsz": imgsz, "iou": iou, "by_conf": {}}
    for thr in confs:
        boxes = sum(sum(1 for c in cs if c >= thr) for cs in per_img_confs)
        frames = sum(1 for cs in per_img_confs if any(c >= thr for c in cs))
        stats["by_conf"][f"{thr:.2f}"] = {
            "fp_boxes": boxes,
            "fp_frames": frames,
            "fp_boxes_per_100": round(boxes * 100.0 / n, 2),
            "fp_frames_pct": round(frames * 100.0 / n, 2),
        }
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    YOLO, _, _ = zse.load_ultralytics_ulm()
    model = YOLO(args.ckpt)

    results = {"ckpt": args.ckpt, "sets": {}}
    print(f"=== Empty-Scene FP Eval: {args.ckpt} (imgsz={args.imgsz}) ===")
    for d in args.dirs:
        p = Path(d)
        r = eval_dir(model, p, imgsz=args.imgsz, iou=args.iou)
        results["sets"][p.name if p.name != "images_val" else p.parent.name] = r
        print(f"  [{p}] n={r.get('n_imgs', 0)}")
        for thr, s in r.get("by_conf", {}).items():
            print(f"    conf>={thr}: {s['fp_boxes']:4d} boxes ({s['fp_boxes_per_100']:5.2f}/100 imgs) | {s['fp_frames']:3d} frames ({s['fp_frames_pct']:5.2f}%)")

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(results, indent=2))
        print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
