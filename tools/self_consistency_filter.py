#!/usr/bin/env python3
"""Zero-external-teacher self-consistency filter for unlabeled armors.

Runs multiple self-trained armor pose models (e.g. PureSynth v3b_8000 and
v3c_4000) across multiple image scales (e.g. 640 and 960). An image is flagged
as likely containing an unlabeled real armor ONLY when cross-model / cross-scale
consensus is met (to avoid deleting hard negatives such as single lightbars or
vertical reflections).

Example:
  python tools/self_consistency_filter.py \
    --img-dir tmp/zs_3d_eval_v3c_4000/ds_pure_synth_v3c_4000/images/train \
    --glob "neg_*.jpg" \
    --models \
      tmp/zs_3d_eval_v3b_8000/runs/PureSynth_v3b_8000_MuSGD/weights/best.pt \
      tmp/zs_3d_eval_v3c_4000/runs/PureSynth_v3c_4000_MuSGD/weights/best.pt \
    --imgszs 640 960 \
    --conf-thr 0.50 --iou-thr 0.50 --min-votes 3 \
    --out-json tmp/zs_3d_eval_v3c_4000/self_consistency_neg.json \
    --save-grid tmp/zs_3d_eval_v3c_4000/self_consistency_flagged.jpg \
    --drop-list tmp/zs_3d_eval_v3c_4000/neg_drop_list.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "thirdparty/ArmorDatasetConverter"))

import zero_shot_3d_eval as zse  # noqa: E402


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix0, iy0 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix1, iy1 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (
        max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
        + max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
        - inter
    )
    return inter / max(ua, 1e-6)


def load_gt_boxes(lbl_path: Path, w: int, h: int) -> list[np.ndarray]:
    if not lbl_path.exists():
        return []
    boxes: list[np.ndarray] = []
    for line in lbl_path.read_text().splitlines():
        p = line.split()
        if len(p) >= 18:
            xs = [float(p[6]) * w, float(p[9]) * w, float(p[12]) * w, float(p[15]) * w]
            ys = [float(p[7]) * h, float(p[10]) * h, float(p[13]) * h, float(p[16]) * h]
            boxes.append(np.array([min(xs), min(ys), max(xs), max(ys)], dtype=np.float32))
        elif len(p) >= 6:
            cx, cy, bw, bh = float(p[2]) * w, float(p[3]) * h, float(p[4]) * w, float(p[5]) * h
            boxes.append(np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dtype=np.float32))
    return boxes


def cluster_votes(
    dets: list[dict],
    iou_thr: float,
    min_votes: int,
    n_models: int,
    require_all_models: bool,
) -> list[dict]:
    """Greedy IoU clustering across (model_idx, imgsz) votes."""
    if not dets:
        return []
    dets_sorted = sorted(dets, key=lambda d: d["conf"], reverse=True)
    clusters: list[list[dict]] = []
    for d in dets_sorted:
        placed = False
        for cl in clusters:
            # Prefer matching representative box of cluster
            if box_iou(d["box"], cl[0]["box"]) >= iou_thr:
                # Keep at most one vote per (model_idx, imgsz)
                key = (d["model_idx"], d["imgsz"])
                if not any((x["model_idx"], x["imgsz"]) == key for x in cl):
                    cl.append(d)
                placed = True
                break
        if not placed:
            clusters.append([d])

    consensus: list[dict] = []
    for cl in clusters:
        votes = len(cl)
        model_ids = sorted({x["model_idx"] for x in cl})
        if votes < min_votes:
            continue
        if require_all_models and len(model_ids) < n_models:
            continue
        avg_box = np.mean([x["box"] for x in cl], axis=0)
        cls_counts: dict[int, int] = {}
        for x in cl:
            cls_counts[x["cls"]] = cls_counts.get(x["cls"], 0) + 1
        top_cls = max(cls_counts.items(), key=lambda kv: kv[1])[0]
        consensus.append(
            {
                "box": [round(float(v), 1) for v in avg_box],
                "cls": int(top_cls),
                "votes": votes,
                "model_ids": model_ids,
                "max_conf": round(max(x["conf"] for x in cl), 4),
                "mean_conf": round(float(np.mean([x["conf"] for x in cl])), 4),
                "per_vote": [
                    {
                        "m": x["model_idx"],
                        "s": x["imgsz"],
                        "cls": x["cls"],
                        "conf": round(x["conf"], 4),
                    }
                    for x in cl
                ],
            }
        )
    consensus.sort(key=lambda c: c["max_conf"], reverse=True)
    return consensus


def save_flagged_grid(flagged: list[dict], out_path: Path, max_tiles: int = 16) -> None:
    if not flagged:
        return
    picks = sorted(flagged, key=lambda r: r["consensus"][0]["max_conf"], reverse=True)[:max_tiles]
    tiles: list[np.ndarray] = []
    tw, th = 420, 260
    for rec in picks:
        im = cv2.imread(rec["path"])
        if im is None:
            continue
        for c in rec["consensus"]:
            x0, y0, x1, y1 = [int(round(v)) for v in c["box"]]
            cv2.rectangle(im, (x0, y0), (x1, y1), (0, 0, 255), 3)
            label = f"c{c['cls']} v={c['votes']} {c['max_conf']:.2f}"
            cv2.putText(
                im, label, (max(0, x0), max(22, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )
        scale = min(tw / im.shape[1], th / im.shape[0])
        rs = cv2.resize(im, (int(im.shape[1] * scale), int(im.shape[0] * scale)))
        canvas = np.zeros((th, tw, 3), dtype=np.uint8)
        oy, ox = (th - rs.shape[0]) // 2, (tw - rs.shape[1]) // 2
        canvas[oy : oy + rs.shape[0], ox : ox + rs.shape[1]] = rs
        cv2.putText(canvas, Path(rec["path"]).name[:34], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        tiles.append(canvas)
    if not tiles:
        return
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    print(f"[grid] saved {len(picks)} flagged tiles -> {out_path}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", type=str, required=True)
    ap.add_argument("--glob", type=str, default="neg_*.jpg")
    ap.add_argument("--lbl-dir", type=str, default="", help="可选：排除与已有 GT 重叠的命中")
    ap.add_argument("--gt-iou-excl", type=float, default=0.30)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--imgszs", nargs="+", type=int, default=[640, 960])
    ap.add_argument("--conf-thr", type=float, default=0.50)
    ap.add_argument("--iou-thr", type=float, default=0.50)
    ap.add_argument("--min-votes", type=int, default=3)
    ap.add_argument("--allow-single-model", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--drop-list", type=str, default="")
    ap.add_argument("--save-grid", type=str, default="")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    img_dir = Path(args.img_dir)
    lbl_dir = Path(args.lbl_dir) if args.lbl_dir else None
    imgs = sorted(img_dir.glob(args.glob))
    print(
        f"[filter] imgs={len(imgs)} models={len(args.models)} imgszs={args.imgszs} "
        f"conf>={args.conf_thr} iou>={args.iou_thr} min_votes={args.min_votes} "
        f"require_all_models={not args.allow_single_model}"
    )
    if not imgs:
        print("[filter] no images matched glob", args.glob)
        return

    YOLO, _, _ = zse.load_ultralytics_ulm()
    per_img_dets: dict[str, list[dict]] = {str(p): [] for p in imgs}

    for mi, mp in enumerate(args.models):
        model = YOLO(mp)
        print(f"[filter] model[{mi}] = {mp}")
        for sz in args.imgszs:
            for i in range(0, len(imgs), args.batch):
                chunk = imgs[i : i + args.batch]
                results = model.predict(
                    [str(p) for p in chunk],
                    imgsz=sz,
                    conf=args.conf_thr,
                    iou=0.5,
                    verbose=False,
                )
                for p, r in zip(chunk, results):
                    if r.boxes is None or len(r.boxes) == 0:
                        continue
                    gt_boxes: list[np.ndarray] = []
                    if lbl_dir is not None:
                        h, w = r.orig_shape
                        gt_boxes = load_gt_boxes(lbl_dir / f"{p.stem}.txt", w, h)
                    xyxy = r.boxes.xyxy.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy()
                    clss = r.boxes.cls.cpu().numpy()
                    for b, cf, cl in zip(xyxy, confs, clss):
                        if gt_boxes and any(box_iou(b, g) >= args.gt_iou_excl for g in gt_boxes):
                            continue
                        per_img_dets[str(p)].append(
                            {
                                "model_idx": mi,
                                "imgsz": sz,
                                "cls": int(cl),
                                "conf": float(cf),
                                "box": b.astype(np.float32),
                            }
                        )

    flagged: list[dict] = []
    any_hit_count = 0
    for p in imgs:
        dets = per_img_dets[str(p)]
        if dets:
            any_hit_count += 1
        cons = cluster_votes(
            dets,
            iou_thr=args.iou_thr,
            min_votes=args.min_votes,
            n_models=len(args.models),
            require_all_models=not args.allow_single_model,
        )
        if cons:
            flagged.append({"path": str(p), "name": p.name, "consensus": cons})

    report = {
        "config": {
            "img_dir": str(img_dir),
            "glob": args.glob,
            "models": args.models,
            "imgszs": args.imgszs,
            "conf_thr": args.conf_thr,
            "iou_thr": args.iou_thr,
            "min_votes": args.min_votes,
            "require_all_models": not args.allow_single_model,
        },
        "total_imgs": len(imgs),
        "any_hit_imgs": any_hit_count,
        "flagged_imgs": len(flagged),
        "flagged_ratio_pct": round(100.0 * len(flagged) / max(len(imgs), 1), 2),
        "flagged": flagged,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    print(
        f"[filter] done: any_hit={any_hit_count}/{len(imgs)}, "
        f"consensus_flagged={len(flagged)}/{len(imgs)} ({report['flagged_ratio_pct']:.2f}%)"
    )
    print(f"[json] -> {out_json}")

    if args.drop_list:
        dl = Path(args.drop_list)
        dl.parent.mkdir(parents=True, exist_ok=True)
        dl.write_text("\n".join(r["name"] for r in flagged) + ("\n" if flagged else ""))
        print(f"[drop-list] -> {dl}")

    if args.save_grid:
        save_flagged_grid(flagged, Path(args.save_grid))


if __name__ == "__main__":
    main()
