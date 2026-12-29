#!/usr/bin/env python3
"""Post-process raw Mode B RMUC renders with v3b-style optical realism, empty labels,
and build a labeled preview grid + luminance QA summary.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from synth_hard_negs import apply_camera_optics  # noqa: E402


def build_grid(items: list[dict], out_path: Path, max_tiles: int = 24, cols: int = 6, tw: int = 360, th: int = 216):
    # Pick balanced sample across categories if > max_tiles
    if len(items) > max_tiles:
        by_cat: dict[str, list[dict]] = {}
        for it in items:
            by_cat.setdefault(it["category"], []).append(it)
        picked = []
        cats = sorted(by_cat.keys())
        idx = 0
        while len(picked) < max_tiles:
            added = False
            for c in cats:
                if idx < len(by_cat[c]) and len(picked) < max_tiles:
                    picked.append(by_cat[c][idx])
                    added = True
            if not added:
                break
            idx += 1
        items = picked

    rows = math.ceil(len(items) / cols)
    pad = 6
    hdr = 22
    canvas = np.full((rows * (th + hdr + pad) + pad, cols * (tw + pad) + pad, 3), (20, 22, 28), dtype=np.uint8)
    for i, it in enumerate(items):
        r, c = divmod(i, cols)
        im = cv2.imread(it["final_path"])
        if im is None:
            continue
        tile = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        x = pad + c * (tw + pad)
        y = pad + r * (th + hdr + pad)
        canvas[y + hdr : y + hdr + th, x : x + tw] = tile
        cv2.rectangle(canvas, (x, y), (x + tw, y + hdr), (36, 40, 50), -1)
        lbl = f"{i:02d} {it['category']} | {it['mood'][:9]}"
        cv2.putText(canvas, lbl, (x + 5, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 236, 245), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 91])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tiles", type=int, default=24)
    ap.add_argument("--min-lum", type=float, default=6.0, help="Warn/drop near-black frames below this mean luminance")
    args = ap.parse_args()

    work = Path(args.work_dir).resolve()
    manifest = json.loads((work / "manifest.json").read_text())
    records = manifest["records"]

    for split in ("train", "val"):
        (work / f"images_{split}").mkdir(parents=True, exist_ok=True)
        (work / f"labels_{split}").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    out_items = []
    lums = []
    dropped = 0
    for rec in records:
        raw_p = Path(rec["raw_path"])
        img = cv2.imread(str(raw_p))
        if img is None:
            dropped += 1
            continue
        opt = apply_camera_optics(img, rng)
        mean_lum = float(opt.mean())
        if mean_lum < args.min_lum:
            dropped += 1
            continue
        lums.append(mean_lum)
        stem = raw_p.stem
        split = rec["split"]
        dst_img = work / f"images_{split}" / f"{stem}.jpg"
        dst_lbl = work / f"labels_{split}" / f"{stem}.txt"
        q = int(rng.integers(91, 97))
        cv2.imwrite(str(dst_img), opt, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        dst_lbl.write_text("")
        out_items.append({**rec, "final_path": str(dst_img), "mean_lum": round(mean_lum, 2)})

    summary = {
        "total_in": len(records),
        "kept": len(out_items),
        "dropped": dropped,
        "kept_train": sum(1 for x in out_items if x["split"] == "train"),
        "kept_val": sum(1 for x in out_items if x["split"] == "val"),
        "lum_min": round(float(min(lums)), 1) if lums else 0.0,
        "lum_p50": round(float(np.median(lums)), 1) if lums else 0.0,
        "lum_max": round(float(max(lums)), 1) if lums else 0.0,
    }
    (work / "post_summary.json").write_text(json.dumps(summary, indent=2))
    build_grid(out_items, work / "preview_grid.jpg", max_tiles=args.max_tiles)
    print(f"[post] DONE {summary}")


if __name__ == "__main__":
    main()
