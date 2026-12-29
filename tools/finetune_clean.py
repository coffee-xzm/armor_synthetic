#!/usr/bin/env python3
"""Create a cleaned hardlinked dataset (dropping flagged poisoned negatives) and
run a short MuSGD fine-tune + canonical DualPoseValidator evaluation."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "thirdparty/ArmorDatasetConverter"))

import pure_synth_v2 as ps2  # noqa: E402
import zero_shot_3d_eval as zse  # noqa: E402


def build_clean_dataset(
    src_ds: Path,
    out_ds: Path,
    drop_names: set[str],
    drop_all_neg: bool = False,
    add_neg_dir: str = "",
    add_neg_count: int = 0,
    seed: int = 42,
) -> dict:
    import random
    if out_ds.exists():
        shutil.rmtree(out_ds)
    for sub in ("images/train", "labels/train", "images/val", "labels/val"):
        (out_ds / sub).mkdir(parents=True, exist_ok=True)

    tr_kept, tr_dropped = 0, 0
    neg_kept, neg_dropped = 0, 0
    for img_p in sorted((src_ds / "images/train").glob("*")):
        if not img_p.is_file():
            continue
        is_neg = img_p.name.startswith("neg_")
        if (drop_all_neg and is_neg) or (img_p.name in drop_names):
            tr_dropped += 1
            if is_neg:
                neg_dropped += 1
            continue
        lbl_p = src_ds / "labels/train" / f"{img_p.stem}.txt"
        os.link(img_p, out_ds / "images/train" / img_p.name)
        if lbl_p.exists():
            os.link(lbl_p, out_ds / "labels/train" / lbl_p.name)
        tr_kept += 1
        if is_neg:
            neg_kept += 1

    neg_added = 0
    if add_neg_dir:
        nd = Path(add_neg_dir).resolve()
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        pool = sorted([p for p in nd.iterdir() if p.is_file() and p.suffix.lower() in exts])
        rng = random.Random(seed)
        rng.shuffle(pool)
        if add_neg_count > 0:
            pool = pool[:add_neg_count]
        for img_p in pool:
            dst_name = f"neg_rmuc_{img_p.name}" if not img_p.name.startswith("neg_") else img_p.name
            os.link(img_p, out_ds / "images/train" / dst_name)
            (out_ds / "labels/train" / f"{Path(dst_name).stem}.txt").write_text("")
            neg_added += 1
            tr_kept += 1
            neg_kept += 1

    val_kept = 0
    for img_p in sorted((src_ds / "images/val").glob("*")):
        if not img_p.is_file():
            continue
        lbl_p = src_ds / "labels/val" / f"{img_p.stem}.txt"
        os.link(img_p, out_ds / "images/val" / img_p.name)
        if lbl_p.exists():
            os.link(lbl_p, out_ds / "labels/val" / lbl_p.name)
        val_kept += 1

    yaml_lines = []
    for line in (src_ds / "data.yaml").read_text().splitlines():
        if line.startswith("path:"):
            yaml_lines.append(f"path: {out_ds.resolve()}")
        else:
            yaml_lines.append(line)
    (out_ds / "data.yaml").write_text("\n".join(yaml_lines) + "\n")

    stats = {
        "train_kept": tr_kept,
        "train_dropped": tr_dropped,
        "neg_kept": neg_kept,
        "neg_added": neg_added,
        "neg_dropped": neg_dropped,
        "val_kept": val_kept,
    }
    print(f"[clean-ds] {out_ds.name}: {json.dumps(stats)}")
    return stats


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-ds", type=str, required=True)
    ap.add_argument("--out-ds", type=str, required=True)
    ap.add_argument("--drop-list", type=str, default="")
    ap.add_argument("--drop-all-neg", action="store_true")
    ap.add_argument("--add-neg-dir", type=str, default="")
    ap.add_argument("--add-neg-count", type=int, default=0)
    ap.add_argument("--init-weights", type=str, required=True)
    ap.add_argument("--project", type=str, required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr0", type=float, default=0.0025)
    ap.add_argument("--lrf", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--close-mosaic", type=int, default=5)
    ap.add_argument("--optimizer", type=str, default="MuSGD")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--save-summary", type=str, required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    src_ds = Path(args.src_ds).resolve()
    out_ds = Path(args.out_ds).resolve()
    drop_names: set[str] = set()
    if args.drop_list:
        dl = Path(args.drop_list)
        if dl.exists():
            drop_names = {ln.strip() for ln in dl.read_text().splitlines() if ln.strip()}

    ds_stats = build_clean_dataset(
        src_ds, out_ds, drop_names,
        drop_all_neg=args.drop_all_neg,
        add_neg_dir=args.add_neg_dir,
        add_neg_count=args.add_neg_count,
        seed=args.seed,
    )
    if args.skip_train:
        return

    YOLO, DualPoseTrainer, DualPoseValidator = zse.load_ultralytics_ulm()
    project = Path(args.project).resolve()
    print(
        f"\n================ FINETUNE {args.run_name} "
        f"(init={args.init_weights}, ep={args.epochs}, lr0={args.lr0}, opt={args.optimizer}, batch={args.batch}) ================",
        flush=True,
    )
    t0 = time.time()
    trainer = DualPoseTrainer(
        overrides={
            "model": str(Path(args.init_weights).resolve()),
            "data": str(out_ds / "data.yaml"),
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": 0,
            "workers": args.workers,
            "project": str(project),
            "name": args.run_name,
            "exist_ok": True,
            "seed": args.seed,
            "optimizer": args.optimizer,
            "lr0": args.lr0,
            "lrf": args.lrf,
            "warmup_epochs": args.warmup_epochs,
            "cos_lr": True,
            "fliplr": 0.0,
            "flipud": 0.0,
            "close_mosaic": args.close_mosaic,
            "val": True,
            "plots": False,
            "verbose": False,
            "cache": "ram",
        }
    )
    trainer.train()
    elapsed_min = round((time.time() - t0) / 60.0, 2)

    best_pt = project / args.run_name / "weights/best.pt"
    val_runner = DualPoseValidator(
        args={
            "model": str(best_pt),
            "data": str(out_ds / "data.yaml"),
            "imgsz": args.imgsz,
            "batch": 1,
            "device": 0,
            "plots": False,
            "verbose": False,
        }
    )
    metrics = val_runner(model=str(best_pt))

    eval_m = YOLO(str(best_pt))
    b3r3 = zse.eval_real_b3r3(eval_m, out_ds / "images/val", out_ds / "labels/val", imgsz=args.imgsz)
    diag = ps2.run_diagnostic(eval_m, out_ds / "images/val", out_ds / "labels/val", imgsz=args.imgsz)

    result = {
        "run_name": args.run_name,
        "init_weights": args.init_weights,
        "optimizer": args.optimizer,
        "epochs": args.epochs,
        "lr0": args.lr0,
        "elapsed_min": elapsed_min,
        "ds_stats": ds_stats,
        "box_mAP50": round(float(metrics.get("metrics/mAP50(B)", 0.0)), 4),
        "box_mAP50_95": round(float(metrics.get("metrics/mAP50-95(B)", 0.0)), 4),
        "pose_mAP50": round(float(metrics.get("metrics/mAP50(P)", 0.0)), 4),
        "pose_mAP50_95": round(float(metrics.get("metrics/mAP50-95(P)", 0.0)), 4),
        "real_b3r3_eval": b3r3,
        "diagnostic": diag,
    }
    summary_out = Path(args.save_summary)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(result, indent=2))
    print("\n================ FINETUNE EVAL SUMMARY ================")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
