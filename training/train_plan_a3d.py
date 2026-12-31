#!/usr/bin/env python3
"""Standalone Hydra trainer for PlanA3d (leaves legacy tools/pure_synth_v2.py untouched).

Matches PlanA3c_8000 hyperparameters while exposing color-safe HSV augmentation
(hsv_h / hsv_s / hsv_v) so Ultralytics' default hsv_s=0.7 doesn't undo Layer 2
gray_off neutralization and lit LED saturation preservation.

Usage:
  python3 tools/train_plan_a3d.py
  python3 tools/train_plan_a3d.py train.notify=true
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import zero_shot_3d_eval as zse  # noqa: E402
from pure_synth_v2 import run_diagnostic  # noqa: E402


@hydra.main(version_base=None, config_path=str(ROOT / "configs"), config_name="train/plan_a3d")
def main(cfg: DictConfig) -> None:
    YOLO, DualPoseTrainer, DualPoseValidator = zse.load_ultralytics_ulm()

    tc = cfg.train
    exp_root = Path(tc.exp_root)
    if not exp_root.is_absolute():
        exp_root = ROOT / exp_root
    ds = exp_root / tc.ds_name
    model_cfg = Path(tc.model_cfg)
    if not model_cfg.is_absolute():
        model_cfg = ROOT / model_cfg
    run_name = str(tc.run_name)

    exp_root.mkdir(parents=True, exist_ok=True)
    (exp_root / "effective_train_config.yaml").write_text(OmegaConf.to_yaml(cfg))

    overrides = {
        "model": str(model_cfg),
        "data": str(ds / "data.yaml"),
        "epochs": int(tc.epochs),
        "imgsz": int(tc.imgsz),
        "batch": int(tc.batch),
        "device": int(tc.device),
        "workers": int(tc.workers),
        "project": str(exp_root / "runs"),
        "name": run_name,
        "exist_ok": True,
        "seed": int(tc.seed),
        "optimizer": str(tc.optimizer),
        "lr0": float(tc.lr0),
        "lrf": float(tc.lrf),
        "cos_lr": bool(tc.cos_lr),
        "fliplr": float(tc.fliplr),
        "flipud": float(tc.flipud),
        "close_mosaic": int(tc.close_mosaic),
        "amp": bool(tc.amp),
        "val": bool(tc.val),
        "plots": False,
        "verbose": False,
        "cache": str(tc.cache),
        "hsv_h": float(tc.hsv_h),
        "hsv_s": float(tc.hsv_s),
        "hsv_v": float(tc.hsv_v),
    }
    pretrained = str(tc.get("pretrained", "") or "").strip()
    if pretrained:
        overrides["pretrained"] = pretrained
    if tc.get("freeze", None) is not None:
        overrides["freeze"] = int(tc.freeze)
    if tc.get("save_period", None) is not None:
        overrides["save_period"] = int(tc.save_period)
    if tc.get("patience", None) is not None:
        overrides["patience"] = int(tc.patience)

    print(
        f"\n================ TRAINING {run_name} "
        f"(opt={tc.optimizer}, epochs={tc.epochs}, lr0={tc.lr0}, batch={tc.batch}, "
        f"hsv_h={tc.hsv_h}, hsv_s={tc.hsv_s}, hsv_v={tc.hsv_v}, "
        f"pretrained={pretrained or 'none'}, freeze={overrides.get('freeze', 'none')}, "
        f"save_period={overrides.get('save_period', -1)}) ================",
        flush=True,
    )
    t0 = time.time()
    trainer = DualPoseTrainer(overrides=overrides)
    trainer.train()
    elapsed_min = round((time.time() - t0) / 60.0, 2)

    best_pt = exp_root / "runs" / run_name / "weights/best.pt"
    val_runner = DualPoseValidator(
        args={
            "model": str(best_pt),
            "data": str(ds / "data.yaml"),
            "imgsz": int(tc.imgsz),
            "batch": 1,
            "device": int(tc.device),
            "plots": False,
            "verbose": False,
        }
    )
    metrics = val_runner(model=str(best_pt))

    eval_m = YOLO(str(best_pt))
    b3r3 = zse.eval_real_b3r3(eval_m, ds / "images/val", ds / "labels/val", imgsz=int(tc.imgsz))
    diag = run_diagnostic(eval_m, ds / "images/val", ds / "labels/val", imgsz=int(tc.imgsz))

    summary_out = Path(tc.save_summary)
    if not summary_out.is_absolute():
        summary_out = ROOT / summary_out
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "run_name": run_name,
        "pretrained": pretrained or None,
        "optimizer": str(tc.optimizer),
        "fliplr": float(tc.fliplr),
        "hsv_h": float(tc.hsv_h),
        "hsv_s": float(tc.hsv_s),
        "hsv_v": float(tc.hsv_v),
        "val": bool(tc.val),
        "elapsed_min": elapsed_min,
        "box_mAP50": round(float(metrics.get("metrics/mAP50(B)", 0.0)), 4),
        "box_mAP50_95": round(float(metrics.get("metrics/mAP50-95(B)", 0.0)), 4),
        "pose_mAP50": round(float(metrics.get("metrics/mAP50(P)", 0.0)), 4),
        "pose_mAP50_95": round(float(metrics.get("metrics/mAP50-95(P)", 0.0)), 4),
        "real_b3r3_eval": b3r3,
        "diagnostic": diag,
    }
    summary_out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[train_plan_a3d] Done in {elapsed_min:.2f} min -> {summary_out}", flush=True)
    print(json.dumps({k: result[k] for k in ("run_name", "elapsed_min", "box_mAP50", "box_mAP50_95", "pose_mAP50", "pose_mAP50_95")}, indent=2))

    if bool(tc.notify):
        try:
            import subprocess
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools/notify_email.py"),
                    "--subject",
                    f"[armor_learning] {run_name} done ({elapsed_min:.1f}m)",
                    "--body",
                    json.dumps(result, indent=2, ensure_ascii=False),
                ],
                check=False,
            )
        except Exception as e:
            print(f"[train_plan_a3d] WARN: notify failed: {e}", flush=True)


if __name__ == "__main__":
    main()
