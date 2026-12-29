#!/usr/bin/env python3
"""Evaluate DualPose checkpoints using the EXACT same metric functions as
tools/bench_opensource_models.py so Plan A scaling runs compare 1:1 with
SZU RobotPilots and HEBUST Actor&Thinker open-source models.

Decodes DualPose predictions directly using armor-ulm's exact NMS row layout:
  [xyxy(4), conf, veh_cls, kpts(nk), color_logits(n_color)]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bench_opensource_models as bo  # noqa: E402
import zero_shot_3d_eval as zse  # noqa: E402


def run_dualpose_predict_dir(model, img_paths: list[Path], imgsz: int = 640, conf: float = 0.08, iou: float = 0.5) -> dict[str, list[dict]]:
    """Run model.predict with a lightweight construct_result wrapper to preserve color branch."""
    captured: dict[str, list[dict]] = {}

    def _run_batch(paths: list[Path]):
        if not model.predictor:
            model.predict(source=str(paths[0]), imgsz=imgsz, conf=conf, iou=iou, verbose=False)
        pred_obj = model.predictor
        orig_construct = pred_obj.construct_result
        kd = pred_obj.model.model.kpt_shape if hasattr(pred_obj.model, "model") else pred_obj.model.kpt_shape
        nk = int(kd[0]) * int(kd[1])

        def _wrapped(pred, img, orig_img, img_path):
            r = orig_construct(pred, img, orig_img, img_path)
            name = Path(str(img_path)).name
            dets = []
            if r.boxes is not None and len(r.boxes) > 0 and r.keypoints is not None:
                boxes = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                vehs = r.boxes.cls.cpu().numpy().astype(int)
                kpts = r.keypoints.xy.cpu().numpy()
                if pred.shape[1] > 6 + nk:
                    cols = pred[:, 6 + nk :].cpu().numpy().argmax(axis=1).astype(int)
                else:
                    cols = np.full(len(confs), -1, dtype=int)
                for i in range(len(confs)):
                    dets.append({
                        "conf": float(confs[i]),
                        "veh": int(vehs[i]),
                        "col": int(cols[i]),
                        "kpts": kpts[i].astype(np.float32),
                        "box": boxes[i].astype(np.float32),
                    })
            captured[name] = dets
            return r

        pred_obj.construct_result = _wrapped
        try:
            bs = 32
            for s in range(0, len(paths), bs):
                chunk = [str(p) for p in paths[s : s + bs]]
                model.predict(source=chunk, imgsz=imgsz, conf=conf, iou=iou, verbose=False)
        finally:
            pred_obj.construct_result = orig_construct

    _run_batch(img_paths)
    for p in img_paths:
        captured.setdefault(p.name, [])
    return captured


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--val-dir", type=str, default="tmp/zs_3d_eval/ds_clean_val_763")
    ap.add_argument("--neg-dirs", nargs="*", default=["rmuc_val=tmp/rmuc_neg_pool/images_val"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", type=str, default="tmp/plan_a_eval/full_summary.json")
    args = ap.parse_args()

    YOLO, _, _ = zse.load_ultralytics_ulm()
    val_dir = Path(args.val_dir)
    gt_items = bo.load_val_gt(val_dir / "images/val", val_dir / "labels/val")
    val_paths = [x[0] for x in gt_items]

    neg_sets = []
    for spec in args.neg_dirs:
        tag, path_s = spec.split("=", 1) if "=" in spec else (Path(spec).parent.name, spec)
        p = Path(path_s)
        if p.exists():
            neg_sets.append((tag, sorted(p.glob("*.jpg"))))
        else:
            print(f"[warn] missing neg dir: {p}")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_p.read_text()) if out_p.exists() else {}

    for spec in args.ckpts:
        name, ckpt = spec.split("=", 1)
        t0 = time.time()
        print(f"\n=== Evaluating {name} ({ckpt}) ===")
        model = YOLO(ckpt)
        val_preds = run_dualpose_predict_dir(model, val_paths, imgsz=args.imgsz, conf=0.08, iou=0.5)
        ev25 = bo.eval_preds_on_val(gt_items, val_preds, conf_thr=0.25)
        ev50 = bo.eval_preds_on_val(gt_items, val_preds, conf_thr=0.50)

        emp_all = {}
        for tag, imgs in neg_sets:
            np_map = run_dualpose_predict_dir(model, imgs, imgsz=args.imgsz, conf=0.08, iou=0.5)
            emp_all[tag] = bo.eval_empty_preds(np_map, len(imgs))

        elapsed = round(time.time() - t0, 1)
        results[name] = {
            "ckpt": ckpt,
            "runtime_s": elapsed,
            "eval_conf_0.25": ev25,
            "eval_conf_0.50": ev50,
            "empty": emp_all,
        }
        b = ev25["b3r3"]
        a = ev25["all_small"]
        print(
            f"  [{name}] {elapsed:.1f}s | B3/R3@0.25 P={b['P']} R={b['R']} F1={b['F1']} "
            f"FP={b['fp_other']}/{b['fp_bg']} kpt={b['kpt_mean']}/{b['kpt_med']}px "
            f"PCK5={b['pck5']}% NME={b['nme_mean_pct']}/{b['nme_med_pct']}% colAcc={b['color_acc']}"
        )
        print(f"    diag={b['recall_by_diag']} | yaw={b['recall_by_yaw']} | cs={b['recall_color_size']}")
        print(f"    ALL@0.25 P={a['P']} R={a['R']} F1={a['F1']} per_cls={a['per_class_recall']}")
        for tag, em in emp_all.items():
            print(f"    EMPTY[{tag}] FP/100: { {k: v['fp_boxes_per_100'] for k, v in em['by_conf'].items()} }")

    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
