#!/usr/bin/env python3
"""End-to-end Benchmark: Does Blender + ArmorDatasetConverter Backfill improve Real Benchmark?

Builds two datasets in armor-ulm 18-column format from XJTLU_2023_Keypoints_ALL:
  - Fixed Real Val Set: 500 held-out real images (including 150 real B3/R3)
  - Exp A (Real-Only): 400 real train images (380 other classes + 20 scarce real B3/R3)
  - Exp B (Real + Blender-Backfill): Same 400 real train + 400 Blender-backfilled B3/R3 images

Trains yolo26ulm-armor-dual-pose from scratch on Exp A and Exp B, then evaluates both
on the exact same Fixed Real Val Set (Overall mAP + Real B3/R3 Detection & 4-Keypoint Error).
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "thirdparty" / "ArmorDatasetConverter"))
from armor import PlateSynth  # noqa: E402


def load_ultralytics_ulm():
    pkg_dir = (ROOT / "thirdparty/armor-ulm/ultralytics-ulm").resolve()
    spec = importlib.util.spec_from_file_location(
        "ultralytics",
        pkg_dir / "__init__.py",
        submodule_search_locations=[str(pkg_dir)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ultralytics"] = mod
    spec.loader.exec_module(mod)
    from ultralytics import YOLO
    from ultralytics.models.yolo.pose.train import DualPoseTrainer
    from ultralytics.models.yolo.pose.val import DualPoseValidator
    return YOLO, DualPoseTrainer, DualPoseValidator


# Map XJTLU class names -> armor-ulm (color_id, vehicle_id)
# armor-ulm: color 0=red, 1=blue, 2=gray; vehicle 0=sentry, 1=hero, 2=eng, 3=inf3, 4=inf4, 5=outpost, 6=base
XJTLU_TO_ULM = {
    "R1": (0, 1), "R2": (0, 2), "R3": (0, 3), "R4": (0, 4), "RO": (0, 5), "RS": (0, 0),
    "B1": (1, 1), "B2": (1, 2), "B3": (1, 3), "B4": (1, 4), "BO": (1, 5), "BS": (1, 0),
}


def parse_xjtlu_to_ulm(lbl_path: Path, classes: list[str]) -> list[tuple[int, int, list[float], np.ndarray]]:
    """Return list of (color_id, vehicle_id, [cx,cy,w,h], kpts_4x2)."""
    out = []
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 13:
            continue
        cname = classes[int(parts[0])]
        if cname not in XJTLU_TO_ULM:
            continue
        col_id, veh_id = XJTLU_TO_ULM[cname]
        kpts = np.array([float(x) for x in parts[5:13]], dtype=np.float64).reshape(4, 2)
        kpts = np.clip(kpts, 0.0, 1.0)
        x0, y0 = kpts.min(axis=0)
        x1, y1 = kpts.max(axis=0)
        if x1 <= x0 or y1 <= y0:
            continue
        bbox = [(x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0]
        out.append((col_id, veh_id, bbox, kpts))
    return out


def format_ulm_lines(objs: list[tuple[int, int, list[float], np.ndarray]]) -> str:
    lines = []
    for col_id, veh_id, bbox, kpts in objs:
        vals = [f"{col_id}", f"{veh_id}"] + [f"{v:.6f}" for v in bbox]
        for x, y in kpts:
            vals += [f"{x:.6f}", f"{y:.6f}", "2"]
        lines.append(" ".join(vals))
    return "\n".join(lines) + ("\n" if lines else "")


def write_data_yaml(ds_dir: Path) -> Path:
    names = {}
    veh_names = {0: "sentry", 1: "hero", 2: "eng", 3: "inf3", 4: "inf4", 5: "outpost", 6: "base"}
    col_names = {0: "red", 1: "blue", 2: "gray"}
    idx = 0
    for c in range(3):
        for v in range(7):
            names[idx] = f"{col_names[c]}_{veh_names[v]}"
            idx += 1
    cfg = {
        "path": str(ds_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 21,
        "nc_vehicle": 7,
        "nc_color": 3,
        "kpt_shape": [4, 3],
        "flip_idx": [1, 0, 3, 2],
        "names": names,
        "vehicle_names": veh_names,
    }
    yp = ds_dir / "data.yaml"
    yp.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return yp


def make_adaptive_blender_paste_fn(seeds_dir: Path, seed: int = 42):
    meta = json.loads((seeds_dir / "seeds_meta.json").read_text())
    by_color = {0: [], 1: []}
    for s in meta["seeds"]:
        im = cv2.imread(str(seeds_dir / s["file"]))
        # Estimate sticker mean luma in center box
        h, w = im.shape[:2]
        sticker_luma = float(cv2.cvtColor(im[int(h*0.25):int(h*0.75), int(w*0.25):int(w*0.75)], cv2.COLOR_BGR2GRAY).mean())
        by_color[int(s["color_id"])].append((im, sticker_luma, s))
    for c in (0, 1):
        by_color[c].sort(key=lambda x: x[1])

    rng = random.Random(seed)
    width_m = float(meta["width_m"])
    height_m = float(meta["height_m"])
    kpts = [tuple(pt) for pt in meta["keypoints_norm"]]
    state = {"target_luma": 30.0}

    def paste_fn(armor_type: int, color: int):
        cid = 0 if int(color) == 0 else 1
        cands = by_color[cid]
        # Pick from the closest half of seeds matching target image brightness
        t_luma = state["target_luma"]
        ranked = sorted(cands, key=lambda x: abs(x[1] - t_luma))
        im, s_luma, _ = rng.choice(ranked[: max(3, len(ranked) // 3)])
        gain = float(np.clip(t_luma / max(s_luma, 8.0), 0.75, 2.2)) * rng.uniform(0.88, 1.15)
        blur_sigma = rng.uniform(0.45, 1.15)
        return (width_m, height_m, im, list(kpts), cid, gain, blur_sigma)

    return paste_fn, state


def eval_real_b3r3(model, val_img_dir: Path, val_lbl_dir: Path) -> dict:
    """Evaluate detection recall, precision, color/class accuracy, and 4-kpt pixel error on real B3/R3 val set."""
    tp, fp, fn = 0, 0, 0
    kpt_errs = []
    pck2, pck5 = 0, 0

    for lbl_p in sorted(val_lbl_dir.glob("*.txt")):
        lines = [l.strip().split() for l in lbl_p.read_text().splitlines() if l.strip()]
        gt_3 = []
        for p in lines:
            cid, vid = int(p[0]), int(p[1])
            if vid == 3:
                kpts = np.array([[float(p[6]), float(p[7])], [float(p[9]), float(p[10])],
                                 [float(p[12]), float(p[13])], [float(p[15]), float(p[16])]])
                gt_3.append((cid, kpts))

        img_p = val_img_dir / f"{lbl_p.stem}.jpg"
        im = cv2.imread(str(img_p))
        h, w = im.shape[:2]
        res = model.predict(im, imgsz=416, conf=0.25, iou=0.45, verbose=False)[0]

        preds_3 = []
        if res.boxes is not None and len(res.boxes) > 0:
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            kpts_xy = res.keypoints.xy.cpu().numpy()  # (N, 4, 2)
            # In DualPoseModel, boxes.cls is vehicle_id directly (3 = infantry3)
            for ci, kxy in zip(cls_ids, kpts_xy):
                if ci == 3:
                    preds_3.append(kxy)

        matched_gt = set()
        for pkxy in preds_3:
            best_i, best_err = -1, 1e9
            for gi, (g_col, gk_norm) in enumerate(gt_3):
                if gi in matched_gt:
                    continue
                gk_px = gk_norm * np.array([w, h])
                c_dist = float(np.linalg.norm(pkxy.mean(axis=0) - gk_px.mean(axis=0)))
                diag = float(np.linalg.norm(gk_px[2] - gk_px[0]))
                if c_dist < max(25.0, diag * 0.45):
                    err = float(np.linalg.norm(pkxy - gk_px, axis=1).mean())
                    if err < best_err:
                        best_err = err
                        best_i = gi
            if best_i >= 0:
                matched_gt.add(best_i)
                tp += 1
                kpt_errs.append(best_err)
                if best_err <= 2.0:
                    pck2 += 1
                if best_err <= 5.0:
                    pck5 += 1
            else:
                fp += 1
        fn += len(gt_3) - len(matched_gt)

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": prec, "recall": rec, "f1": f1,
        "mean_kpt_err_px": float(np.mean(kpt_errs)) if kpt_errs else 999.0,
        "pck2": pck2 / max(tp, 1),
        "pck5": pck5 / max(tp, 1),
    }


def main():
    xjtlu_dir = ROOT / "data/xjtlu_2023/XJTLU_2023_Keypoints_ALL"
    seeds_dir = ROOT / "tmp/blender_seeds_3"
    exp_root = ROOT / "tmp/xjtlu_bench"
    if exp_root.exists():
        shutil.rmtree(exp_root)

    classes = (xjtlu_dir / "classes.txt").read_text().splitlines()

    # Sort numerically by image ID so we can split by contiguous ID blocks (zero frame leakage!)
    all_items = []
    for lbl_p in (xjtlu_dir / "labels").glob("*.txt"):
        img_p = xjtlu_dir / "images" / f"{lbl_p.stem}.jpg"
        if not img_p.exists():
            continue
        objs = parse_xjtlu_to_ulm(lbl_p, classes)
        if not objs:
            continue
        has_3 = any(v == 3 for _, v, _, _ in objs)
        num_id = int(lbl_p.stem) if lbl_p.stem.isdigit() else 0
        all_items.append((num_id, img_p, objs, has_3))
    all_items.sort(key=lambda x: x[0])

    # Split by ID: last 25% of B3/R3 items and last 25% of non-3 items -> strictly held-out Val pool
    items_3 = [x for x in all_items if x[3]]
    items_other = [x for x in all_items if not x[3]]

    cut_3 = int(len(items_3) * 0.75)
    cut_other = int(len(items_other) * 0.75)

    train_pool_3 = items_3[:cut_3]
    val_pool_3 = items_3[cut_3:]
    train_pool_other = items_other[:cut_other]
    val_pool_other = items_other[cut_other:]

    rng = random.Random(42)
    rng.shuffle(train_pool_3)
    rng.shuffle(val_pool_3)
    rng.shuffle(train_pool_other)
    rng.shuffle(val_pool_other)

    # Fixed Real Val Set: 150 real B3/R3 + 350 real other = 500 images
    val_items = val_pool_3[:150] + val_pool_other[:350]
    # Base Real Train Set: only 20 scarce real B3/R3 + 380 real other = 400 images
    base_train_items = train_pool_3[:20] + train_pool_other[:380]
    # Donor pool for Blender backfill (disjoint from base_train_items and val_items!)
    donor_pool = train_pool_other[380:1200]

    print(f"Split ready: Val={len(val_items)} (150 B3/R3), BaseTrain={len(base_train_items)} (20 B3/R3), DonorPool={len(donor_pool)}")

    # Create Exp A (Real-Only) and Exp B (Real + Blender-Backfill) directories
    ds_a = exp_root / "ds_real_only"
    ds_b = exp_root / "ds_real_plus_backfill"
    for ds in (ds_a, ds_b):
        for sub in ("images/train", "images/val", "labels/train", "labels/val"):
            (ds / sub).mkdir(parents=True, exist_ok=True)

    # Populate shared Val set and Base Real Train set via hardlinks/copies
    for ds in (ds_a, ds_b):
        for _, img_p, objs, _ in val_items:
            os.link(img_p, ds / "images/val" / img_p.name)
            (ds / "labels/val" / f"{img_p.stem}.txt").write_text(format_ulm_lines(objs))
        for _, img_p, objs, _ in base_train_items:
            os.link(img_p, ds / "images/train" / img_p.name)
            (ds / "labels/train" / f"{img_p.stem}.txt").write_text(format_ulm_lines(objs))

    # Generate 400 Blender-backfilled B3/R3 images into ds_b/train using ArmorDatasetConverter PlateSynth
    paste_fn, paste_state = make_adaptive_blender_paste_fn(seeds_dir, seed=42)
    synth = PlateSynth(paste_fn, seed=42)
    bf_count = 0
    for _, img_p, _, _ in donor_pool:
        if bf_count >= 400:
            break
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        # Estimate target image brightness (P95 gray) so Blender seed matches exposure
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        paste_state["target_luma"] = float(np.clip(np.percentile(gray, 95) * 0.55, 18.0, 120.0))
        res, objs = synth.process(im)
        if not objs:
            continue
        ulm_objs = []
        for o in objs:
            col_id = int(o["type"])  # 0=red, 1=blue
            kpts = np.array(o["keypoints"], dtype=np.float64).reshape(4, 2)
            ulm_objs.append((col_id, 3, o["bbox"], kpts))
        out_stem = f"bf3_{img_p.stem}"
        cv2.imwrite(str(ds_b / "images/train" / f"{out_stem}.jpg"), res)
        (ds_b / "labels/train" / f"{out_stem}.txt").write_text(format_ulm_lines(ulm_objs))
        bf_count += 1

    print(f"Generated {bf_count} Blender-backfilled B3/R3 training images into {ds_b}")

    yaml_a = write_data_yaml(ds_a)
    yaml_b = write_data_yaml(ds_b)

    YOLO, DualPoseTrainer, DualPoseValidator = load_ultralytics_ulm()
    model_cfg = str(ROOT / "thirdparty/armor-ulm/ultralytics-ulm/cfg/models/26/yolo26ulm-armor-dual-pose.yaml")

    results_summary = {}
    for run_name, ypath in [("A_RealOnly_400", yaml_a), ("B_Real400_Plus_BlenderBackfill400", yaml_b)]:
        print(f"\n================ TRAINING {run_name} ================")
        trainer = DualPoseTrainer(
            overrides=dict(
                model=model_cfg,
                data=str(ypath),
                epochs=40,
                imgsz=416,
                batch=32,
                rect=False,
                device=0,
                workers=4,
                seed=42,
                project=str(exp_root / "runs"),
                name=run_name,
                exist_ok=True,
                verbose=False,
                plots=False,
            )
        )
        trainer.train()
        best_pt = exp_root / "runs" / run_name / "weights" / "best.pt"
        val_runner = DualPoseValidator(
            args=dict(
                model=str(best_pt),
                data=str(yaml_a),
                imgsz=416,
                batch=32,
                rect=False,
                device=0,
                verbose=False,
                plots=False,
            )
        )
        val_stats = val_runner()
        eval_m = YOLO(str(best_pt))
        b3r3 = eval_real_b3r3(eval_m, ds_a / "images/val", ds_a / "labels/val")
        box_map50 = float(val_stats.get("metrics/mAP50(B)", 0.0))
        box_map = float(val_stats.get("metrics/mAP50-95(B)", 0.0))
        pose_map50 = float(val_stats.get("metrics/mAP50(P)", 0.0))
        pose_map = float(val_stats.get("metrics/mAP50-95(P)", 0.0))
        results_summary[run_name] = {
            "box_mAP50": box_map50,
            "box_mAP50_95": box_map,
            "pose_mAP50": pose_map50,
            "pose_mAP50_95": pose_map,
            "real_b3r3": b3r3,
        }
        print(f"[{run_name}] Box mAP50={box_map50:.4f}, Pose mAP50={pose_map50:.4f}, "
              f"Real B3/R3 F1={b3r3['f1']:.4f} (P={b3r3['precision']:.3f}, R={b3r3['recall']:.3f}), "
              f"KptErr={b3r3['mean_kpt_err_px']:.2f}px (PCK@2={b3r3['pck2']*100:.1f}%, PCK@5={b3r3['pck5']*100:.1f}%)")

    (exp_root / "benchmark_summary.json").write_text(json.dumps(results_summary, indent=2))
    print("\n================ FINAL BENCHMARK COMPARISON ================")
    for rn, d in results_summary.items():
        b3 = d["real_b3r3"]
        print(f"{rn:36s} | Box mAP50={d['box_mAP50']:.4f} | Pose mAP50={d['pose_mAP50']:.4f} | "
              f"B3/R3 F1={b3['f1']:.4f} (P={b3['precision']:.3f} R={b3['recall']:.3f}) | "
              f"KptErr={b3['mean_kpt_err_px']:.2f}px | PCK@5={b3['pck5']*100:.1f}%")


if __name__ == "__main__":
    main()
