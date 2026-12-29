#!/usr/bin/env python3
"""严格控制变量的下游 Benchmark 实验：
  - Exp A: Real-Only (400 张真实图，含 20 张稀缺真实 B3/R3)
  - Exp B: Real + 250 张 2D 正交贴图回填 B3/R3 (PlateSynth)
  - Exp C: Real + 250 张 3D 物理渲染回填 B3/R3 (PnP + 光照/色温/曝光 + Cycles 3D + 物理 Bloom/PSF/噪声)

三组在完全相同的 500 张零泄漏真实 XJTLU 验证集 (含 150 张真实 B3/R3) 上评测。

用法:
  1) 切分数据、生成 Exp A/B 与 Exp C 的 3D 种子清单:
     python3 tools/benchmark_3d_vs_2d.py prepare
  2) 调用 Blender 渲染 Exp C 的 3D 装甲板:
     /home/coffee/blender-5.2.2-linux-x64/blender --background blender/armor_A_B1_red.blend \
         --python tools/blender_render_3d_backfill.py -- \
         --manifest tmp/xjtlu_bench_3d/bf3d_work/seeds_manifest.json --samples 20
  3) 合成 Exp C 图像并训练评测 Exp A / B / C:
     python3 tools/benchmark_3d_vs_2d.py train
"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT / "tools"))

from armor import PlateSynth  # noqa: E402
import synth_3d_backfill as s3d  # noqa: E402

EXP_ROOT = ROOT / "tmp/xjtlu_bench_3d"
XJTLU_DIR = ROOT / "data/xjtlu_2023/XJTLU_2023_Keypoints_ALL"
SEEDS_2D_DIR = ROOT / "tmp/blender_seeds_3"

XJTLU_TO_ULM = {
    "R2": (0, 2), "R3": (0, 3), "R4": (0, 4), "RO": (0, 5), "RS": (0, 0),
    "B2": (1, 2), "B3": (1, 3), "B4": (1, 4), "BO": (1, 5), "BS": (1, 0),
}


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


def parse_xjtlu_to_ulm(lbl_path: Path, classes: list[str]):
    out = []
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 13:
            continue
        cname = classes[int(parts[0])]
        if cname not in XJTLU_TO_ULM:
            continue
        col_id, veh_id = XJTLU_TO_ULM[cname]
        kpts = np.clip(np.array([float(x) for x in parts[5:13]], dtype=np.float64).reshape(4, 2), 0.0, 1.0)
        x0, y0 = kpts.min(axis=0)
        x1, y1 = kpts.max(axis=0)
        if x1 <= x0 or y1 <= y0:
            continue
        bbox = [(x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0]
        out.append((col_id, veh_id, bbox, kpts, cname))
    return out


def format_ulm_lines(objs) -> str:
    lines = []
    for col_id, veh_id, bbox, kpts in objs:
        vals = [f"{col_id}", f"{veh_id}"] + [f"{v:.6f}" for v in bbox]
        for x, y in kpts:
            vals += [f"{x:.6f}", f"{y:.6f}", "2"]
        lines.append(" ".join(vals))
    return "\n".join(lines) + ("\n" if lines else "")


def write_data_yaml(ds_dir: Path) -> Path:
    veh_names = {0: "sentry", 1: "no1", 2: "no2", 3: "no3", 4: "no4", 5: "outpost", 6: "base"}
    col_names = {0: "red", 1: "blue", 2: "gray"}
    names = {}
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


def make_2d_paste_fn(seeds_dir: Path, seed: int = 42):
    meta = json.loads((seeds_dir / "seeds_meta.json").read_text())
    by_color = {0: [], 1: []}
    for s in meta["seeds"]:
        im = cv2.imread(str(seeds_dir / s["file"]))
        h, w = im.shape[:2]
        luma = float(cv2.cvtColor(im[int(h * 0.25) : int(h * 0.75), int(w * 0.25) : int(w * 0.75)], cv2.COLOR_BGR2GRAY).mean())
        by_color[int(s["color_id"])].append((im, luma))
    rng = random.Random(seed)
    width_m, height_m = float(meta["width_m"]), float(meta["height_m"])
    kpts = [tuple(pt) for pt in meta["keypoints_norm"]]
    state = {"target_luma": 30.0}

    def paste_fn(armor_type: int, color: int):
        cid = 0 if int(color) == 0 else 1
        ranked = sorted(by_color[cid], key=lambda x: abs(x[1] - state["target_luma"]))
        im, s_luma = rng.choice(ranked[: max(3, len(ranked) // 3)])
        gain = float(np.clip(state["target_luma"] / max(s_luma, 8.0), 0.75, 2.2)) * rng.uniform(0.88, 1.15)
        blur_sigma = rng.uniform(0.45, 1.15)
        return (width_m, height_m, im, list(kpts), cid, gain, blur_sigma)

    return paste_fn, state


def prepare(args):
    if EXP_ROOT.exists():
        shutil.rmtree(EXP_ROOT)
    classes = (XJTLU_DIR / "classes.txt").read_text().splitlines()

    all_items = []
    for lbl_p in (XJTLU_DIR / "labels").glob("*.txt"):
        img_p = XJTLU_DIR / "images" / f"{lbl_p.stem}.jpg"
        if not img_p.exists():
            continue
        objs = parse_xjtlu_to_ulm(lbl_p, classes)
        if not objs:
            continue
        has_3 = any(v == 3 for _, v, _, _, _ in objs)
        num_id = int(lbl_p.stem) if lbl_p.stem.isdigit() else 0
        all_items.append((num_id, img_p, objs, has_3))
    all_items.sort(key=lambda x: x[0])

    items_3 = [x for x in all_items if x[3]]
    items_other = [x for x in all_items if not x[3]]
    cut_3 = int(len(items_3) * 0.75)
    cut_other = int(len(items_other) * 0.75)

    train_pool_3, val_pool_3 = items_3[:cut_3], items_3[cut_3:]
    train_pool_other, val_pool_other = items_other[:cut_other], items_other[cut_other:]

    rng = random.Random(args.seed)
    for pool in (train_pool_3, val_pool_3, train_pool_other, val_pool_other):
        rng.shuffle(pool)

    val_items = val_pool_3[:150] + val_pool_other[:350]
    base_train_items = train_pool_3[:20] + train_pool_other[:380]
    donor_pool = train_pool_other[380:1400]

    ds_a = EXP_ROOT / "ds_real_only"
    ds_b = EXP_ROOT / "ds_real_plus_2d"
    ds_c = EXP_ROOT / "ds_real_plus_3d"
    for ds in (ds_a, ds_b, ds_c):
        for sub in ("images/train", "images/val", "labels/train", "labels/val"):
            (ds / sub).mkdir(parents=True, exist_ok=True)
        for _, img_p, objs, _ in val_items:
            os.link(img_p, ds / "images/val" / img_p.name)
            (ds / "labels/val" / f"{img_p.stem}.txt").write_text(
                format_ulm_lines([(c, v, b, k) for c, v, b, k, _ in objs])
            )
        for _, img_p, objs, _ in base_train_items:
            os.link(img_p, ds / "images/train" / img_p.name)
            (ds / "labels/train" / f"{img_p.stem}.txt").write_text(
                format_ulm_lines([(c, v, b, k) for c, v, b, k, _ in objs])
            )
        write_data_yaml(ds)

    # 1. 为 Exp C 提取 3D 物理种子并擦除背景 (目标 num_synth 张)，同时记录选中的 donor 供 Exp B 使用
    bf3d_work = EXP_ROOT / "bf3d_work"
    bg_dir = bf3d_work / "erased_bg"
    bg_dir.mkdir(parents=True, exist_ok=True)

    synth_eraser = PlateSynth(lambda a, c: None, seed=args.seed)
    paste_fn_2d, state_2d = make_2d_paste_fn(SEEDS_2D_DIR, seed=args.seed)
    synth_2d = PlateSynth(paste_fn_2d, seed=args.seed)

    manifest_items = []
    b_count = 0

    for _, img_p, objs, _ in donor_pool:
        if len(manifest_items) >= args.num_synth:
            break
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        h, w = im.shape[:2]

        # 检查 3D PnP + 擦除有效性
        erased = im.copy()
        armors_meta = []
        valid_3d = True
        for col_id, _, _, kpts_norm, cname in objs:
            kpts_px = kpts_norm * np.array([w, h], dtype=np.float64)
            diag = float(np.linalg.norm(kpts_px[2] - kpts_px[0]))
            if diag < 22.0:
                valid_3d = False
                break
            if cname in ("B1", "R1") or s3d.armor_aspect_ratio(kpts_px) > 3.0:
                valid_3d = False
                break
            pnp = s3d.solve_armor_pnp(kpts_px, w, h)
            if pnp is None:
                valid_3d = False
                break
            res = s3d.erase_armor_with_platesynth(synth_eraser, erased, kpts_px)
            if res is None:
                valid_3d = False
                break
            erased, stats = res
            optical = s3d.estimate_optical_seeds(im, kpts_px, stats)
            armors_meta.append(
                {
                    "orig_class": cname,
                    "target_color": int(col_id),
                    "orig_kpts_px": kpts_px.tolist(),
                    "pnp": pnp,
                    "optical": optical,
                }
            )
        if not valid_3d or not armors_meta:
            continue

        # 用同一张 donor 图生成 Exp B (2D 正交贴图回填)
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        state_2d["target_luma"] = float(np.clip(np.percentile(gray, 95) * 0.55, 18.0, 120.0))
        res_2d, objs_2d = synth_2d.process(im)
        if not objs_2d:
            continue
        ulm_2d = [
            (int(o["type"]), 3, o["bbox"], np.array(o["keypoints"], dtype=np.float64).reshape(4, 2))
            for o in objs_2d
        ]
        cv2.imwrite(str(ds_b / "images/train" / f"bf2d_{img_p.stem}.jpg"), res_2d)
        (ds_b / "labels/train" / f"bf2d_{img_p.stem}.txt").write_text(format_ulm_lines(ulm_2d))
        b_count += 1

        bg_path = bg_dir / f"bg_{img_p.stem}.png"
        cv2.imwrite(str(bg_path), erased)
        manifest_items.append(
            {
                "id": img_p.stem,
                "orig_img": str(img_p),
                "erased_bg": str(bg_path),
                "width": w,
                "height": h,
                "armors": armors_meta,
            }
        )

    (bf3d_work / "seeds_manifest.json").write_text(
        json.dumps({"count": len(manifest_items), "items": manifest_items}, indent=2, ensure_ascii=False)
    )
    print(f"[prepare] Val=500 (150 B3/R3), BaseTrain=400 (20 B3/R3), 2D Backfill={b_count}, 3D Manifest={len(manifest_items)}")


def eval_real_b3r3(model, val_img_dir: Path, val_lbl_dir: Path) -> dict:
    tp, fp, fn = 0, 0, 0
    kpt_errs = []
    pck2, pck5 = 0, 0

    for lbl_p in sorted(val_lbl_dir.glob("*.txt")):
        lines = [l.strip().split() for l in lbl_p.read_text().splitlines() if l.strip()]
        gt_3 = []
        for p in lines:
            cid, vid = int(p[0]), int(p[1])
            if vid == 3:
                kpts = np.array(
                    [
                        [float(p[6]), float(p[7])],
                        [float(p[9]), float(p[10])],
                        [float(p[12]), float(p[13])],
                        [float(p[15]), float(p[16])],
                    ]
                )
                gt_3.append((cid, kpts))

        im = cv2.imread(str(val_img_dir / f"{lbl_p.stem}.jpg"))
        h, w = im.shape[:2]
        res = model.predict(im, imgsz=416, conf=0.25, iou=0.45, verbose=False)[0]

        preds_3 = []
        if res.boxes is not None and len(res.boxes) > 0:
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            kpts_xy = res.keypoints.xy.cpu().numpy()
            for ci, kxy in zip(cls_ids, kpts_xy):
                if ci == 3:
                    preds_3.append(kxy)

        matched_gt = set()
        for pkxy in preds_3:
            best_i, best_err = -1, 1e9
            for gi, (_, gk_norm) in enumerate(gt_3):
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
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "mean_kpt_err_px": float(np.mean(kpt_errs)) if kpt_errs else 999.0,
        "pck2": pck2 / max(tp, 1),
        "pck5": pck5 / max(tp, 1),
    }


def train_and_eval(args):
    # 1. 将 Blender 渲染好的 Exp C 图像执行光学退化与 Alpha 合成，写入 ds_real_plus_3d/train
    bf3d_work = EXP_ROOT / "bf3d_work"
    render_meta = json.loads((bf3d_work / "render_meta.json").read_text())
    ds_a = EXP_ROOT / "ds_real_only"
    ds_b = EXP_ROOT / "ds_real_plus_2d"
    ds_c = EXP_ROOT / "ds_real_plus_3d"
    rng = np.random.default_rng(args.seed)

    c_count = 0
    for item in render_meta["items"]:
        bg = cv2.imread(item["erased_bg"])
        if bg is None:
            continue
        comp = bg.copy()
        ulm_objs = []
        for armor in item["armors"]:
            fg_rgba = cv2.imread(armor["render_rgba"], cv2.IMREAD_UNCHANGED)
            if fg_rgba is None:
                continue
            comp = s3d.composite_single_frame(comp, fg_rgba, armor["optical"], armor["target_color"], rng)
            kpts = np.clip(np.array(armor["gt_kpts_norm"], dtype=np.float64).reshape(4, 2), 0.0, 1.0)
            ulm_objs.append((int(armor["target_color"]), 3, armor["gt_bbox_norm"], kpts))
        if not ulm_objs:
            continue
        out_stem = f"bf3d_{item['id']}"
        cv2.imwrite(str(ds_c / "images/train" / f"{out_stem}.jpg"), comp, [int(cv2.IMWRITE_JPEG_QUALITY), int(rng.integers(85, 96))])
        (ds_c / "labels/train" / f"{out_stem}.txt").write_text(format_ulm_lines(ulm_objs))
        c_count += 1
    print(f"[train] Composited {c_count} 3D physical backfill training images into {ds_c}")

    # 2. 依次训练 Exp A / B / C 并在同一真实 500 张 Val Set 上评测 (batch=1 规避混分辨率 stack)
    YOLO, DualPoseTrainer, DualPoseValidator = load_ultralytics_ulm()
    model_cfg = str(ROOT / "thirdparty/armor-ulm/ultralytics-ulm/cfg/models/26/yolo26ulm-armor-dual-pose.yaml")
    val_yaml = str(ds_a / "data.yaml")

    runs = [
        ("A_RealOnly_400", ds_a / "data.yaml"),
        ("B_Real400_Plus_2D_250", ds_b / "data.yaml"),
        ("C_Real400_Plus_3D_250", ds_c / "data.yaml"),
    ]
    summary = {}
    for run_name, ypath in runs:
        print(f"\n================ TRAINING {run_name} ================")
        trainer = DualPoseTrainer(
            overrides=dict(
                model=model_cfg,
                data=str(ypath),
                epochs=args.epochs,
                imgsz=416,
                batch=args.batch,
                cache="ram",
                optimizer="SGD",
                lr0=0.01,
                lrf=0.01,
                cos_lr=True,
                val=False,
                rect=False,
                device=0,
                workers=4,
                seed=args.seed,
                project=str(EXP_ROOT / "runs"),
                name=run_name,
                exist_ok=True,
                verbose=False,
                plots=False,
            )
        )
        trainer.train()

        ckpt = EXP_ROOT / "runs" / run_name / "weights" / "last.pt"
        val_runner = DualPoseValidator(
            args=dict(
                model=str(ckpt),
                data=val_yaml,
                imgsz=416,
                batch=1,
                rect=False,
                device=0,
                verbose=False,
                plots=False,
            )
        )
        val_stats = val_runner()
        eval_m = YOLO(str(ckpt))
        b3r3 = eval_real_b3r3(eval_m, ds_a / "images/val", ds_a / "labels/val")

        box_map50 = float(val_stats.get("metrics/mAP50(B)", 0.0))
        box_map = float(val_stats.get("metrics/mAP50-95(B)", 0.0))
        pose_map50 = float(val_stats.get("metrics/mAP50(P)", 0.0))
        pose_map = float(val_stats.get("metrics/mAP50-95(P)", 0.0))
        summary[run_name] = {
            "box_mAP50": box_map50,
            "box_mAP50_95": box_map,
            "pose_mAP50": pose_map50,
            "pose_mAP50_95": pose_map,
            "real_b3r3": b3r3,
        }
        print(
            f"[{run_name}] Box mAP50={box_map50:.4f} | Pose mAP50={pose_map50:.4f} | "
            f"Real B3/R3 F1={b3r3['f1']:.4f} (P={b3r3['precision']:.3f}, R={b3r3['recall']:.3f}) | "
            f"KptErr={b3r3['mean_kpt_err_px']:.2f}px (PCK@2={b3r3['pck2']*100:.1f}%, PCK@5={b3r3['pck5']*100:.1f}%)"
        )

    (EXP_ROOT / "benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n================ FINAL 3-WAY BENCHMARK COMPARISON ================")
    for rn, d in summary.items():
        b3 = d["real_b3r3"]
        print(
            f"{rn:26s} | Box mAP50={d['box_mAP50']:.4f} | Pose mAP50={d['pose_mAP50']:.4f} | "
            f"B3/R3 F1={b3['f1']:.4f} (P={b3['precision']:.3f} R={b3['recall']:.3f}) | "
            f"KptErr={b3['mean_kpt_err_px']:.2f}px | PCK@2={b3['pck2']*100:.1f}% | PCK@5={b3['pck5']*100:.1f}%"
        )


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--num-synth", type=int, default=250)
    p_prep.add_argument("--seed", type=int, default=42)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--epochs", type=int, default=120)
    p_tr.add_argument("--batch", type=int, default=16)
    p_tr.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    if args.cmd == "prepare":
        prepare(args)
    else:
        train_and_eval(args)


if __name__ == "__main__":
    main()
