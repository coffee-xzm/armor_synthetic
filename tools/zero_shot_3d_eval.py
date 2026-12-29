#!/usr/bin/env python3
"""Zero-shot 3D Physical DR 验证管线 (imgsz=640 收敛基座 + 零泄漏真实验证集)。

四组对照 (全部在完全相同的 1,000 张零泄漏真实 XJTLU 验证集: 500 真实 B3/R3 + 500 其他类上评测):
  1. ZS_0_RealOnly  : 3,500 真实图 (不含 B3/R3)                  -> Zero-shot 下限 (验证基座收敛且无泄漏)
  2. ZS_300_3D_DR   : 3,500 真实图 (不含 B3/R3) + 300 3D DR 合成  -> Zero-shot Scaling (m=300)
  3. ZS_1000_3D_DR  : 3,500 真实图 (不含 B3/R3) + 1,000 3D DR 合成 -> Zero-shot 主实验 (m=1000)
  4. Oracle_Real667 : 3,500 真实图 (不含 B3/R3) + 667 真实 B3/R3  -> 真实标注上限 (Oracle Upper Bound)

用法:
  1) 数据切分 + 1,000 张 3D 种子提取:
     python3 tools/zero_shot_3d_eval.py prepare --num-synth 1000 --off-prob 0.10
  2) Blender Cycles GPU 渲染 1,000 张 3D 物理 DR 装甲板:
     /home/coffee/blender-5.2.2-linux-x64/blender --background blender/armor_A_B1_red.blend \\
         --python tools/blender_render_3d_backfill.py -- \\
         --manifest tmp/zs_3d_eval/bf3d_work/seeds_manifest.json --samples 20 --seed 42
  3) 相机 ISP 合成 + 写入训练集:
     python3 tools/zero_shot_3d_eval.py composite --seed 42
  4) 训练与评测 (imgsz=640):
     python3 tools/zero_shot_3d_eval.py train --epochs 80 --batch 16
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "thirdparty" / "ArmorDatasetConverter"))
sys.path.insert(0, str(ROOT / "tools"))

from armor import PlateSynth  # noqa: E402
import synth_3d_backfill as s3d  # noqa: E402

EXP_ROOT = ROOT / "tmp/zs_3d_eval"
XJTLU_DIR = ROOT / "data/xjtlu_2023/XJTLU_2023_Keypoints_ALL"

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


def parse_xjtlu_all(lbl_path: Path, classes: list[str]):
    """解析 XJTLU 标签，返回全部对象 (供体筛选) 及 ULM 兼容对象。"""
    all_objs = []
    ulm_objs = []
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 13:
            continue
        cname = classes[int(parts[0])]
        kpts = np.clip(np.array([float(x) for x in parts[5:13]], dtype=np.float64).reshape(4, 2), 0.0, 1.0)
        kpts = s3d.canonicalize_armor_kpts(kpts)
        x0, y0 = kpts.min(axis=0)
        x1, y1 = kpts.max(axis=0)
        if x1 <= x0 or y1 <= y0:
            continue
        bbox = [(x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0]
        all_objs.append((cname, bbox, kpts))
        if cname in XJTLU_TO_ULM:
            col_id, veh_id = XJTLU_TO_ULM[cname]
            ulm_objs.append((col_id, veh_id, bbox, kpts, cname))
    return all_objs, ulm_objs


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
        "flip_idx": [3, 2, 1, 0],
        "names": names,
        "vehicle_names": veh_names,
    }
    yp = ds_dir / "data.yaml"
    yp.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return yp


def link_real_items(ds_dir: Path, split: str, items: list):
    img_dir = ds_dir / "images" / split
    lbl_dir = ds_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for _, img_p, ulm_objs in items:
        dst_img = img_dir / img_p.name
        if not dst_img.exists():
            os.link(img_p, dst_img)
        (lbl_dir / f"{img_p.stem}.txt").write_text(
            format_ulm_lines([(c, v, b, k) for c, v, b, k, _ in ulm_objs])
        )


def prepare(args):
    exp_root = Path(args.exp_root).resolve()
    if exp_root.exists():
        shutil.rmtree(exp_root)
    exp_root.mkdir(parents=True, exist_ok=True)

    classes = (XJTLU_DIR / "classes.txt").read_text().splitlines()

    items_3 = []          # 含 B3/R3 (用于 Oracle 训练池 + Val B3/R3)
    items_other_ulm = []  # 不含 B3/R3 且含 ULM 合法目标 (用于 Base Train + Val Other)
    small_donor_all = []  # 不含 B3/R3 且不含 B1/R1 的小装甲板供体 (含 B5/R5 等)

    for lbl_p in (XJTLU_DIR / "labels").glob("*.txt"):
        img_p = XJTLU_DIR / "images" / f"{lbl_p.stem}.jpg"
        if not img_p.exists():
            continue
        all_objs, ulm_objs = parse_xjtlu_all(lbl_p, classes)
        if not all_objs:
            continue
        cnames = {c for c, _, _ in all_objs}
        num_id = int(lbl_p.stem) if lbl_p.stem.isdigit() else 0

        if "B3" in cnames or "R3" in cnames:
            if ulm_objs:
                items_3.append((num_id, img_p, ulm_objs))
        else:
            if ulm_objs:
                items_other_ulm.append((num_id, img_p, ulm_objs))
            if "B1" not in cnames and "R1" not in cnames:
                small_donor_all.append((num_id, img_p, all_objs, bool(ulm_objs)))

    # 按帧号排序后前后切分，防止相邻视频帧跨 train/val 泄漏
    items_3.sort(key=lambda x: x[0])
    items_other_ulm.sort(key=lambda x: x[0])

    val_3 = items_3[-args.val_3 :]
    train_3_oracle = items_3[: -args.val_3]

    val_other = items_other_ulm[-args.val_other :]
    train_other_pool = items_other_ulm[: -args.val_other]

    rng = random.Random(args.seed)
    rng.shuffle(train_other_pool)
    base_train = train_other_pool[: args.base_train]

    val_items = val_3 + val_other
    val_ids = {img_p.stem for _, img_p, _ in val_items}

    # 供体池：严格排除所有 val 帧；优先使用 B5/R5-only 帧 + 其余非 val 小装甲板帧
    donors_b5r5 = [x for x in small_donor_all if x[1].stem not in val_ids and not x[3]]
    donors_other = [x for x in small_donor_all if x[1].stem not in val_ids and x[3]]
    rng.shuffle(donors_b5r5)
    rng.shuffle(donors_other)
    donor_pool = donors_b5r5 + donors_other

    # 创建 4 组数据集目录并链接真实数据
    ds_dirs = {
        "zs_0": exp_root / "ds_zs_0_real_only",
        "zs_300": exp_root / "ds_zs_300_3d_dr",
        "zs_1000": exp_root / "ds_zs_1000_3d_dr",
        "oracle": exp_root / "ds_oracle_real667",
    }
    for name, ds in ds_dirs.items():
        link_real_items(ds, "val", val_items)
        link_real_items(ds, "train", base_train)
        if name == "oracle":
            link_real_items(ds, "train", train_3_oracle)
        write_data_yaml(ds)

    # 提取 1,000 张 3D 物理种子并擦除原装甲板
    bf3d_work = exp_root / "bf3d_work"
    bg_dir = bf3d_work / "erased_bg"
    bg_dir.mkdir(parents=True, exist_ok=True)
    synth_eraser = PlateSynth(lambda a, c: None, seed=args.seed)

    manifest_items = []
    color_counts = {0: 0, 1: 0, 2: 0}

    for _, img_p, all_objs, _ in donor_pool:
        if len(manifest_items) >= args.num_synth:
            break
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        h, w = im.shape[:2]

        erased = im.copy()
        armors_meta = []
        valid = True
        for cname, _, kpts_norm in all_objs:
            kpts_px = kpts_norm * np.array([w, h], dtype=np.float64)
            diag = float(np.linalg.norm(kpts_px[2] - kpts_px[0]))
            if diag < 22.0:
                valid = False
                break
            pnp = s3d.solve_armor_pnp(kpts_px, w, h)
            if pnp is None:
                valid = False
                break
            res = s3d.erase_armor_with_platesynth(synth_eraser, erased, kpts_px)
            if res is None:
                valid = False
                break
            erased, stats = res
            optical = s3d.estimate_optical_seeds(im, kpts_px, stats)
            if rng.random() < args.off_prob:
                target_color = 2  # gray (off)
            else:
                target_color = 0 if cname.startswith("R") else 1
            armors_meta.append(
                {
                    "orig_class": cname,
                    "target_color": target_color,
                    "orig_kpts_px": kpts_px.tolist(),
                    "pnp": pnp,
                    "optical": optical,
                }
            )
        if not valid or not armors_meta:
            continue

        bg_path = bg_dir / f"bg_{img_p.stem}.png"
        cv2.imwrite(str(bg_path), erased)
        for a in armors_meta:
            color_counts[a["target_color"]] += 1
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
    split_info = {
        "val_total": len(val_items),
        "val_3": len(val_3),
        "val_other": len(val_other),
        "base_train_no3": len(base_train),
        "oracle_real_3": len(train_3_oracle),
        "synth_3d_prepared": len(manifest_items),
        "synth_armor_color_counts": {"red": color_counts[0], "blue": color_counts[1], "gray_off": color_counts[2]},
    }
    (exp_root / "split_info.json").write_text(json.dumps(split_info, indent=2, ensure_ascii=False))
    print("[prepare] Done:", json.dumps(split_info, ensure_ascii=False))


def composite(args):
    exp_root = Path(args.exp_root).resolve()
    bf3d_work = exp_root / "bf3d_work"
    render_meta = json.loads((bf3d_work / "render_meta.json").read_text())

    ds_300 = exp_root / "ds_zs_300_3d_dr"
    ds_1000 = exp_root / "ds_zs_1000_3d_dr"
    synth_dir = bf3d_work / "composited_all"
    synth_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    count = 0
    for idx, item in enumerate(render_meta["items"]):
        bg = cv2.imread(item["erased_bg"])
        if bg is None:
            continue
        comp = bg.copy()
        ulm_objs = []
        for armor in item["armors"]:
            fg_rgba = cv2.imread(armor["render_rgba"], cv2.IMREAD_UNCHANGED)
            if fg_rgba is None:
                continue
            comp = s3d.composite_single_frame(
                comp,
                fg_rgba,
                armor["optical"],
                armor["target_color"],
                rng,
                gt_kpts_norm=armor.get("gt_kpts_norm"),
            )
            kpts = np.clip(np.array(armor["gt_kpts_norm"], dtype=np.float64), 0.0, 1.0)
            ulm_objs.append((int(armor["target_color"]), 3, armor["gt_bbox_norm"], kpts))

        if not ulm_objs:
            continue

        out_stem = f"bf3d_{item['id']}"
        img_out = synth_dir / f"{out_stem}.jpg"
        cv2.imwrite(str(img_out), comp, [int(cv2.IMWRITE_JPEG_QUALITY), int(rng.integers(85, 96))])
        lbl_txt = format_ulm_lines(ulm_objs)

        # 全部写入 ds_1000
        dst_1000 = ds_1000 / "images/train" / f"{out_stem}.jpg"
        if not dst_1000.exists():
            os.link(img_out, dst_1000)
        (ds_1000 / "labels/train" / f"{out_stem}.txt").write_text(lbl_txt)

        # 前 300 张写入 ds_300
        if count < 300:
            dst_300 = ds_300 / "images/train" / f"{out_stem}.jpg"
            if not dst_300.exists():
                os.link(img_out, dst_300)
            (ds_300 / "labels/train" / f"{out_stem}.txt").write_text(lbl_txt)

        count += 1
        if count % 200 == 0:
            print(f"[composite] Progress {count}/{len(render_meta['items'])}")

    print(f"[composite] Done! Composited {count} 3D DR images -> ds_zs_300 (300) & ds_zs_1000 ({count})")


def eval_real_b3r3(model, val_img_dir: Path, val_lbl_dir: Path, imgsz: int = 640) -> dict:
    tp, fp, fn = 0, 0, 0
    kpt_errs, kpt_nmes = [], []
    canon_errs, canon_nmes = [], []
    pck2, pck5 = 0, 0
    canon_pck2, canon_pck5 = 0, 0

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
        if im is None:
            continue
        h, w = im.shape[:2]
        res = model.predict(im, imgsz=imgsz, conf=0.25, iou=0.45, verbose=False)[0]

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
                gk_px = s3d.canonicalize_armor_kpts(gk_norm * np.array([w, h]))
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
                gk_raw_px = gt_3[best_i][1] * np.array([w, h])
                gk_c = s3d.canonicalize_armor_kpts(gk_raw_px)
                pk_c = s3d.canonicalize_armor_kpts(pkxy)
                diag_g = max(float(np.linalg.norm(gk_c[2] - gk_c[0])), 1e-6)
                err_raw = float(np.linalg.norm(pkxy - gk_raw_px, axis=1).mean())
                err_c = float(np.linalg.norm(pk_c - gk_c, axis=1).mean())
                kpt_errs.append(err_raw)
                kpt_nmes.append(err_raw / diag_g)
                canon_errs.append(err_c)
                canon_nmes.append(err_c / diag_g)
                if err_raw <= 2.0:
                    pck2 += 1
                if err_raw <= 5.0:
                    pck5 += 1
                if err_c <= 2.0:
                    canon_pck2 += 1
                if err_c <= 5.0:
                    canon_pck5 += 1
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
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mean_kpt_err_px": round(float(np.mean(kpt_errs)), 2) if kpt_errs else 999.0,
        "median_kpt_err_px": round(float(np.median(kpt_errs)), 2) if kpt_errs else 999.0,
        "pck2": round(pck2 / max(tp, 1), 4),
        "pck5": round(pck5 / max(tp, 1), 4),
        "nme_mean_pct": round(float(np.mean(kpt_nmes) * 100), 2) if kpt_nmes else 999.0,
        "nme_median_pct": round(float(np.median(kpt_nmes) * 100), 2) if kpt_nmes else 999.0,
        "canon_mean_kpt_err_px": round(float(np.mean(canon_errs)), 2) if canon_errs else 999.0,
        "canon_median_kpt_err_px": round(float(np.median(canon_errs)), 2) if canon_errs else 999.0,
        "canon_pck2": round(canon_pck2 / max(tp, 1), 4),
        "canon_pck5": round(canon_pck5 / max(tp, 1), 4),
        "canon_nme_mean_pct": round(float(np.mean(canon_nmes) * 100), 2) if canon_nmes else 999.0,
        "canon_nme_median_pct": round(float(np.median(canon_nmes) * 100), 2) if canon_nmes else 999.0,
    }


def train_and_eval(args):
    exp_root = Path(args.exp_root).resolve()
    YOLO, DualPoseTrainer, DualPoseValidator = load_ultralytics_ulm()
    model_cfg = str(Path(args.model).resolve()) if Path(args.model).exists() else str(ROOT / args.model)

    ds_map = {
        "PureSynth_1000": exp_root / "ds_pure_synth_1000",
        "ZS_0_RealOnly": exp_root / "ds_zs_0_real_only",
        "ZS_300_3D_DR": exp_root / "ds_zs_300_3d_dr",
        "ZS_1000_3D_DR": exp_root / "ds_zs_1000_3d_dr",
        "Oracle_Real667": exp_root / "ds_oracle_real667",
    }
    val_ds = ds_map["ZS_0_RealOnly"]
    val_yaml = str(val_ds / "data.yaml")

    selected = [x.strip() for x in args.arms.split(",") if x.strip()]
    summary_path = exp_root / "zero_shot_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    for run_name in selected:
        ds = ds_map[run_name]
        ypath = ds / "data.yaml"
        t0 = time.time()
        print(f"\n================ TRAINING {run_name} (imgsz={args.imgsz}, epochs={args.epochs}) ================", flush=True)
        trainer = DualPoseTrainer(
            overrides=dict(
                model=model_cfg,
                data=str(ypath),
                epochs=args.epochs,
                imgsz=args.imgsz,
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
                project=str(exp_root / "runs"),
                name=run_name,
                exist_ok=True,
                verbose=False,
                plots=False,
            )
        )
        trainer.train()

        ckpt = exp_root / "runs" / run_name / "weights" / "last.pt"
        val_runner = DualPoseValidator(
            args=dict(
                model=str(ckpt),
                data=val_yaml,
                imgsz=args.imgsz,
                batch=1,
                rect=False,
                device=0,
                verbose=False,
                plots=False,
            )
        )
        val_stats = val_runner()
        eval_m = YOLO(str(ckpt))
        b3r3 = eval_real_b3r3(eval_m, val_ds / "images/val", val_ds / "labels/val", imgsz=args.imgsz)

        elapsed_min = round((time.time() - t0) / 60.0, 2)
        summary[run_name] = {
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "train_min": elapsed_min,
            "box_mAP50": round(float(val_stats.get("metrics/mAP50(B)", 0.0)), 4),
            "box_mAP50_95": round(float(val_stats.get("metrics/mAP50-95(B)", 0.0)), 4),
            "pose_mAP50": round(float(val_stats.get("metrics/mAP50(P)", 0.0)), 4),
            "pose_mAP50_95": round(float(val_stats.get("metrics/mAP50-95(P)", 0.0)), 4),
            "real_b3r3": b3r3,
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(
            f"[{run_name}] ({elapsed_min}m) Box mAP50={summary[run_name]['box_mAP50']:.4f} | "
            f"Pose mAP50={summary[run_name]['pose_mAP50']:.4f} | Pose mAP50-95={summary[run_name]['pose_mAP50_95']:.4f} | "
            f"Real B3/R3 F1={b3r3['f1']:.4f} (P={b3r3['precision']:.3f}, R={b3r3['recall']:.3f}) | "
            f"KptErr={b3r3['mean_kpt_err_px']:.2f}px (PCK@2={b3r3['pck2']*100:.1f}%, PCK@5={b3r3['pck5']*100:.1f}%)",
            flush=True,
        )
        import gc, torch
        del trainer, val_runner, eval_m
        gc.collect()
        torch.cuda.empty_cache()

    print("\n================ ZERO-SHOT 3D DR SUMMARY ================")
    for rn, d in summary.items():
        b3 = d["real_b3r3"]
        print(
            f"{rn:18s} | Box50={d['box_mAP50']:.4f} | Pose50={d['pose_mAP50']:.4f} | "
            f"B3/R3 F1={b3['f1']:.4f} (P={b3['precision']:.3f} R={b3['recall']:.3f}) | "
            f"KptErr={b3['mean_kpt_err_px']:.2f}px | PCK@2={b3['pck2']*100:.1f}% | PCK@5={b3['pck5']*100:.1f}%"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-root", type=str, default=str(EXP_ROOT))
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--num-synth", type=int, default=1000)
    p_prep.add_argument("--base-train", type=int, default=3500)
    p_prep.add_argument("--val-3", type=int, default=500)
    p_prep.add_argument("--val-other", type=int, default=500)
    p_prep.add_argument("--off-prob", type=float, default=0.10)
    p_prep.add_argument("--seed", type=int, default=42)

    p_comp = sub.add_parser("composite")
    p_comp.add_argument("--seed", type=int, default=42)

    p_tr = sub.add_parser("train")
    p_tr.add_argument(
        "--model",
        type=str,
        default="thirdparty/armor-ulm/ultralytics-ulm/cfg/models/26/yolo26n-armor-dual-pose.yaml",
    )
    p_tr.add_argument("--epochs", type=int, default=80)
    p_tr.add_argument("--imgsz", type=int, default=640)
    p_tr.add_argument("--batch", type=int, default=16)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument(
        "--arms",
        type=str,
        default="ZS_0_RealOnly,ZS_300_3D_DR,ZS_1000_3D_DR,Oracle_Real667",
    )

    args = p.parse_args()
    if args.cmd == "prepare":
        prepare(args)
    elif args.cmd == "composite":
        composite(args)
    else:
        train_and_eval(args)


if __name__ == "__main__":
    main()
