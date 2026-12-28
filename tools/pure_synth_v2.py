#!/usr/bin/env python3
"""Full-Synth v2: 主动 3D 位姿/尺度随机化 + 多数字小装甲板全合成 Zero-shot 管线。

相比 v1 (PureSynth_1000) 的三项核心升级:
  1. Track A (500 帧): 按 |yaw| 与 diag_px 分层抽样的原位 3D 回填 + 受控 3D 位姿扰动 (Δyaw±12°, Δpitch±8°, Δroll±10°)
  2. Track B (1,000 帧, 每帧 1-3 块): 自由位姿 3D 渲染 (主动覆盖 |yaw| 0-68° 大侧角与 z 3.6-6.8m 远距小目标)
  3. 多数字小装甲板贴纸 (0=哨兵, 2=工程, 3=步兵3, 4=步兵4, 5=前哨站, 6=基地小), 消除跨类误检

用法:
  1) 生成 1,500 张全合成 manifest (0 真实验证集泄漏):
     python3 tools/pure_synth_v2.py prepare --n-backfill 500 --n-free 1000 --seed 42
  2) Blender Cycles OPTIX GPU 渲染:
     /home/coffee/blender-5.2.2-linux-x64/blender --background blender/armor_A_B1_red.blend \
       --python tools/blender_render_3d_backfill.py -- \
       --manifest tmp/zs_3d_eval_v2/bf3d_work/seeds_manifest.json --samples 16 --seed 42
  3) Camera ISP 合成 + 构建 100% 全合成数据集 + 预览图:
     python3 tools/pure_synth_v2.py composite --seed 42
  4) 训练 yolo26n-armor-dual-pose 并在同一 1,000 张零泄漏真实验证集上分桶评测:
     python3 tools/pure_synth_v2.py train --epochs 100 --imgsz 640 --batch 16 --seed 42
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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
import zero_shot_3d_eval as zse  # noqa: E402

EXP_V1 = ROOT / "tmp/zs_3d_eval"
EXP_V2 = ROOT / "tmp/zs_3d_eval_v2"
XJTLU_DIR = ROOT / "data/xjtlu_2023/XJTLU_2023_Keypoints_ALL"

SMALL_OBJ_PTS = np.array(
    [
        [-s3d.DIFFUSER_W / 2.0, -s3d.DIFFUSER_H / 2.0, 0.0],
        [-s3d.DIFFUSER_W / 2.0, +s3d.DIFFUSER_H / 2.0, 0.0],
        [+s3d.DIFFUSER_W / 2.0, +s3d.DIFFUSER_H / 2.0, 0.0],
        [+s3d.DIFFUSER_W / 2.0, -s3d.DIFFUSER_H / 2.0, 0.0],
    ],
    dtype=np.float64,
)


def euler_to_rot_cv(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """生成 OpenCV 相机系下的装甲板旋转矩阵 R (列2指向装甲板背面+Z, 列0向右+X, 列1向下+Y)。"""
    # yaw: 绕相机 Y 轴 (下) 旋转; pitch: 绕相机 X 轴 (右) 旋转; roll: 绕相机 Z 轴 (前) 旋转
    y = math.radians(yaw_deg)
    p = math.radians(pitch_deg)
    r = math.radians(roll_deg)
    Ry = np.array([[math.cos(y), 0.0, math.sin(y)], [0.0, 1.0, 0.0], [-math.sin(y), 0.0, math.cos(y)]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(p), -math.sin(p)], [0.0, math.sin(p), math.cos(p)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0.0], [math.sin(r), math.cos(r), 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def project_small_armor(R: np.ndarray, t: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    rvec, _ = cv2.Rodrigues(R)
    pts, _ = cv2.projectPoints(SMALL_OBJ_PTS, rvec, t.reshape(3, 1), K, None)
    return pts.reshape(4, 2)


def solve_armor_pnp_relaxed(kpts_px: np.ndarray, img_w: int, img_h: int) -> dict | None:
    """放宽远距与大侧角阈值的 PnP 求解，用于 Track A 供体提取。"""
    fx, fy, cx, cy = s3d.estimate_camera_intrinsics(img_w, img_h)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    img_pts = kpts_px.astype(np.float64).reshape(4, 2)
    ok, rvec, tvec = cv2.solvePnP(SMALL_OBJ_PTS, img_pts, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3)
    if t[2] < 0.25 or t[2] > 14.0 or R[2, 2] <= 0.10:
        return None
    proj, _ = cv2.projectPoints(SMALL_OBJ_PTS, rvec, tvec, K, None)
    reproj_err = float(np.linalg.norm(proj.reshape(4, 2) - img_pts, axis=1).mean())
    if reproj_err > 7.5:
        return None
    return {
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "R": R.tolist(),
        "t": t.tolist(),
        "reproj_err": round(reproj_err, 3),
    }


def sample_vehicle_and_color(rng: random.Random, off_prob: float) -> tuple[int, int]:
    """40% 类别 3, 60% 均匀分布于其余 5 个小装甲板类 (0, 2, 4, 5, 6); 颜色 45%红/45%蓝/10%灰。"""
    if rng.random() < 0.40:
        veh = 3
    else:
        veh = rng.choice([0, 2, 4, 5, 6])
    r = rng.random()
    if r < off_prob:
        col = 2
    elif r < off_prob + (1.0 - off_prob) * 0.5:
        col = 0
    else:
        col = 1
    return veh, col


def bboxes_overlap(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float], pad: float = 8.0) -> bool:
    return not (
        b1[2] + pad < b2[0]
        or b2[2] + pad < b1[0]
        or b1[3] + pad < b2[1]
        or b2[3] + pad < b1[1]
    )


def prepare(args):
    exp_v2 = Path(args.exp_root).resolve()
    bf3d_work = exp_v2 / "bf3d_work"
    bg_dir = bf3d_work / "erased_bg"
    bg_dir.mkdir(parents=True, exist_ok=True)

    # 严格排除 v1 的 1,000 张零泄漏验证集，确保零泄漏
    v1_val_dir = EXP_V1 / "ds_pure_synth_1000/images/val"
    val_stems = {p.stem for p in v1_val_dir.glob("*.jpg")}
    assert len(val_stems) == 1000, f"Expected 1000 val images in {v1_val_dir}, found {len(val_stems)}"

    classes = (XJTLU_DIR / "classes.txt").read_text().strip().splitlines()
    rng = random.Random(args.seed)
    synth = PlateSynth(lambda *a, **k: None)

    # 收集所有非验证集帧 (供 Track A 与 Track B 使用)
    non_val_items = []
    for img_p in sorted((XJTLU_DIR / "images").glob("*.jpg"), key=lambda p: int(p.stem) if p.stem.isdigit() else 999999):
        if img_p.stem in val_stems:
            continue
        lbl_p = XJTLU_DIR / "labels" / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        all_objs, _ = zse.parse_xjtlu_all(lbl_p, classes)
        if not all_objs:
            continue
        non_val_items.append((img_p, all_objs))

    print(f"[prepare_v2] Non-val pool: {len(non_val_items)} images (val excluded: {len(val_stems)})")

    # ---------------- Track A: 分层抽样 + 3D 位姿微扰原位回填 ----------------
    # 扫描小装甲板供体并按 |yaw| 与 diag_px 分桶
    donor_buckets: dict[str, list] = {
        "yaw_0_15": [],
        "yaw_15_30": [],
        "yaw_30_45": [],
        "yaw_45_plus": [],
        "small_diag": [],
    }
    rng.shuffle(non_val_items)

    # 扫描小装甲板供体（n_backfill 很小时仅扫前部用于快速预览，大批量时扫全量非验证集池）
    if args.max_scan > 0:
        scan_limit = min(args.max_scan, len(non_val_items))
    elif args.n_backfill <= 50:
        scan_limit = min(max(200, args.n_backfill * 12), len(non_val_items))
    else:
        scan_limit = len(non_val_items)

    for img_p, all_objs in non_val_items[:scan_limit]:
        if any(c in ("B1", "R1") for c, _, _ in all_objs):
            continue
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        h, w = im.shape[:2]
        pnp_list = []
        ok_all = True
        max_yaw = 0.0
        min_diag = 1e9
        for cname, _, k_norm in all_objs:
            k_px = k_norm * np.array([w, h], dtype=np.float64)
            diag = float(np.linalg.norm(k_px[2] - k_px[0]))
            if diag < 14.0:
                ok_all = False
                break
            pnp = solve_armor_pnp_relaxed(k_px, w, h)
            if pnp is None:
                ok_all = False
                break
            n = -np.array(pnp["R"])[:, 2]
            ay = abs(math.degrees(math.atan2(n[0], max(1e-6, -n[2]))))
            max_yaw = max(max_yaw, ay)
            min_diag = min(min_diag, diag)
            pnp_list.append((cname, k_px, pnp))
        if not ok_all or not pnp_list:
            continue

        entry = (img_p, all_objs, pnp_list, w, h)
        if min_diag < 36.0:
            donor_buckets["small_diag"].append(entry)
        if max_yaw < 15.0:
            donor_buckets["yaw_0_15"].append(entry)
        elif max_yaw < 30.0:
            donor_buckets["yaw_15_30"].append(entry)
        elif max_yaw < 45.0:
            donor_buckets["yaw_30_45"].append(entry)
        else:
            donor_buckets["yaw_45_plus"].append(entry)

    print(
        "[prepare_v2] Donor buckets:",
        {k: len(v) for k, v in donor_buckets.items()},
    )

    # 按目标配额均衡抽取 Track A (优先补齐小目标与大侧角)
    n_bf = args.n_backfill
    quotas = [
        ("small_diag", int(n_bf * 0.30)),
        ("yaw_45_plus", int(n_bf * 0.22)),
        ("yaw_30_45", int(n_bf * 0.22)),
        ("yaw_15_30", int(n_bf * 0.16)),
        ("yaw_0_15", n_bf),  # 补足剩余
    ]
    selected_bf = []
    used_stems = set()
    for bname, q in quotas:
        pool = donor_buckets[bname]
        rng.shuffle(pool)
        taken = 0
        for entry in pool:
            if len(selected_bf) >= n_bf or taken >= q:
                break
            if entry[0].stem in used_stems:
                continue
            used_stems.add(entry[0].stem)
            selected_bf.append(entry)
            taken += 1

    # 若配额后仍未满 n_bf，从全部桶中补齐剩余唯一帧
    if len(selected_bf) < n_bf:
        for bname in ("small_diag", "yaw_45_plus", "yaw_30_45", "yaw_15_30", "yaw_0_15"):
            for entry in donor_buckets[bname]:
                if len(selected_bf) >= n_bf:
                    break
                if entry[0].stem in used_stems:
                    continue
                used_stems.add(entry[0].stem)
                selected_bf.append(entry)

    manifest_items = []
    stats_veh = {k: 0 for k in (0, 2, 3, 4, 5, 6)}
    stats_col = {0: 0, 1: 0, 2: 0}
    stats_yaw = []
    stats_diag = []

    # 写 Track A (带受控 3D 位姿微扰)
    for img_p, all_objs, pnp_list, w, h in selected_bf:
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        erased = im.copy()
        armors_meta = []
        for cname, k_px, pnp in pnp_list:
            try:
                res = s3d.erase_armor_with_platesynth(synth, erased, k_px, is_large=False)
            except Exception:
                res = None
            if res is None:
                continue
            erased, stats = res
            if not np.isfinite(stats["mean"]).all():
                continue
            optical = s3d.estimate_optical_seeds(im, k_px, stats)

            # 受控 3D 位姿微扰: Δyaw ±12°, Δpitch ±8°, Δroll ±10°, z * [0.88, 1.12]
            R0 = np.array(pnp["R"], dtype=np.float64)
            t0 = np.array(pnp["t"], dtype=np.float64)
            dR = euler_to_rot_cv(
                rng.uniform(-12.0, 12.0),
                rng.uniform(-8.0, 8.0),
                rng.uniform(-10.0, 10.0),
            )
            R_new = R0 @ dR
            z_scale = rng.uniform(0.88, 1.12)
            t_new = t0 * z_scale
            # 确保扰动后正面仍朝相机且 4 角点在画面内
            proj = project_small_armor(R_new, t_new, pnp["fx"], pnp["fy"], pnp["cx"], pnp["cy"])
            if (
                R_new[2, 2] > 0.12
                and np.all(proj[:, 0] >= 4)
                and np.all(proj[:, 0] <= w - 5)
                and np.all(proj[:, 1] >= 4)
                and np.all(proj[:, 1] <= h - 5)
                and float(np.linalg.norm(proj[2] - proj[0])) >= 13.0
            ):
                pnp_use = dict(pnp)
                pnp_use["R"] = R_new.tolist()
                pnp_use["t"] = t_new.tolist()
                k_use = proj
            else:
                pnp_use = pnp
                k_use = k_px

            tveh, tcol = sample_vehicle_and_color(rng, args.off_prob)
            stats_veh[tveh] += 1
            stats_col[tcol] += 1
            n = -np.array(pnp_use["R"])[:, 2]
            stats_yaw.append(abs(math.degrees(math.atan2(n[0], max(1e-6, -n[2])))))
            stats_diag.append(float(np.linalg.norm(k_use[2] - k_use[0])))

            armors_meta.append(
                {
                    "track": "backfill_jitter",
                    "orig_class": cname,
                    "target_vehicle": tveh,
                    "target_color": tcol,
                    "orig_kpts_px": k_use.tolist(),
                    "pnp": pnp_use,
                    "optical": optical,
                }
            )

        item_id = f"bf_{img_p.stem}"
        bg_path = bg_dir / f"bg_{item_id}.png"
        cv2.imwrite(str(bg_path), erased)
        manifest_items.append(
            {
                "id": item_id,
                "track": "backfill_jitter",
                "orig_img": str(img_p),
                "erased_bg": str(bg_path),
                "width": w,
                "height": h,
                "armors": armors_meta,
            }
        )

    # ---------------- Track B: 自由位姿多目标 3D 合成 (打破正对与近距偏置) ----------------
    bg_candidates = [x for x in non_val_items if x[0].stem not in used_stems]
    rng.shuffle(bg_candidates)

    n_free_done = 0
    for img_p, all_objs in bg_candidates:
        if n_free_done >= args.n_free:
            break
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        h, w = im.shape[:2]
        erased = im.copy()
        ok_bg = True
        for cname, _, k_norm in all_objs:
            k_px = k_norm * np.array([w, h], dtype=np.float64)
            try:
                res = s3d.erase_armor_with_platesynth(synth, erased, k_px, is_large=cname in ("B1", "R1"))
            except Exception:
                ok_bg = False
                break
            if res is None:
                ok_bg = False
                break
            erased, _ = res
        if not ok_bg:
            continue

        fx = fy = float(max(w, h)) * rng.uniform(1.00, 1.32)
        cx, cy = w * 0.5, h * 0.5
        n_armors = rng.choices([1, 2, 3], weights=[0.42, 0.40, 0.18])[0]

        placed_boxes = []
        armors_meta = []
        for _ in range(n_armors):
            for _attempt in range(25):
                # 主动采样宽范围 |yaw| (重点补齐 30°-68° 大侧角)
                u_y = rng.random()
                if u_y < 0.22:
                    ay = rng.uniform(0.0, 15.0)
                elif u_y < 0.48:
                    ay = rng.uniform(15.0, 30.0)
                elif u_y < 0.76:
                    ay = rng.uniform(30.0, 48.0)
                else:
                    ay = rng.uniform(48.0, 68.0)
                yaw = ay * rng.choice([-1.0, 1.0])
                pitch = rng.uniform(-16.0, 24.0)
                roll = rng.uniform(-12.0, 12.0) if rng.random() < 0.80 else rng.uniform(-28.0, 28.0)

                # 主动采样距离 z (重点补齐 3.6-6.8m 远距小目标)
                u_z = rng.random()
                if u_z < 0.40:
                    z = rng.uniform(3.6, 6.8)
                elif u_z < 0.75:
                    z = rng.uniform(1.7, 3.6)
                else:
                    z = rng.uniform(0.85, 1.7)

                # 画面内随机落点
                u_px = rng.uniform(w * 0.10, w * 0.90)
                v_px = rng.uniform(h * 0.12, h * 0.88)
                tx = (u_px - cx) * z / fx
                ty = (v_px - cy) * z / fy
                t_vec = np.array([tx, ty, z], dtype=np.float64)
                R_mat = euler_to_rot_cv(yaw, pitch, roll)
                if R_mat[2, 2] <= 0.12:
                    continue

                proj = project_small_armor(R_mat, t_vec, fx, fy, cx, cy)
                if (
                    np.any(proj[:, 0] < 6)
                    or np.any(proj[:, 0] > w - 7)
                    or np.any(proj[:, 1] < 6)
                    or np.any(proj[:, 1] > h - 7)
                ):
                    continue
                diag = float(np.linalg.norm(proj[2] - proj[0]))
                if diag < 14.0 or diag > min(w, h) * 0.55:
                    continue
                box = (
                    float(proj[:, 0].min()),
                    float(proj[:, 1].min()),
                    float(proj[:, 0].max()),
                    float(proj[:, 1].max()),
                )
                if any(bboxes_overlap(box, pb, pad=12.0) for pb in placed_boxes):
                    continue

                placed_boxes.append(box)
                # 直接从目标落点周围裁剪局部背景统计估算光学种子 (快速且无奇异矩阵风险)
                x0 = max(0, int(box[0]) - 6)
                y0 = max(0, int(box[1]) - 6)
                x1 = min(w, int(box[2]) + 6)
                y1 = min(h, int(box[3]) + 6)
                patch = erased[y0:y1, x0:x1]
                if patch.size < 12:
                    placed_boxes.pop()
                    continue
                patch_stats = {
                    "mean": patch.reshape(-1, 3).mean(axis=0).astype(np.float64),
                    "var": patch.reshape(-1, 3).var(axis=0).astype(np.float64),
                }
                optical = s3d.estimate_optical_seeds(erased, proj, patch_stats)
                tveh, tcol = sample_vehicle_and_color(rng, args.off_prob)
                stats_veh[tveh] += 1
                stats_col[tcol] += 1
                n = -R_mat[:, 2]
                stats_yaw.append(abs(math.degrees(math.atan2(n[0], max(1e-6, -n[2])))))
                stats_diag.append(diag)

                armors_meta.append(
                    {
                        "track": "free_pose",
                        "orig_class": "FREE",
                        "target_vehicle": tveh,
                        "target_color": tcol,
                        "orig_kpts_px": proj.tolist(),
                        "pnp": {
                            "fx": fx,
                            "fy": fy,
                            "cx": cx,
                            "cy": cy,
                            "R": R_mat.tolist(),
                            "t": t_vec.tolist(),
                            "reproj_err": 0.0,
                        },
                        "optical": optical,
                    }
                )
                break

        if not armors_meta:
            continue
        item_id = f"fp_{img_p.stem}"
        bg_path = bg_dir / f"bg_{item_id}.png"
        cv2.imwrite(str(bg_path), erased)
        manifest_items.append(
            {
                "id": item_id,
                "track": "free_pose",
                "orig_img": str(img_p),
                "erased_bg": str(bg_path),
                "width": w,
                "height": h,
                "armors": armors_meta,
            }
        )
        n_free_done += 1

    (bf3d_work / "seeds_manifest.json").write_text(
        json.dumps({"count": len(manifest_items), "items": manifest_items}, indent=2, ensure_ascii=False)
    )

    ay_arr = np.array(stats_yaw)
    dg_arr = np.array(stats_diag)
    summary = {
        "total_images": len(manifest_items),
        "track_a_backfill": len(selected_bf),
        "track_b_free_pose": n_free_done,
        "total_armors": len(stats_yaw),
        "vehicle_counts": stats_veh,
        "color_counts": {"red": stats_col[0], "blue": stats_col[1], "gray_off": stats_col[2]},
        "yaw_pct": {
            "<15": round(float((ay_arr < 15).mean() * 100), 1),
            "15-30": round(float(((ay_arr >= 15) & (ay_arr < 30)).mean() * 100), 1),
            "30-45": round(float(((ay_arr >= 30) & (ay_arr < 45)).mean() * 100), 1),
            ">45": round(float((ay_arr >= 45).mean() * 100), 1),
        },
        "diag_pct": {
            "<35": round(float((dg_arr < 35).mean() * 100), 1),
            "35-65": round(float(((dg_arr >= 35) & (dg_arr < 65)).mean() * 100), 1),
            "65-110": round(float(((dg_arr >= 65) & (dg_arr < 110)).mean() * 100), 1),
            ">110": round(float((dg_arr >= 110).mean() * 100), 1),
        },
    }
    (exp_v2 / "prepare_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("[prepare_v2] Done:", json.dumps(summary, ensure_ascii=False))


def composite(args):
    exp_v2 = Path(args.exp_root).resolve()
    bf3d_work = exp_v2 / "bf3d_work"
    render_meta = json.loads((bf3d_work / "render_meta.json").read_text())

    ds = exp_v2 / args.ds_name
    if ds.exists():
        shutil.rmtree(ds)
    for sub in ("images/train", "labels/train", "images/val", "labels/val"):
        (ds / sub).mkdir(parents=True, exist_ok=True)

    # 链接完全相同的 1,000 张零泄漏真实验证集
    v1_ds = EXP_V1 / "ds_pure_synth_1000"
    for img_p in sorted((v1_ds / "images/val").glob("*.jpg")):
        lbl_p = v1_ds / "labels/val" / f"{img_p.stem}.txt"
        if lbl_p.exists():
            os.link(img_p, ds / "images/val" / img_p.name)
            os.link(lbl_p, ds / "labels/val" / lbl_p.name)

    data_yaml = (v1_ds / "data.yaml").read_text().replace(str(v1_ds.resolve()), str(ds.resolve()))
    data_yaml = data_yaml.replace("flip_idx:\n- 1\n- 0\n- 3\n- 2", "flip_idx:\n- 3\n- 2\n- 1\n- 0")
    (ds / "data.yaml").write_text(data_yaml)

    synth_dir = bf3d_work / "composited_all"
    synth_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    preview_tiles = []
    zoom_tiles = []
    total_items = len(render_meta["items"])
    preview_stride = max(1, total_items // 9)
    count = 0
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
            comp = s3d.composite_single_frame(
                comp,
                fg_rgba,
                armor["optical"],
                armor["target_color"],
                rng,
                gt_kpts_norm=armor.get("gt_kpts_norm"),
                degrade_v3=args.degrade_v3,
            )
            kpts = np.clip(np.array(armor["gt_kpts_norm"], dtype=np.float64), 0.0, 1.0)
            tveh = int(armor.get("target_vehicle", 3))
            ulm_objs.append((int(armor["target_color"]), tveh, armor["gt_bbox_norm"], kpts))

        if not ulm_objs:
            continue

        if args.degrade_v3:
            comp, jpeg_q = s3d.post_composite_degrade_v3(comp, rng)
        else:
            jpeg_q = int(rng.integers(85, 96))

        out_stem = f"v3_{item['id']}" if args.degrade_v3 else f"v2_{item['id']}"
        img_out = synth_dir / f"{out_stem}.jpg"
        cv2.imwrite(str(img_out), comp, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
        os.link(img_out, ds / "images/train" / f"{out_stem}.jpg")
        (ds / "labels/train" / f"{out_stem}.txt").write_text(zse.format_ulm_lines(ulm_objs))

        if len(preview_tiles) < 9 and (count % preview_stride == 0):
            vis = cv2.resize(comp, (480, 360))
            lbl_str = f"{item['id']} n={len(ulm_objs)} v={[o[1] for o in ulm_objs]} q={jpeg_q}"
            cv2.putText(vis, lbl_str, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 2)
            preview_tiles.append(vis)

            # 同步保存装甲板局部放大图，方便肉眼验收模糊与去贴片感
            h, w = comp.shape[:2]
            k0 = ulm_objs[0][3] * np.array([w, h])
            cx, cy = float(k0[:, 0].mean()), float(k0[:, 1].mean())
            span = max(float(k0[:, 0].max() - k0[:, 0].min()), float(k0[:, 1].max() - k0[:, 1].min()), 32.0) * 2.8
            x0, y0 = max(0, int(cx - span * 0.5)), max(0, int(cy - span * 0.5))
            x1, y1 = min(w, int(cx + span * 0.5)), min(h, int(cy + span * 0.5))
            crop = cv2.resize(comp[y0:y1, x0:x1], (360, 360), interpolation=cv2.INTER_LINEAR)
            cv2.putText(crop, f"{item['id']} q={jpeg_q}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            zoom_tiles.append(crop)

        count += 1
        if count % 300 == 0:
            print(f"[composite] Progress {count}/{total_items}")

    if len(preview_tiles) >= 9:
        grid_name = "v3_preview_grid.jpg" if args.degrade_v3 else "v2_preview_grid.jpg"
        grid = np.vstack([np.hstack(preview_tiles[i : i + 3]) for i in range(0, 9, 3)])
        cv2.imwrite(str(exp_v2 / grid_name), grid)
        print(f"[composite] Saved preview grid -> {exp_v2 / grid_name}")
        zname = "v3_preview_zoom.jpg" if args.degrade_v3 else "v2_preview_zoom.jpg"
        zgrid = np.vstack([np.hstack(zoom_tiles[i : i + 3]) for i in range(0, 9, 3)])
        cv2.imwrite(str(exp_v2 / zname), zgrid)
        print(f"[composite] Saved zoom grid -> {exp_v2 / zname}")

    print(f"[composite] Done! {count} 100%-synthetic train images -> {ds}")


def run_diagnostic(model, val_img_dir: Path, val_lbl_dir: Path, imgsz: int = 640) -> dict:
    tp_b3, fp_other, fp_bg, fn_b3 = 0, 0, 0, 0
    tp_errs = []
    yaw_buckets = {"<15": [0, 0], "15-30": [0, 0], "30-45": [0, 0], ">45": [0, 0], "pnp_fail": [0, 0]}
    diag_buckets = {"<35": [0, 0], "35-65": [0, 0], "65-110": [0, 0], ">110": [0, 0]}

    def iou(b1, b2):
        x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
        a2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
        return inter / max(1e-6, a1 + a2 - inter)

    img_paths = sorted(val_img_dir.glob("*.jpg"))
    for idx in range(0, len(img_paths), 32):
        batch = img_paths[idx : idx + 32]
        results = model.predict([str(p) for p in batch], imgsz=imgsz, conf=0.25, iou=0.5, verbose=False)
        for p, res in zip(batch, results):
            h, w = res.orig_shape
            lp = val_lbl_dir / f"{p.stem}.txt"
            gt_b3, gt_other = [], []
            for line in lp.read_text().splitlines():
                parts = line.strip().split()
                if not parts:
                    continue
                c_col, c_veh = int(parts[0]), int(parts[1])
                cx, cy, bw, bh = map(float, parts[2:6])
                box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                kpts = np.array(
                    [
                        [float(parts[6]) * w, float(parts[7]) * h],
                        [float(parts[9]) * w, float(parts[10]) * h],
                        [float(parts[12]) * w, float(parts[13]) * h],
                        [float(parts[15]) * w, float(parts[16]) * h],
                    ],
                    dtype=np.float32,
                )
                if c_veh == 3:
                    gt_b3.append((c_col, box, kpts))
                else:
                    gt_other.append((c_col, c_veh, box))
            preds = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                cls = res.boxes.cls.cpu().numpy().astype(int)
                conf = res.boxes.conf.cpu().numpy()
                kps = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else None
                for i in range(len(cls)):
                    if cls[i] == 3:
                        preds.append((conf[i], xyxy[i], kps[i] if kps is not None else None))
            preds.sort(key=lambda x: -x[0])
            matched_gt = set()
            for conf, pbox, pkpt in preds:
                best_j, best_i = -1, 0.5
                for j, (_, gbox, _) in enumerate(gt_b3):
                    if j in matched_gt:
                        continue
                    iv = iou(pbox, gbox)
                    if iv > best_i:
                        best_i, best_j = iv, j
                if best_j >= 0:
                    matched_gt.add(best_j)
                    tp_b3 += 1
                    _, _, gkpt = gt_b3[best_j]
                    if pkpt is not None:
                        tp_errs.append(float(np.linalg.norm(pkpt - gkpt, axis=1).mean()))
                else:
                    if any(iou(pbox, ob) > 0.3 for _, _, ob in gt_other):
                        fp_other += 1
                    else:
                        fp_bg += 1
            for j, (_, _, gkpt) in enumerate(gt_b3):
                is_tp = j in matched_gt
                if not is_tp:
                    fn_b3 += 1
                diag = float(np.linalg.norm(gkpt[2] - gkpt[0]))
                db = "<35" if diag < 35 else ("35-65" if diag < 65 else ("65-110" if diag < 110 else ">110"))
                diag_buckets[db][0] += 1
                if is_tp:
                    diag_buckets[db][1] += 1
                pnp = s3d.solve_armor_pnp(gkpt, w, h, is_large=False)
                if pnp is None:
                    yb = "pnp_fail"
                else:
                    n = -np.array(pnp["R"])[:, 2]
                    ay = abs(math.degrees(math.atan2(n[0], max(1e-6, -n[2]))))
                    yb = "<15" if ay < 15 else ("15-30" if ay < 30 else ("30-45" if ay < 45 else ">45"))
                yaw_buckets[yb][0] += 1
                if is_tp:
                    yaw_buckets[yb][1] += 1

    fp_tot = fp_other + fp_bg
    prec = tp_b3 / max(1, tp_b3 + fp_tot)
    rec = tp_b3 / max(1, tp_b3 + fn_b3)
    f1 = 2 * prec * rec / max(1e-6, prec + rec)
    e = np.array(tp_errs) if tp_errs else np.array([999.0])
    return {
        "tp": tp_b3,
        "fn": fn_b3,
        "fp_total": fp_tot,
        "fp_on_other_armors": fp_other,
        "fp_on_bg": fp_bg,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "kpt_err_mean": round(float(e.mean()), 2),
        "kpt_err_median": round(float(np.median(e)), 2),
        "pck2": round(float((e <= 2.0).mean() * 100), 1),
        "pck5": round(float((e <= 5.0).mean() * 100), 1),
        "pck10": round(float((e <= 10.0).mean() * 100), 1),
        "recall_by_yaw": {k: f"{v[1]}/{v[0]} ({v[1]/max(1,v[0])*100:.1f}%)" for k, v in yaw_buckets.items()},
        "recall_by_diag": {k: f"{v[1]}/{v[0]} ({v[1]/max(1,v[0])*100:.1f}%)" for k, v in diag_buckets.items()},
    }


def train(args):
    import torch

    YOLO, DualPoseTrainer, DualPoseValidator = zse.load_ultralytics_ulm()
    exp_v2 = Path(args.exp_root).resolve()
    ds = exp_v2 / args.ds_name
    model_cfg = str((ROOT / args.model).resolve())
    run_name = args.run_name

    print(
        f"\n================ TRAINING {run_name} "
        f"(opt={args.optimizer}, fliplr={args.fliplr}, val={args.val}, imgsz={args.imgsz}, epochs={args.epochs}) ================",
        flush=True,
    )
    t0 = time.time()
    trainer = DualPoseTrainer(
        overrides={
            "model": model_cfg,
            "data": str(ds / "data.yaml"),
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": 0,
            "workers": 4,
            "project": str(exp_v2 / "runs"),
            "name": run_name,
            "exist_ok": True,
            "seed": args.seed,
            "optimizer": args.optimizer,
            "lr0": 0.01,
            "lrf": 0.01,
            "cos_lr": True,
            "fliplr": args.fliplr,
            "flipud": args.flipud,
            "close_mosaic": 10,
            "val": args.val,
            "plots": False,
            "verbose": False,
            "cache": "ram",
        }
    )
    trainer.train()
    elapsed_min = round((time.time() - t0) / 60.0, 2)

    best_pt = exp_v2 / "runs" / run_name / "weights/best.pt"
    val_runner = DualPoseValidator(
        args={
            "model": str(best_pt),
            "data": str(ds / "data.yaml"),
            "imgsz": args.imgsz,
            "batch": 1,
            "device": 0,
            "plots": False,
            "verbose": False,
        }
    )
    metrics = val_runner(model=str(best_pt))

    eval_m = YOLO(str(best_pt))
    b3r3 = zse.eval_real_b3r3(eval_m, ds / "images/val", ds / "labels/val", imgsz=args.imgsz)
    diag = run_diagnostic(eval_m, ds / "images/val", ds / "labels/val", imgsz=args.imgsz)

    summary_out = Path(args.save_summary) if args.save_summary else (exp_v2 / f"{run_name}_eval_summary.json")
    result = {
        "run_name": run_name,
        "optimizer": args.optimizer,
        "fliplr": args.fliplr,
        "val": args.val,
        "elapsed_min": elapsed_min,
        "box_mAP50": round(float(metrics.get("metrics/mAP50(B)", 0.0)), 4),
        "box_mAP50_95": round(float(metrics.get("metrics/mAP50-95(B)", 0.0)), 4),
        "pose_mAP50": round(float(metrics.get("metrics/mAP50(P)", 0.0)), 4),
        "pose_mAP50_95": round(float(metrics.get("metrics/mAP50-95(P)", 0.0)), 4),
        "real_b3r3_eval": b3r3,
        "diagnostic": diag,
    }
    summary_out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\n================ {run_name} SUMMARY ================")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    del trainer, val_runner, eval_m
    gc.collect()
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--exp-root", type=str, default=str(EXP_V2))
    p_prep.add_argument("--n-backfill", type=int, default=500)
    p_prep.add_argument("--n-free", type=int, default=1000)
    p_prep.add_argument("--max-scan", type=int, default=0)
    p_prep.add_argument("--off-prob", type=float, default=0.10)
    p_prep.add_argument("--seed", type=int, default=42)

    p_comp = sub.add_parser("composite")
    p_comp.add_argument("--exp-root", type=str, default=str(EXP_V2))
    p_comp.add_argument("--ds-name", type=str, default="ds_pure_synth_v2_1500")
    p_comp.add_argument("--degrade-v3", action="store_true")
    p_comp.add_argument("--seed", type=int, default=42)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--exp-root", type=str, default=str(EXP_V2))
    p_tr.add_argument("--ds-name", type=str, default="ds_pure_synth_v2_1500")
    p_tr.add_argument(
        "--model",
        type=str,
        default="thirdparty/armor-ulm/ultralytics-ulm/cfg/models/26/yolo26n-armor-dual-pose.yaml",
    )
    p_tr.add_argument("--epochs", type=int, default=100)
    p_tr.add_argument("--imgsz", type=int, default=640)
    p_tr.add_argument("--batch", type=int, default=16)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--run-name", type=str, default="PureSynth_v2_fixflip_SGD")
    p_tr.add_argument("--optimizer", type=str, default="SGD")
    p_tr.add_argument("--fliplr", type=float, default=0.0)
    p_tr.add_argument("--flipud", type=float, default=0.0)
    p_tr.add_argument("--val", action=argparse.BooleanOptionalAction, default=True)
    p_tr.add_argument("--save-summary", type=str, default="")

    args = p.parse_args()
    if args.cmd == "prepare":
        prepare(args)
    elif args.cmd == "composite":
        composite(args)
    elif args.cmd == "train":
        train(args)


if __name__ == "__main__":
    main()
