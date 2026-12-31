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
        [-s3d.ARMOR_KP_W / 2.0, -s3d.ARMOR_KP_H / 2.0, 0.0],
        [-s3d.ARMOR_KP_W / 2.0, +s3d.ARMOR_KP_H / 2.0, 0.0],
        [+s3d.ARMOR_KP_W / 2.0, +s3d.ARMOR_KP_H / 2.0, 0.0],
        [+s3d.ARMOR_KP_W / 2.0, -s3d.ARMOR_KP_H / 2.0, 0.0],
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
    img_pts = s3d.canonicalize_armor_kpts(kpts_px)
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


def sample_vehicle_and_color(
    rng: random.Random,
    off_prob: float,
    no3_prob: float = 0.40,
    boost_hard: bool = False,
    uniform_7cls: bool = False,
    allow_no1: bool = True,
    no1_weight: float = 0.0,
) -> tuple[int, int]:
    """采样装甲板车辆类别与颜色 (0=red,1=blue,2=gray_off)。
    uniform_7cls=True 时对全 7 类 {0,1,2,3,4,5,6} 均匀采样 (PlanA3)；
    allow_no1=False 用于 backfill_jitter（防止小板供体被强行指定为固定大板的 no1）；
    no1_weight>0 用于 free_pose/rmuc 补偿 backfill 缺失的 no1，保持全局 7 类近似均衡。
    """
    if uniform_7cls:
        if not allow_no1:
            veh = rng.choice([0, 2, 3, 4, 5, 6])
        elif no1_weight > 0.0:
            other_w = max(1e-6, (1.0 - no1_weight) / 6.0)
            veh = rng.choices(
                [0, 1, 2, 3, 4, 5, 6],
                weights=[other_w, no1_weight, other_w, other_w, other_w, other_w, other_w],
            )[0]
        else:
            veh = rng.choice([0, 1, 2, 3, 4, 5, 6])
    elif rng.random() < no3_prob:
        veh = 3
    elif boost_hard:
        veh = rng.choices([0, 2, 4, 5, 6], weights=[0.13, 0.24, 0.26, 0.24, 0.13])[0]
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


def sample_free_pose_armors(
    erased: np.ndarray,
    w: int,
    h: int,
    rng: random.Random,
    args,
    track_name: str,
    stats_veh: dict[int, int],
    stats_col: dict[int, int],
    stats_yaw: list[float],
    stats_diag: list[float],
    no1_weight: float = 0.0,
) -> list[dict]:
    """在任意背景图上采样 1-3 块自由位姿小装甲板 (用于 Track B XJTLU 与 Track C RMUC 反事实正样本)。"""
    fx = fy = float(max(w, h)) * rng.uniform(1.00, 1.32)
    cx, cy = w * 0.5, h * 0.5
    n_armors = rng.choices([1, 2, 3], weights=[0.42, 0.40, 0.18])[0]
    boost = bool(getattr(args, "boost_hard", False))
    no3_prob = float(getattr(args, "no3_prob", 0.40))
    uniform_7cls = bool(getattr(args, "uniform_7cls", False))
    max_diag_frac = 0.62 if boost else 0.55

    placed_boxes = []
    armors_meta = []
    for _ in range(n_armors):
        for _attempt in range(25):
            u_y = rng.random()
            if boost:
                if u_y < 0.16:
                    ay = rng.uniform(0.0, 15.0)
                elif u_y < 0.38:
                    ay = rng.uniform(15.0, 30.0)
                elif u_y < 0.68:
                    ay = rng.uniform(30.0, 48.0)
                else:
                    ay = rng.uniform(48.0, 62.0)
            else:
                if u_y < 0.22:
                    ay = rng.uniform(0.0, 15.0)
                elif u_y < 0.48:
                    ay = rng.uniform(15.0, 30.0)
                elif u_y < 0.78:
                    ay = rng.uniform(30.0, 48.0)
                else:
                    ay = rng.uniform(48.0, 60.0)
            yaw = ay * rng.choice([-1.0, 1.0])
            pitch = rng.uniform(-22.0, 28.0) if float(getattr(args, "roll_max", 28.0)) > 28.0 else rng.uniform(-16.0, 24.0)
            roll_max = float(getattr(args, "roll_max", 28.0))
            if roll_max > 28.0:
                roll = rng.uniform(-roll_max, roll_max)
            else:
                roll = rng.uniform(-12.0, 12.0) if rng.random() < 0.80 else rng.uniform(-28.0, 28.0)

            u_z = rng.random()
            if boost:
                if u_z < 0.42:
                    z = rng.uniform(3.8, 7.2)
                elif u_z < 0.76:
                    z = rng.uniform(1.6, 3.8)
                else:
                    z = rng.uniform(0.68, 1.6)
            else:
                if u_z < 0.40:
                    z = rng.uniform(3.6, 6.8)
                elif u_z < 0.75:
                    z = rng.uniform(1.7, 3.6)
                else:
                    z = rng.uniform(0.85, 1.7)

            u_px = rng.uniform(w * 0.10, w * 0.90)
            v_px = rng.uniform(h * 0.12, h * 0.88)
            tx = (u_px - cx) * z / fx
            ty = (v_px - cy) * z / fy
            t_vec = np.array([tx, ty, z], dtype=np.float64)
            R_mat = euler_to_rot_cv(yaw, pitch, roll)
            if R_mat[2, 2] <= 0.34:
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
            if diag < 14.0 or diag > min(w, h) * max_diag_frac:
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
            tveh, tcol = sample_vehicle_and_color(
                rng,
                args.off_prob,
                no3_prob=no3_prob,
                boost_hard=boost,
                uniform_7cls=uniform_7cls,
                no1_weight=no1_weight,
            )
            stats_veh[tveh] += 1
            stats_col[tcol] += 1
            n = -R_mat[:, 2]
            stats_yaw.append(abs(math.degrees(math.atan2(n[0], max(1e-6, -n[2])))))
            stats_diag.append(diag)

            bloom_boost = bool(boost and diag >= 90.0 and tcol in (0, 1) and rng.random() < 0.45)

            armors_meta.append(
                {
                    "track": track_name,
                    "orig_class": "RMUC_FREE" if track_name == "rmuc_free_pose" else "FREE",
                    "target_vehicle": tveh,
                    "target_color": tcol,
                    "bloom_boost": bloom_boost,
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
    return armors_meta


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
        # 跳过 1 号 (B1/R1) 及 XJTLU 已知 1 号/大装甲板帧号区间 (2597-2948, 3181-3599)
        if s3d.is_skip_frame_id(img_p.stem):
            continue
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
            k_px = s3d.canonicalize_armor_kpts(k_norm * np.array([w, h], dtype=np.float64))
            diag = float(np.linalg.norm(k_px[2] - k_px[0]))
            if diag < 14.0:
                ok_all = False
                break
            # 严格过滤疑似大装甲板 / 畸变标定 (宽高比 AR 与 PnP 俯仰角 |pitch|)
            if s3d.armor_aspect_ratio(k_px) > args.max_ar:
                ok_all = False
                break
            pnp = solve_armor_pnp_relaxed(k_px, w, h)
            if pnp is None:
                ok_all = False
                break
            R_mat = np.array(pnp["R"], dtype=np.float64)
            pitch_abs = abs(math.degrees(math.asin(float(np.clip(-R_mat[1, 2], -1.0, 1.0)))))
            if pitch_abs > args.max_pitch:
                ok_all = False
                break
            n = -R_mat[:, 2]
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

    # 若干净小装甲板唯一帧仍不足 n_bf 且允许二次随机化，则按新随机种子重采样不同数字/颜色/光照/微扰位姿补足
    unique_bf_entries = list(selected_bf)
    if args.allow_repeat and len(selected_bf) < n_bf and unique_bf_entries:
        rep_round = 2
        while len(selected_bf) < n_bf:
            pool_rep = list(unique_bf_entries)
            rng.shuffle(pool_rep)
            for entry in pool_rep:
                if len(selected_bf) >= n_bf:
                    break
                selected_bf.append(entry)
            rep_round += 1
        print(f"[prepare_v2] Extended {len(unique_bf_entries)} unique clean frames -> {len(selected_bf)} via re-randomized passes")

    manifest_items = []
    stats_veh = {k: 0 for k in (0, 1, 2, 3, 4, 5, 6)}
    stats_col = {0: 0, 1: 0, 2: 0}
    stats_yaw = []
    stats_diag = []
    seen_bf_count: dict[str, int] = {}

    # 写 Track A (带受控 3D 位姿微扰)
    for img_p, all_objs, pnp_list, w, h in selected_bf:
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        erased = im.copy()
        armors_meta = []
        for cname, k_px, pnp in pnp_list:
            try:
                res = s3d.erase_armor_with_platesynth(synth, erased, k_px)
            except Exception:
                res = None
            if res is None:
                continue
            erased, stats = res
            if not np.isfinite(stats["mean"]).all():
                continue
            optical = s3d.estimate_optical_seeds(im, k_px, stats)

            # 受控 3D 位姿微扰: 默认 Δyaw ±12°, Δpitch ±8°, Δroll ±10°；--roll-max > 28 时放宽 Δroll 至 ±25°
            bf_roll_lim = 25.0 if float(getattr(args, "roll_max", 28.0)) > 28.0 else 10.0
            R0 = np.array(pnp["R"], dtype=np.float64)
            t0 = np.array(pnp["t"], dtype=np.float64)
            dR = euler_to_rot_cv(
                rng.uniform(-12.0, 12.0),
                rng.uniform(-8.0, 8.0),
                rng.uniform(-bf_roll_lim, bf_roll_lim),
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

            tveh, tcol = sample_vehicle_and_color(
                rng,
                args.off_prob,
                no3_prob=args.no3_prob,
                boost_hard=args.boost_hard,
                uniform_7cls=bool(getattr(args, "uniform_7cls", False)),
                allow_no1=False,
            )
            stats_veh[tveh] += 1
            stats_col[tcol] += 1
            n = -np.array(pnp_use["R"])[:, 2]
            stats_yaw.append(abs(math.degrees(math.atan2(n[0], max(1e-6, -n[2])))))
            diag_use = float(np.linalg.norm(k_use[2] - k_use[0]))
            stats_diag.append(diag_use)
            bloom_boost = bool(args.boost_hard and diag_use >= 90.0 and tcol in (0, 1) and rng.random() < 0.40)

            armors_meta.append(
                {
                    "track": "backfill_jitter",
                    "orig_class": cname,
                    "target_vehicle": tveh,
                    "target_color": tcol,
                    "bloom_boost": bloom_boost,
                    "orig_kpts_px": k_use.tolist(),
                    "pnp": pnp_use,
                    "optical": optical,
                }
            )

        rep_idx = seen_bf_count.get(img_p.stem, 0) + 1
        seen_bf_count[img_p.stem] = rep_idx
        item_id = f"bf_{img_p.stem}" if rep_idx == 1 else f"bf_{img_p.stem}_r{rep_idx}"
        bg_path = bg_dir / f"bg_bf_{img_p.stem}.png"
        if not bg_path.exists():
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

    # 计算 Track B/C 补偿权重：因 Track A (backfill_jitter) 严禁分配固定大板的 no1，
    # 在 uniform_7cls 下提高 free_pose/rmuc 中 no1 的采样概率以保持全局 7 类近似均衡。
    no1_weight = 0.0
    if bool(getattr(args, "uniform_7cls", False)):
        n_bf_armors = len(stats_yaw)
        n_free_est = max(1.0, (args.n_free + args.n_rmuc_pos) * 1.60)
        no1_weight = min(0.45, max(1.0 / 7.0, (1.0 + n_bf_armors / n_free_est) / 7.0))
        print(
            f"[prepare_v2] Track A armors={n_bf_armors} (no1 excluded), "
            f"compensating Track B/C no1_weight={no1_weight:.4f}"
        )

    # ---------------- Track B: 自由位姿多目标 3D 合成 (打破正对与近距偏置) ----------------
    bg_candidates = [
        x for x in non_val_items
        if x[0].stem not in used_stems
        and not s3d.is_skip_frame_id(x[0].stem)
        and not any(c in ("B1", "R1") for c, _, _ in x[1])
    ]
    rng.shuffle(bg_candidates)
    # 若要求更多自由位姿样本 (scaling 实验)，优先用未使用的干净底图，不足时允许复用 Track A 的干净底图并在 --allow-repeat 下做多轮随机化
    if args.allow_repeat and len(bg_candidates) < args.n_free:
        extra_bgs = [
            x for x in non_val_items
            if not s3d.is_skip_frame_id(x[0].stem)
            and not any(c in ("B1", "R1") for c, _, _ in x[1])
        ]
        while len(bg_candidates) < args.n_free and extra_bgs:
            pool_rep = list(extra_bgs)
            rng.shuffle(pool_rep)
            bg_candidates.extend(pool_rep)

    n_free_done = 0
    seen_fp_count: dict[str, int] = {}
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
                res = s3d.erase_armor_with_platesynth(synth, erased, k_px)
            except Exception:
                ok_bg = False
                break
            if res is None:
                ok_bg = False
                break
            erased, _ = res
        if not ok_bg:
            continue

        armors_meta = sample_free_pose_armors(
            erased, w, h, rng, args, "free_pose", stats_veh, stats_col, stats_yaw, stats_diag, no1_weight=no1_weight
        )
        if not armors_meta:
            continue
        rep_idx = seen_fp_count.get(img_p.stem, 0) + 1
        seen_fp_count[img_p.stem] = rep_idx
        item_id = f"fp_{img_p.stem}" if rep_idx == 1 else f"fp_{img_p.stem}_r{rep_idx}"
        bg_path = bg_dir / f"bg_fp_{img_p.stem}.png"
        if not bg_path.exists():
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

    # ---------------- Track C: RMUC Mode B 反事实正样本 (打破 RMUC 场馆域捷径) ----------------
    n_rmuc_done = 0
    if args.n_rmuc_pos > 0 and args.rmuc_bg_dir:
        rmuc_dir = Path(args.rmuc_bg_dir).resolve()
        rmuc_bgs = sorted(p for p in rmuc_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        assert rmuc_bgs, f"No RMUC background images found in {rmuc_dir}"
        rng.shuffle(rmuc_bgs)
        rmuc_queue = list(rmuc_bgs)
        while len(rmuc_queue) < args.n_rmuc_pos:
            extra = list(rmuc_bgs)
            rng.shuffle(extra)
            rmuc_queue.extend(extra)
        seen_rmuc_count: dict[str, int] = {}
        for rp in rmuc_queue:
            if n_rmuc_done >= args.n_rmuc_pos:
                break
            im_r = cv2.imread(str(rp))
            if im_r is None:
                continue
            rh, rw = im_r.shape[:2]
            armors_meta = sample_free_pose_armors(
                im_r, rw, rh, rng, args, "rmuc_free_pose", stats_veh, stats_col, stats_yaw, stats_diag, no1_weight=no1_weight
            )
            if not armors_meta:
                continue
            rep_idx = seen_rmuc_count.get(rp.stem, 0) + 1
            seen_rmuc_count[rp.stem] = rep_idx
            item_id = f"rmuc_{n_rmuc_done:05d}" if rep_idx == 1 else f"rmuc_{n_rmuc_done:05d}_r{rep_idx}"
            manifest_items.append(
                {
                    "id": item_id,
                    "track": "rmuc_free_pose",
                    "orig_img": str(rp),
                    "erased_bg": str(rp),
                    "width": rw,
                    "height": rh,
                    "armors": armors_meta,
                }
            )
            n_rmuc_done += 1
        print(f"[prepare_v2] Track C RMUC counterfactual positives: {n_rmuc_done} from {len(rmuc_bgs)} unique Mode B frames")

    (bf3d_work / "seeds_manifest.json").write_text(
        json.dumps({"count": len(manifest_items), "items": manifest_items}, indent=2, ensure_ascii=False)
    )

    ay_arr = np.array(stats_yaw)
    dg_arr = np.array(stats_diag)
    summary = {
        "total_images": len(manifest_items),
        "track_a_backfill": len(selected_bf),
        "track_b_free_pose": n_free_done,
        "track_c_rmuc_free_pose": n_rmuc_done,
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


def check_armor_pattern_visible(
    img_bgr: np.ndarray,
    kpts_norm: np.ndarray,
    min_w: float = 10.5,
    min_h: float = 8.0,
    min_area: float = 100.0,
    min_ar: float = 0.65,
    max_sat_frac: float = 0.78,
    min_contrast: float = 16.0,
) -> tuple[bool, str]:
    """检查合成后装甲板中心图案是否具备基本可见性与可读性 (防极端侧视细条/强光过曝白块/完全遮挡)。"""
    h, w = img_bgr.shape[:2]
    kp = np.asarray(kpts_norm, dtype=np.float32) * np.array([w, h], dtype=np.float32)
    if kp.shape != (4, 2):
        return False, "bad_shape"
    ew = 0.5 * (float(np.linalg.norm(kp[3] - kp[0])) + float(np.linalg.norm(kp[2] - kp[1])))
    eh = 0.5 * (float(np.linalg.norm(kp[1] - kp[0])) + float(np.linalg.norm(kp[2] - kp[3])))
    area = float(cv2.contourArea(kp.reshape(-1, 1, 2)))
    if ew < min_w or eh < min_h or area < min_area:
        return False, f"tiny(w={ew:.1f},h={eh:.1f},a={area:.0f})"
    if ew / max(eh, 1e-3) < min_ar:
        return False, f"slit(ar={ew / max(eh, 1e-3):.2f})"

    # 仅采样左右灯条之间的中心贴纸区域 (TL, BL, BR, TR -> 透视校正到 24x24)
    dst = np.array([[0.0, 0.0], [0.0, 23.0], [23.0, 23.0], [23.0, 0.0]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(kp, dst)
    patch = cv2.warpPerspective(img_bgr, H, (24, 24), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inner = cv2.cvtColor(patch[2:22, 4:20], cv2.COLOR_BGR2GRAY)
    sat_frac = float((inner >= 238).mean())
    if sat_frac > max_sat_frac:
        return False, f"blown(sat={sat_frac:.2f})"
    p5, p95 = np.percentile(inner, [5, 95])
    if float(p95 - p5) < min_contrast:
        return False, f"low_contrast(c={float(p95 - p5):.1f})"
    return True, "ok"


def composite(args):
    exp_v2 = Path(args.exp_root).resolve()
    bf3d_work = exp_v2 / "bf3d_work"
    render_meta = json.loads((bf3d_work / "render_meta.json").read_text())

    ds = exp_v2 / args.ds_name
    if ds.exists():
        shutil.rmtree(ds)
    for sub in ("images/train", "labels/train", "images/val", "labels/val"):
        (ds / sub).mkdir(parents=True, exist_ok=True)

    # 链接验证集（默认复用原 1,000 张；开启 --clean-val 时仅保留小装甲板且不含 1 号的目标/图像）
    v1_ds = EXP_V1 / "ds_pure_synth_1000"
    val_kept = 0
    val_objs_kept = 0
    for img_p in sorted((v1_ds / "images/val").glob("*.jpg")):
        lbl_p = v1_ds / "labels/val" / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        if args.clean_val:
            if s3d.is_skip_frame_id(img_p.stem):
                continue
            im_v = cv2.imread(str(img_p))
            if im_v is None:
                continue
            vh, vw = im_v.shape[:2]
            kept_lines = []
            for line in lbl_p.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) < 18:
                    continue
                if int(parts[1]) == 1:
                    continue
                k_px = np.array(
                    [
                        [float(parts[6]) * vw, float(parts[7]) * vh],
                        [float(parts[9]) * vw, float(parts[10]) * vh],
                        [float(parts[12]) * vw, float(parts[13]) * vh],
                        [float(parts[15]) * vw, float(parts[16]) * vh],
                    ],
                    dtype=np.float64,
                )
                k_px = s3d.canonicalize_armor_kpts(k_px)
                if s3d.armor_aspect_ratio(k_px) > args.val_max_ar:
                    continue
                k_norm = np.clip(k_px / np.array([vw, vh], dtype=np.float64), 0.0, 1.0)
                x0, y0 = k_norm.min(axis=0)
                x1, y1 = k_norm.max(axis=0)
                if x1 <= x0 or y1 <= y0:
                    continue
                bbox = [(x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0]
                kept_lines.append(zse.format_ulm_lines([(int(parts[0]), int(parts[1]), bbox, k_norm)]).strip())
            if not kept_lines:
                continue
            os.link(img_p, ds / "images/val" / img_p.name)
            (ds / "labels/val" / lbl_p.name).write_text("\n".join(kept_lines) + "\n")
            val_kept += 1
            val_objs_kept += len(kept_lines)
        else:
            os.link(img_p, ds / "images/val" / img_p.name)
            os.link(lbl_p, ds / "labels/val" / lbl_p.name)
            val_kept += 1
    if args.clean_val:
        print(f"[composite] Clean small-armor no-#1 val: {val_kept} images, {val_objs_kept} instances")

    data_yaml_lines = []
    for line in (v1_ds / "data.yaml").read_text().splitlines():
        if line.startswith("path:"):
            data_yaml_lines.append(f"path: {ds.resolve()}")
        else:
            data_yaml_lines.append(line)
    data_yaml = "\n".join(data_yaml_lines) + "\n"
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
    dropped_frames_vis = 0
    dropped_extra_vis = 0
    dropped_frames_vis_by_color: dict[str, int] = {"0": 0, "1": 0, "2": 0}
    dropped_frames_vis_by_reason: dict[str, int] = {}
    dropped_extra_vis_by_color: dict[str, int] = {"0": 0, "1": 0, "2": 0}
    track_counts: dict[str, int] = {}
    for item in render_meta["items"]:
        bg = cv2.imread(item["erased_bg"])
        if bg is None:
            continue
        comp = bg.copy()
        ch_img, cw_img = comp.shape[:2]
        ulm_objs = []
        is_primary_flags = []
        obj_pass_idx = []
        pass_alpha_list: list[tuple[np.ndarray, dict | None]] = []
        for a_pass_i, armor in enumerate(item["armors"]):
            fg_rgba = cv2.imread(armor["render_rgba"], cv2.IMREAD_UNCHANGED)
            if fg_rgba is None:
                continue
            if fg_rgba.ndim == 3 and fg_rgba.shape[2] == 4:
                pass_alpha_list.append((fg_rgba[:, :, 3] > 64, armor.get("crop")))
            else:
                pass_alpha_list.append((np.zeros((1, 1), dtype=bool), armor.get("crop")))
            cur_p_idx = len(pass_alpha_list) - 1
            comp = s3d.composite_single_frame(
                comp,
                fg_rgba,
                armor["optical"],
                armor["target_color"],
                rng,
                gt_kpts_norm=armor.get("gt_kpts_norm"),
                degrade_v3=args.degrade_v3,
                degrade_v3b=args.degrade_v3b,
                crop=armor.get("crop"),
                bloom_boost=bool(armor.get("bloom_boost", False)),
                plan_a3=bool(getattr(args, "plan_a3", False)),
            )
            kpts = np.clip(np.array(armor["gt_kpts_norm"], dtype=np.float64), 0.0, 1.0)
            tveh = int(armor.get("target_vehicle", 3))
            tcol = int(armor["target_color"])
            ulm_objs.append((tcol, tveh, armor["gt_bbox_norm"], kpts))
            is_primary_flags.append(True)
            obj_pass_idx.append(cur_p_idx)
            for ep in armor.get("extra_plates", []):
                ek = np.clip(np.array(ep["gt_kpts_norm"], dtype=np.float64), 0.0, 1.0)
                ulm_objs.append((tcol, tveh, ep["gt_bbox_norm"], ek))
                is_primary_flags.append(False)
                obj_pass_idx.append(cur_p_idx)

        if not ulm_objs:
            continue

        # 跨渲染 pass 防覆盖校验：若后续贴入的装甲板 RGBA 掩膜覆盖了前面已贴入目标 >20% 面积，直接丢弃该帧
        cross_pass_occluded = False
        if len(pass_alpha_list) > 1:
            later_union = np.zeros((ch_img, cw_img), dtype=np.uint8)
            for pi in range(len(pass_alpha_list) - 1, -1, -1):
                for obj, p_i in zip(ulm_objs, obj_pass_idx):
                    if p_i != pi:
                        continue
                    kp_px = np.round(obj[3] * np.array([cw_img, ch_img], dtype=np.float64)).astype(np.int32)
                    x0 = max(0, int(kp_px[:, 0].min()))
                    y0 = max(0, int(kp_px[:, 1].min()))
                    x1 = min(cw_img, int(kp_px[:, 0].max()) + 1)
                    y1 = min(ch_img, int(kp_px[:, 1].max()) + 1)
                    if x1 <= x0 or y1 <= y0:
                        continue
                    pm = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                    cv2.fillConvexPoly(pm, kp_px - np.array([x0, y0], dtype=np.int32), 1)
                    area_p = int(pm.sum())
                    if area_p > 0:
                        cov = int((pm & later_union[y0:y1, x0:x1]).sum())
                        if cov / float(area_p) > 0.20:
                            cross_pass_occluded = True
                            break
                if cross_pass_occluded:
                    break
                am, crop_m = pass_alpha_list[pi]
                if crop_m is not None:
                    cx0, cy0 = int(crop_m["x"]), int(crop_m["y"])
                    ah, aw = am.shape[:2]
                    later_union[cy0 : cy0 + ah, cx0 : cx0 + aw] |= am.astype(np.uint8)
                elif am.shape[:2] == (ch_img, cw_img):
                    later_union |= am.astype(np.uint8)
        if cross_pass_occluded:
            dropped_frames_vis += 1
            dropped_frames_vis_by_reason["cross_pass_occ"] = dropped_frames_vis_by_reason.get("cross_pass_occ", 0) + 1
            continue

        if getattr(args, "hikrobot_cam", False) and (rng.random() < float(getattr(args, "hikrobot_prob", 1.0))):
            k_list = [o[3].tolist() for o in ulm_objs]
            awb_j = float(rng.uniform(0.04, 0.16)) if bool(getattr(args, "full_dr", False)) else 0.06
            comp, k_list_new = s3d.apply_hikrobot_pipeline(comp, k_list, rng, awb_jitter=awb_j)
            new_ulm_objs = []
            for (tcol, tveh, _, _), nk in zip(ulm_objs, k_list_new):
                ka = np.clip(np.array(nk, dtype=np.float64), 0.0, 1.0)
                xs_n, ys_n = ka[:, 0], ka[:, 1]
                nb = [
                    round(float((xs_n.min() + xs_n.max()) * 0.5), 6),
                    round(float((ys_n.min() + ys_n.max()) * 0.5), 6),
                    round(float(xs_n.max() - xs_n.min()), 6),
                    round(float(ys_n.max() - ys_n.min()), 6),
                ]
                new_ulm_objs.append((tcol, tveh, nb, ka))
            ulm_objs = new_ulm_objs

        # [PlanA3] 合成后图案可见性检查：主装甲不可辨认则整帧跳过，相邻附板不可辨认则移除该标签
        # 对灭灯灰板 (target_color == 2) 放宽对比度阈值 (16.0 -> 8.0)，避免系统性误杀有效灰板样本
        # 注：若启用 --full-dr，须在暗场压暗前执行可见性检查，避免合法的暗场亮灯样本被 low_contrast 误杀
        if bool(getattr(args, "plan_a3", False)):
            drop_frame = False
            drop_col = "0"
            drop_reason = "unknown"
            kept_objs = []
            for obj, is_prim in zip(ulm_objs, is_primary_flags):
                eff_min_contrast = 8.0 if int(obj[0]) == 2 else 16.0
                ok_vis, _reason = check_armor_pattern_visible(comp, obj[3], min_contrast=eff_min_contrast)
                if not ok_vis:
                    ckey = str(int(obj[0]))
                    rkey = _reason.split("(", 1)[0]
                    if is_prim:
                        drop_frame = True
                        drop_col = ckey
                        drop_reason = rkey
                        break
                    dropped_extra_vis += 1
                    dropped_extra_vis_by_color[ckey] = dropped_extra_vis_by_color.get(ckey, 0) + 1
                    continue
                kept_objs.append(obj)
            if drop_frame or not kept_objs:
                dropped_frames_vis += 1
                if not drop_frame:
                    drop_col = str(int(ulm_objs[0][0]))
                    drop_reason = "empty"
                dropped_frames_vis_by_color[drop_col] = dropped_frames_vis_by_color.get(drop_col, 0) + 1
                dropped_frames_vis_by_reason[drop_reason] = dropped_frames_vis_by_reason.get(drop_reason, 0) + 1
                continue
            ulm_objs = kept_objs

        if bool(getattr(args, "full_dr", False)):
            comp = s3d.apply_dark_high_gain_dr(comp, rng)

        if args.degrade_v3b:
            jpeg_q = int(rng.integers(78, 96))
        elif args.degrade_v3:
            comp, jpeg_q = s3d.post_composite_degrade_v3(comp, rng)
        else:
            jpeg_q = int(rng.integers(85, 96))

        if args.degrade_v3b:
            out_stem = f"v3b_{item['id']}"
        elif args.degrade_v3:
            out_stem = f"v3_{item['id']}"
        else:
            out_stem = f"v2_{item['id']}"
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

        tname = str(item.get("track", "unknown"))
        track_counts[tname] = track_counts.get(tname, 0) + 1
        count += 1
        if count % 300 == 0:
            print(f"[composite] Progress {count}/{total_items}")

    # 加入纯背景负样本（空标签文件）：支持 tag=path 或 tag=path:count 精确配额混配
    neg_target = int(args.neg_count) if args.neg_count > 0 else int(round(count * float(args.neg_ratio)))
    neg_written = 0
    neg_source_counts: dict[str, int] = {}
    has_explicit_quotas = any(":" in s and not Path(s).exists() for s in args.neg_bg_dirs)
    if neg_target > 0 or has_explicit_quotas:
        quota_candidates: list[tuple[str, Path]] = []
        neg_pool: list[tuple[str, Path]] = []
        ext_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for d_str in args.neg_bg_dirs:
            raw_spec = d_str
            src_tag = "ext"
            req_n = 0
            if "=" in raw_spec and not Path(raw_spec).exists():
                src_tag, raw_spec = raw_spec.split("=", 1)
                src_tag = src_tag.strip() or "ext"
            if ":" in raw_spec and not Path(raw_spec).exists():
                left, right = raw_spec.rsplit(":", 1)
                if right.isdigit():
                    raw_spec = left
                    req_n = int(right)
            d_path = Path(raw_spec)
            if not d_path.exists():
                print(f"[composite] WARN: neg dir missing: {d_path}")
                continue
            files = [p for p in sorted(d_path.rglob("*")) if p.suffix.lower() in ext_exts]
            rng.shuffle(files)
            if req_n > 0:
                chosen = files[:req_n]
                quota_candidates.extend((src_tag, p) for p in chosen)
            else:
                neg_pool.extend((src_tag, p) for p in files)

        rng.shuffle(neg_pool)
        if has_explicit_quotas:
            candidates = quota_candidates + neg_pool
            if neg_target <= 0:
                neg_target = len(quota_candidates)
        elif args.no_erased_neg:
            candidates = neg_pool
        else:
            erased_seen: set[str] = set()
            fp_bgs: list[tuple[str, Path]] = []
            bf_bgs: list[tuple[str, Path]] = []
            for item in render_meta["items"]:
                eb = item.get("erased_bg", "")
                if not eb or eb in erased_seen:
                    continue
                if item.get("track") == "rmuc_free_pose":
                    continue
                ep = Path(eb)
                if not ep.exists():
                    continue
                erased_seen.add(eb)
                if item.get("track") == "free_pose":
                    fp_bgs.append(("erased", ep))
                else:
                    bf_bgs.append(("erased", ep))
            rng.shuffle(fp_bgs)
            rng.shuffle(bf_bgs)
            candidates = neg_pool + fp_bgs + bf_bgs
        for src_tag, np_path in candidates:
            if neg_written >= neg_target:
                break
            im_n = cv2.imread(str(np_path))
            if im_n is None:
                continue
            if bool(getattr(args, "full_dr", False)) and rng.random() < 0.50:
                im_n = s3d.apply_dark_high_gain_dr(im_n, rng)
            q_n = int(rng.integers(78, 96))
            neg_stem = f"neg_{src_tag}_{neg_written:05d}_{np_path.stem}"
            neg_out = synth_dir / f"{neg_stem}.jpg"
            cv2.imwrite(str(neg_out), im_n, [int(cv2.IMWRITE_JPEG_QUALITY), q_n])
            os.link(neg_out, ds / "images/train" / f"{neg_stem}.jpg")
            (ds / "labels/train" / f"{neg_stem}.txt").write_text("")
            neg_source_counts[src_tag] = neg_source_counts.get(src_tag, 0) + 1
            neg_written += 1

    comp_stats = {
        "pos_total": count,
        "pos_by_track": track_counts,
        "dropped_frames_vis": dropped_frames_vis,
        "dropped_frames_vis_by_color": dropped_frames_vis_by_color,
        "dropped_frames_vis_by_reason": dropped_frames_vis_by_reason,
        "dropped_extra_vis": dropped_extra_vis,
        "dropped_extra_vis_by_color": dropped_extra_vis_by_color,
        "neg_total": neg_written,
        "neg_by_source": neg_source_counts,
        "train_total": count + neg_written,
        "val_kept": val_kept,
    }
    (exp_v2 / f"{args.ds_name}_stats.json").write_text(json.dumps(comp_stats, indent=2, ensure_ascii=False))
    print(f"[composite] Stats: {json.dumps(comp_stats, ensure_ascii=False)}")

    if len(preview_tiles) >= 9:
        if args.degrade_v3b:
            grid_name, zname = "v3b_preview_grid.jpg", "v3b_preview_zoom.jpg"
        elif args.degrade_v3:
            grid_name, zname = "v3_preview_grid.jpg", "v3_preview_zoom.jpg"
        else:
            grid_name, zname = "v2_preview_grid.jpg", "v2_preview_zoom.jpg"
        grid = np.vstack([np.hstack(preview_tiles[i : i + 3]) for i in range(0, 9, 3)])
        cv2.imwrite(str(exp_v2 / grid_name), grid)
        print(f"[composite] Saved preview grid -> {exp_v2 / grid_name}")
        zgrid = np.vstack([np.hstack(zoom_tiles[i : i + 3]) for i in range(0, 9, 3)])
        cv2.imwrite(str(exp_v2 / zname), zgrid)
        print(f"[composite] Saved zoom grid -> {exp_v2 / zname}")

    print(
        f"[composite] Done! {count} synthetic positive + {neg_written} pure-bg negative = "
        f"{count + neg_written} train images -> {ds}"
    )
    if getattr(args, "notify", False):
        try:
            import notify_email

            notify_email.send_email(
                subject=f"[armor_learning] 合成完成: {args.ds_name}",
                body=(
                    f"数据集: {args.ds_name}\n"
                    f"路径: {ds}\n"
                    f"统计: {json.dumps(comp_stats, ensure_ascii=False, indent=2)}\n"
                ),
                quiet_if_unconfigured=True,
            )
        except Exception as exc:
            print(f"[composite] WARN: email notify failed: {exc}")


def run_diagnostic(model, val_img_dir: Path, val_lbl_dir: Path, imgsz: int = 640) -> dict:
    tp_b3, fp_other, fp_bg, fn_b3 = 0, 0, 0, 0
    tp_errs, tp_nmes = [], []
    tp_canon_errs, tp_canon_nmes = [], []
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
                        gk_c = s3d.canonicalize_armor_kpts(gkpt)
                        pk_c = s3d.canonicalize_armor_kpts(pkpt)
                        diag_g = max(float(np.linalg.norm(gk_c[2] - gk_c[0])), 1e-6)
                        err_raw = float(np.linalg.norm(pkpt - gkpt, axis=1).mean())
                        err_canon = float(np.linalg.norm(pk_c - gk_c, axis=1).mean())
                        tp_errs.append(err_raw)
                        tp_nmes.append(err_raw / diag_g)
                        tp_canon_errs.append(err_canon)
                        tp_canon_nmes.append(err_canon / diag_g)
                else:
                    if any(iou(pbox, ob) > 0.3 for _, _, ob in gt_other):
                        fp_other += 1
                    else:
                        fp_bg += 1
            for j, (_, _, gkpt) in enumerate(gt_b3):
                is_tp = j in matched_gt
                if not is_tp:
                    fn_b3 += 1
                gk_c = s3d.canonicalize_armor_kpts(gkpt)
                diag = float(np.linalg.norm(gk_c[2] - gk_c[0]))
                db = "<35" if diag < 35 else ("35-65" if diag < 65 else ("65-110" if diag < 110 else ">110"))
                diag_buckets[db][0] += 1
                if is_tp:
                    diag_buckets[db][1] += 1
                pnp = s3d.solve_armor_pnp(gk_c, w, h)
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
    nme = np.array(tp_nmes) if tp_nmes else np.array([999.0])
    ec = np.array(tp_canon_errs) if tp_canon_errs else np.array([999.0])
    nmec = np.array(tp_canon_nmes) if tp_canon_nmes else np.array([999.0])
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
        "nme_mean_pct": round(float(nme.mean() * 100), 2),
        "nme_median_pct": round(float(np.median(nme) * 100), 2),
        "canon_kpt_err_mean": round(float(ec.mean()), 2),
        "canon_kpt_err_median": round(float(np.median(ec)), 2),
        "canon_pck2": round(float((ec <= 2.0).mean() * 100), 1),
        "canon_pck5": round(float((ec <= 5.0).mean() * 100), 1),
        "canon_pck10": round(float((ec <= 10.0).mean() * 100), 1),
        "canon_nme_mean_pct": round(float(nmec.mean() * 100), 2),
        "canon_nme_median_pct": round(float(np.median(nmec) * 100), 2),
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
            "workers": args.workers,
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
            "cache": args.cache,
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
    if args.eval_legacy_val:
        legacy_ds = EXP_V1 / "ds_pure_synth_1000"
        if (legacy_ds / "data.yaml").exists():
            legacy_runner = DualPoseValidator(
                args={
                    "model": str(best_pt),
                    "data": str(legacy_ds / "data.yaml"),
                    "imgsz": args.imgsz,
                    "batch": 1,
                    "device": 0,
                    "plots": False,
                    "verbose": False,
                }
            )
            l_metrics = legacy_runner(model=str(best_pt))
            result["legacy_val_1000"] = {
                "box_mAP50": round(float(l_metrics.get("metrics/mAP50(B)", 0.0)), 4),
                "box_mAP50_95": round(float(l_metrics.get("metrics/mAP50-95(B)", 0.0)), 4),
                "pose_mAP50": round(float(l_metrics.get("metrics/mAP50(P)", 0.0)), 4),
                "pose_mAP50_95": round(float(l_metrics.get("metrics/mAP50-95(P)", 0.0)), 4),
                "real_b3r3_eval": zse.eval_real_b3r3(eval_m, legacy_ds / "images/val", legacy_ds / "labels/val", imgsz=args.imgsz),
                "diagnostic": run_diagnostic(eval_m, legacy_ds / "images/val", legacy_ds / "labels/val", imgsz=args.imgsz),
            }
            del legacy_runner
    summary_out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\n================ {run_name} SUMMARY ================")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if getattr(args, "notify", False):
        try:
            import notify_email

            b3 = result.get("real_b3r3_eval", {})
            notify_email.send_email(
                subject=f"[armor_learning] 训练完成: {run_name}",
                body=(
                    f"Run: {run_name}\n"
                    f"Dataset: {args.ds_name}\n"
                    f"Epochs: {args.epochs}, ImgSz: {args.imgsz}, Batch: {args.batch}, Opt: {args.optimizer}\n"
                    f"Elapsed: {elapsed_min} min\n"
                    f"Box mAP50 / 50-95: {result['box_mAP50']} / {result['box_mAP50_95']}\n"
                    f"Pose mAP50 / 50-95: {result['pose_mAP50']} / {result['pose_mAP50_95']}\n"
                    f"B3/R3 P/R/F1: {b3.get('precision')} / {b3.get('recall')} / {b3.get('f1')} (FP={b3.get('fp')})\n"
                    f"Summary: {summary_out}\n"
                ),
                quiet_if_unconfigured=True,
            )
        except Exception as exc:
            print(f"[train] WARN: email notify failed: {exc}")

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
    p_prep.add_argument("--max-ar", type=float, default=3.0, help="过滤疑似大装甲板的最大宽高比 w/h")
    p_prep.add_argument("--no-ar-filter", action="store_true", help="禁用 W/H 宽高比过滤 (PlanA3 大小板共存推荐)")
    p_prep.add_argument("--max-pitch", type=float, default=32.0, help="过滤异常 PnP 俯仰角 |pitch| 上限 (度)")
    p_prep.add_argument("--allow-repeat", action="store_true", help="干净唯一帧不足时允许新随机化二次采样补足数量")
    p_prep.add_argument("--off-prob", type=float, default=0.10)
    p_prep.add_argument("--roll-max", type=float, default=28.0, help="free_pose/rmuc 最大 |roll| 角度 (度); >28 时全域均匀采样 [-roll_max, roll_max]")
    p_prep.add_argument("--no3-prob", type=float, default=0.40, help="3 号步兵采样占比 (默认 0.40；Plan A 建议 0.28)")
    p_prep.add_argument("--uniform-7cls", action="store_true", help="对全 7 类 {0,1,2,3,4,5,6} (含 1 号英雄) 等概率均匀采样")
    p_prep.add_argument("--boost-hard", action="store_true", help="加密 >45° 大侧角、>110px 近距过曝大板、<35px 小目标及 no2/outpost")
    p_prep.add_argument("--rmuc-bg-dir", type=str, default="", help="Track C 反事实 RMUC Mode B 背景目录 (严禁含 val)")
    p_prep.add_argument("--n-rmuc-pos", type=int, default=0, help="Track C 反事实 RMUC 正样本数量")
    p_prep.add_argument("--seed", type=int, default=42)

    p_comp = sub.add_parser("composite")
    p_comp.add_argument("--exp-root", type=str, default=str(EXP_V2))
    p_comp.add_argument("--ds-name", type=str, default="ds_pure_synth_v2_1500")
    p_comp.add_argument("--degrade-v3", action="store_true")
    p_comp.add_argument("--degrade-v3b", action="store_true")
    p_comp.add_argument("--plan-a3", action="store_true", help="启用 PlanA3 光学/对比度/电光青蓝灯条/放松光晕掩码")
    p_comp.add_argument("--full-dr", action="store_true", help="启用全域暗场/高增益/过曝白芯与更宽 AWB 域随机化")
    p_comp.add_argument("--hikrobot-cam", action="store_true", help="启用 HikRobot 全局快门 BayerRG8 + 径向畸变(同步映射KP) + 连续AWB")
    p_comp.add_argument("--hikrobot-prob", type=float, default=1.0, help="应用 HikRobot ISP 管线的概率 (默认 1.0；PlanA3 扩域建议 0.55)")
    p_comp.add_argument("--clean-val", action="store_true", help="验证集剔除 1 号与大装甲板目标")
    p_comp.add_argument("--val-max-ar", type=float, default=3.0)
    p_comp.add_argument("--no-ar-filter", action="store_true", help="禁用验证集 W/H 宽高比过滤")
    p_comp.add_argument("--neg-ratio", type=float, default=0.0, help="按正样本数比例加入纯背景负样本 (如 0.15)")
    p_comp.add_argument("--neg-count", type=int, default=0, help="显式指定纯背景负样本数量，覆盖 --neg-ratio")
    p_comp.add_argument("--neg-bg-dirs", nargs="*", default=[], help="外部/场馆无装甲板背景目录，支持 path、tag=path 或 tag=path:count")
    p_comp.add_argument("--no-erased-neg", action="store_true", help="禁止回退使用已擦除的 XJTLU 底图作为负样本 (杜绝漏标污染)")
    p_comp.add_argument("--notify", action="store_true", help="合成完成后发送邮件通知 (配置来自 gitignored .notify.env)")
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
    p_tr.add_argument("--workers", type=int, default=4)
    p_tr.add_argument("--cache", type=str, default="ram")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--run-name", type=str, default="PureSynth_v2_fixflip_SGD")
    p_tr.add_argument("--optimizer", type=str, default="SGD")
    p_tr.add_argument("--fliplr", type=float, default=0.0)
    p_tr.add_argument("--flipud", type=float, default=0.0)
    p_tr.add_argument("--val", action=argparse.BooleanOptionalAction, default=True)
    p_tr.add_argument("--eval-legacy-val", action="store_true", help="训练后额外在旧版 1000 张 val 上评测以对比历史实验")
    p_tr.add_argument("--notify", action="store_true", help="训练完成后发送邮件通知 (配置来自 gitignored .notify.env)")
    p_tr.add_argument("--save-summary", type=str, default="")

    args = p.parse_args()
    if getattr(args, "no_ar_filter", False):
        if hasattr(args, "max_ar"):
            args.max_ar = 99.0
    if args.cmd == "prepare":
        prepare(args)
    elif args.cmd == "composite":
        composite(args)
    elif args.cmd == "train":
        train(args)


if __name__ == "__main__":
    main()
