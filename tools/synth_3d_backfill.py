#!/usr/bin/env python3
"""物理参数驱动的 3D 位姿种子提取与光学退化 Alpha 合成工具。

两阶段用法:
  1) 提取种子并擦除原装甲板:
     python3 tools/synth_3d_backfill.py prepare --out tmp/backfill_3d_check --num 60
  2) 调用 Blender 渲染完成后，执行光学退化与 Alpha 合成:
     python3 tools/synth_3d_backfill.py composite --out tmp/backfill_3d_check
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "thirdparty" / "ArmorDatasetConverter"))

from armor.homography import plane_corners, solve_homography  # noqa: E402
from armor.synth import PlateSynth  # noqa: E402

# 与 blender/armor_A_B1_red.blend 中 4 个 Armor.KP.* 空物体精确一致的物理尺寸 (米，仅小装甲板)
ARMOR_KP_W = 0.135000
ARMOR_KP_H = 0.055591

# XJTLU 数据集中已知的 1 号与大装甲板帧号区间 (来自 readme.txt)
SKIP_ID_RANGES = ((2597, 2948), (3181, 3599))


def is_skip_frame_id(stem: str) -> bool:
    if not stem.isdigit():
        return False
    fid = int(stem)
    return any(lo <= fid <= hi for lo, hi in SKIP_ID_RANGES)


def canonicalize_armor_kpts(kpts: np.ndarray) -> np.ndarray:
    """将任意顺序的 4 个装甲板角点规范化为标准逆时针 [lt, lb, rb, rt]（图像系 x 向右、y 向下）。"""
    pts = np.asarray(kpts, dtype=np.float64).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ring = pts[np.argsort(-angles)]

    def horiz_ratio(i: int, j: int, k: int, l: int) -> float:
        e1 = ring[j] - ring[i]
        e2 = ring[l] - ring[k]
        num = abs(float(e1[0])) + abs(float(e2[0]))
        den = float(np.linalg.norm(e1)) + float(np.linalg.norm(e2))
        return num / max(den, 1e-6)

    if horiz_ratio(0, 1, 2, 3) <= horiz_ratio(1, 2, 3, 0):
        idx_a, idx_b = (0, 1), (2, 3)
    else:
        idx_a, idx_b = (1, 2), (3, 0)

    if ring[list(idx_a), 0].mean() <= ring[list(idx_b), 0].mean():
        left_idx = idx_a
    else:
        left_idx = idx_b

    lt_pos = left_idx[0] if ring[left_idx[0], 1] <= ring[left_idx[1], 1] else left_idx[1]
    order = [(lt_pos + k) % 4 for k in range(4)]
    return ring[order]


def armor_aspect_ratio(kpts_px: np.ndarray) -> float:
    """计算 4 角点 (lt, lb, rb, rt) 的宽高比 w/h。"""
    k = canonicalize_armor_kpts(kpts_px)
    w_px = 0.5 * (np.linalg.norm(k[3] - k[0]) + np.linalg.norm(k[2] - k[1]))
    h_px = 0.5 * (np.linalg.norm(k[1] - k[0]) + np.linalg.norm(k[2] - k[3]))
    return float(w_px / max(h_px, 1e-6))


def parse_xjtlu_label(lbl_path: Path, classes: list[str]) -> list[dict]:
    objs = []
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 13:
            continue
        cid = int(parts[0])
        cname = classes[cid]
        kpts = np.array([float(x) for x in parts[5:13]], dtype=np.float64).reshape(4, 2)
        kpts = canonicalize_armor_kpts(kpts)
        objs.append({"class": cname, "kpts_norm": kpts})
    return objs


def estimate_camera_intrinsics(w: int, h: int) -> tuple[float, float, float, float]:
    """按典型 RoboMaster 工业相机水平视场角 (~55 deg) 估算内参。"""
    fx = float(w) * 0.96
    fy = fx
    cx = float(w) * 0.5
    cy = float(h) * 0.5
    return fx, fy, cx, cy


def solve_armor_pnp(kpts_px: np.ndarray, w: int, h: int) -> dict | None:
    """用 4 角点 (lt, lb, rb, rt) 求解小装甲板 6-DoF 位姿 (OpenCV 相机坐标系)。"""
    fx, fy, cx, cy = estimate_camera_intrinsics(w, h)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    hw = ARMOR_KP_W * 0.5
    hh = ARMOR_KP_H * 0.5
    # Armor Frame: +X 右, +Y 下, +Z 指向装甲板背面
    obj_pts = np.array(
        [
            [-hw, -hh, 0.0],  # lt
            [-hw, +hh, 0.0],  # lb
            [+hw, +hh, 0.0],  # rb
            [+hw, -hh, 0.0],  # rt
        ],
        dtype=np.float64,
    )
    img_pts = canonicalize_armor_kpts(kpts_px)

    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3)
    # 过滤掉深度异常或背面朝向相机的退化解
    if t[2] < 0.25 or t[2] > 12.0 or R[2, 2] <= 0.15:
        return None

    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, None)
    reproj_err = float(np.linalg.norm(proj.reshape(4, 2) - img_pts, axis=1).mean())
    if reproj_err > 6.0:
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


def estimate_optical_seeds(img: np.ndarray, kpts_px: np.ndarray, sample_stats: dict) -> dict:
    """从真实背景与装甲板邻域提取光照、色温、曝光、模糊度与噪声物理参数。"""
    h, w = img.shape[:2]
    x0, y0 = kpts_px.min(axis=0)
    x1, y1 = kpts_px.max(axis=0)
    bw, bh = max(x1 - x0, 8.0), max(y1 - y0, 8.0)

    # 1. 取装甲板外扩环带估计局部环境底光与色温
    rx0 = max(0, int(x0 - bw * 1.2))
    ry0 = max(0, int(y0 - bh * 1.2))
    rx1 = min(w, int(x1 + bw * 1.2))
    ry1 = min(h, int(y1 + bh * 1.2))
    roi = img[ry0:ry1, rx0:rx1]

    # 用 sample_stats 的暗区均值作为局部环境底光基准 (BGR -> RGB)
    dark_bgr = np.asarray(sample_stats["mean"], dtype=np.float64)
    dark_std = np.sqrt(np.maximum(np.asarray(sample_stats["var"], dtype=np.float64), 1.0))

    # 排除过曝像素后的邻域中灰亮度与色偏
    roi_f = roi.astype(np.float64)
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float64)
    non_sat = roi_gray < 210
    if non_sat.sum() >= 32:
        med_bgr = np.percentile(roi_f[non_sat], 55, axis=0)
        p90_gray = float(np.percentile(roi_gray[non_sat], 90))
    else:
        med_bgr = dark_bgr.copy()
        p90_gray = float(np.mean(dark_bgr))

    # 将 sRGB 色偏温和归一到白平衡 tint，避免过饱和
    rgb_med = np.array([med_bgr[2], med_bgr[1], med_bgr[0]], dtype=np.float64) + 8.0
    rgb_tint = rgb_med / max(float(rgb_med.mean()), 1.0)
    rgb_tint = np.clip(0.5 + 0.5 * rgb_tint, 0.72, 1.35)

    # 2. 从全图非过曝区域估计主光方位角 (左/右、上/下亮度梯度)
    full_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    left_m = float(full_gray[:, : w // 2].mean())
    right_m = float(full_gray[:, w // 2 :].mean())
    top_m = float(full_gray[: h // 2, :].mean())
    bot_m = float(full_gray[h // 2 :, :].mean())
    key_azim = float(np.clip((right_m - left_m) / max(left_m + right_m, 10.0) * 1.8, -0.9, 0.9))
    key_elev = float(np.clip(0.55 + (top_m - bot_m) / max(top_m + bot_m, 10.0) * 0.8, 0.2, 1.1))

    # 3. 估算板面目标亮度与 Blender 曝光值
    # 真实低曝场地 p90_gray ~ 25-60 -> exposure ~ -4.0..-2.8；明亮实验室 p90_gray ~ 120-200 -> -2.0..-1.0
    ambient_luma = float(np.clip(np.mean(dark_bgr), 4.0, 140.0))
    light_scale = float(np.clip((p90_gray / 65.0) ** 1.15, 0.18, 2.4))
    exposure = float(np.clip(-4.3 + 2.2 * math.log2(max(p90_gray, 15.0) / 22.0) * 0.45, -4.4, -1.2))

    # 4. 估算镜头 PSF 模糊度 (基于邻域边缘梯度锐度与装甲板尺寸)
    lap_var = float(cv2.Laplacian(roi_gray, cv2.CV_64F).var())
    # lap_var 越低，图像越糊；典型 blur_sigma 在 0.35 ~ 1.35 px
    blur_sigma = float(np.clip(1.45 - 0.16 * math.log1p(max(lap_var, 1.0)), 0.35, 1.35))

    # 5. 目标板面灰度参考与局部黑电平/白平衡估计 (消除暗部死黑与色偏不匹配)
    target_plate_luma = float(np.clip(ambient_luma * 1.15 + 0.20 * p90_gray, 14.0, 115.0))
    # 局部暗部黑电平 (BGR): 用 sample_stats 的暗区均值与 ROI 低分位数融合
    roi_p15_bgr = np.percentile(roi_f, 15, axis=(0, 1)) if roi.size > 0 else dark_bgr
    black_level_bgr = np.clip(0.55 * dark_bgr + 0.45 * roi_p15_bgr, 2.0, 75.0)
    # 局部白平衡色偏 (BGR 归一化到均值为 1，保留真实赛场紫/蓝/暖黄偏色)
    wb_raw = med_bgr + 10.0
    wb_bgr = np.clip(wb_raw / max(float(wb_raw.mean()), 1.0), 0.60, 1.55)

    return {
        "ambient_rgb": [round(float(x), 4) for x in rgb_tint],
        "ambient_luma": round(ambient_luma, 2),
        "p90_gray": round(p90_gray, 2),
        "light_scale": round(light_scale, 3),
        "exposure": round(exposure, 3),
        "key_azim": round(key_azim, 3),
        "key_elev": round(key_elev, 3),
        "blur_sigma": round(blur_sigma, 3),
        "noise_std_bgr": [round(float(x), 2) for x in np.clip(dark_std, 1.2, 16.0)],
        "target_plate_luma": round(target_plate_luma, 2),
        "black_level_bgr": [round(float(x), 2) for x in black_level_bgr],
        "wb_bgr": [round(float(x), 4) for x in wb_bgr],
    }


def _compute_ring_dark_stats(img: np.ndarray, quad_px: np.ndarray) -> dict:
    """当 PlateSynth 采样失败时，从目标外扩暗区环带估计兜底色彩均值与方差。"""
    h, w = img.shape[:2]
    x0, y0 = np.maximum(np.floor(quad_px.min(axis=0)).astype(int) - 18, 0)
    x1, y1 = np.minimum(np.ceil(quad_px.max(axis=0)).astype(int) + 18, [w, h])
    roi = img[y0:y1, x0:x1]
    if roi.size == 0:
        return {"mean": [20.0, 20.0, 20.0], "var": [16.0, 16.0, 16.0]}
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(quad_px - np.array([x0, y0])).astype(np.int32), 255)
    ring = roi[mask == 0]
    if ring.shape[0] < 16:
        ring = roi.reshape(-1, 3)
    luma = ring.mean(axis=1)
    cutoff = np.percentile(luma, 50)
    dark = ring[luma <= cutoff]
    if dark.shape[0] < 8:
        dark = ring
    return {
        "mean": [float(x) for x in dark.mean(axis=0)],
        "var": [float(max(v, 4.0)) for v in dark.var(axis=0)],
    }


def erase_armor_with_platesynth(
    synth: PlateSynth,
    img: np.ndarray,
    kpts_px: np.ndarray,
    fill_w: float = 0.184,
    fill_h: float = 0.156,
) -> tuple[np.ndarray, dict] | None:
    """复用 PlateSynth 采样统计，并用扩框多尺度 Inpaint 无伪影擦除完整小装甲板外壳与数字。"""
    spec = synth.config["plate_types"]["small"]
    samp_w = float(spec["sample"]["width"])
    samp_h = float(spec["sample"]["height"])
    orig_w = ARMOR_KP_W
    orig_h = ARMOR_KP_H

    k_canon = canonicalize_armor_kpts(kpts_px)
    H = solve_homography(plane_corners(orig_w * 0.5, orig_h * 0.5), k_canon)
    w_px = 0.5 * (np.linalg.norm(k_canon[3] - k_canon[0]) + np.linalg.norm(k_canon[2] - k_canon[1]))
    h_px = 0.5 * (np.linalg.norm(k_canon[1] - k_canon[0]) + np.linalg.norm(k_canon[2] - k_canon[3]))
    if w_px < 4.0 or h_px < 2.0:
        return None
    ppm_w = float(w_px) / orig_w
    ppm_h = float(h_px) / orig_h
    sample_target = synth._target(H, ppm_w, ppm_h, samp_w, samp_h)
    fill_target = cv2.perspectiveTransform(
        plane_corners(fill_w * 0.5, fill_h * 0.5).reshape(1, 4, 2).astype(np.float64),
        H,
    ).reshape(4, 2)

    stats = synth._sample(img, sample_target)
    if stats is None or not np.isfinite(stats["mean"]).all():
        stats = _compute_ring_dark_stats(img, fill_target)

    # 小目标易出现运动模糊拖影溢出灯条外缘，适当加宽水平擦除框
    w_px_est = float(w_px)
    if w_px_est < 60.0 and fill_w < 0.205:
        fill_w = 0.208
        fill_h = max(fill_h, 0.168)
        fill_target = cv2.perspectiveTransform(
            plane_corners(fill_w * 0.5, fill_h * 0.5).reshape(1, 4, 2).astype(np.float64),
            H,
        ).reshape(4, 2)

    # 在紧密 ROI 内执行扩框低频暗区修复，消除斜向拉伸条纹与数字上下缘残留
    h, w = img.shape[:2]
    fx0, fy0 = fill_target.min(axis=0)
    fx1, fy1 = fill_target.max(axis=0)
    span = max(fx1 - fx0, fy1 - fy0, 16.0)
    pad = int(np.clip(span * 0.28, 10, 64))
    rx0 = max(0, int(math.floor(fx0)) - pad)
    ry0 = max(0, int(math.floor(fy0)) - pad)
    rx1 = min(w, int(math.ceil(fx1)) + pad)
    ry1 = min(h, int(math.ceil(fy1)) + pad)
    if rx1 <= rx0 + 2 or ry1 <= ry0 + 2:
        return None

    roi = img[ry0:ry1, rx0:rx1]
    rh, rw = roi.shape[:2]
    mask = np.zeros((rh, rw), dtype=np.uint8)
    poly = np.round(fill_target - np.array([rx0, ry0], dtype=np.float64)).astype(np.int32)
    cv2.fillConvexPoly(mask, poly, 255)
    if int(mask.sum()) == 0:
        return img.copy(), stats

    dil_k = max(3, int(round(span * 0.03)) | 1)
    mask_dil = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)))

    # 基于外扩暗区环带估计底色（避开 PlateSynth._sample 在小/糊装甲板上误采白数字/灯条高光）
    ring_k = max(9, int(round(span * 0.24)) | 1)
    ring_outer = cv2.dilate(mask_dil, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_k, ring_k)))
    ring_mask = (ring_outer > 0) & (mask_dil == 0)
    ring_px = roi[ring_mask].astype(np.float32)
    sample_bgr = np.clip(np.asarray(stats["mean"], dtype=np.float32), 0.0, 255.0)
    base_bgr = sample_bgr
    ring_hi = float(base_bgr.mean()) + 20.0
    if ring_px.shape[0] >= 24:
        luma = ring_px.mean(axis=1)
        lo_cut = float(np.percentile(luma, 5))
        hi_cut = float(np.percentile(luma, 45))
        dark_ring = ring_px[(luma >= lo_cut) & (luma <= hi_cut)]
        if dark_ring.shape[0] >= 10:
            ring_med = np.median(dark_ring, axis=0)
            ring_var = np.maximum(np.var(dark_ring, axis=0), 4.0)
            base_bgr = ring_med
            # 若 PlateSynth 采样明显过亮（落入数字/光晕），用暗区环带统计兜底
            if float(sample_bgr.mean()) > float(ring_med.mean()) + 22.0:
                stats = {
                    "mean": [float(x) for x in ring_med],
                    "var": [float(v) for v in ring_var],
                }
        ring_hi = float(np.percentile(luma, 60))

    # 先将掩码内与周围高光像素替换为暗区底色，再用归一化高斯卷积平滑过渡（避免 X 形伪影或红/橙溢色）
    roi_f = roi.astype(np.float32)
    roi_luma = roi_f.mean(axis=2)
    valid_mask = (mask_dil == 0) & (roi_luma <= max(ring_hi, float(base_bgr.mean()) + 16.0))
    pre_fill = roi_f.copy()
    pre_fill[~valid_mask] = base_bgr

    max_dim = max(rh, rw)
    if max_dim > 160:
        sc = 160.0 / float(max_dim)
        sw = max(8, int(round(rw * sc)))
        sh = max(8, int(round(rh * sc)))
        pf_s = cv2.resize(pre_fill, (sw, sh), interpolation=cv2.INTER_AREA)
        mk_s = cv2.resize(valid_mask.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        k_s = max(7, int(round(max(sw, sh) * 0.24)) | 1)
        num = cv2.GaussianBlur(pf_s * mk_s[:, :, None], (k_s, k_s), 0.0)
        den = cv2.GaussianBlur(mk_s, (k_s, k_s), 0.0)[:, :, None]
        bg_s = np.where(den > 1e-4, num / np.maximum(den, 1e-4), base_bgr.reshape(1, 1, 3))
        bg_smooth = cv2.resize(bg_s, (rw, rh), interpolation=cv2.INTER_LINEAR)
    else:
        mk_f = valid_mask.astype(np.float32)
        k_f = max(7, int(round(span * 0.28)) | 1)
        num = cv2.GaussianBlur(pre_fill * mk_f[:, :, None], (k_f, k_f), 0.0)
        den = cv2.GaussianBlur(mk_f, (k_f, k_f), 0.0)[:, :, None]
        bg_smooth = np.where(den > 1e-4, num / np.maximum(den, 1e-4), base_bgr.reshape(1, 1, 3))

    # 小目标多用平滑邻域渐变避免出现方形贴片，大目标保留更多暗区中值压制发光光晕
    w_base = 0.25 if span < 80.0 else 0.45
    inpainted = w_base * base_bgr.reshape(1, 1, 3) + (1.0 - w_base) * bg_smooth

    # 匹配外围暗区传感器噪点，避免修复块过于光滑
    noise_std = np.clip(np.sqrt(np.maximum(np.asarray(stats["var"], dtype=np.float32), 1.0)) * 0.40, 0.8, 4.5)
    seed_val = int(round(abs(float(k_canon[0, 0]) * 13.0 + float(k_canon[0, 1]) * 31.0))) & 0x7FFFFFFF
    local_rng = np.random.default_rng(seed_val)
    noise = local_rng.normal(0.0, noise_std, size=inpainted.shape).astype(np.float32)
    fill_f = np.clip(inpainted + noise, 0.0, 255.0)

    # 掩码核心区已由 mask_dil 扩出，直接用柔和羽化过渡消除双层折痕感
    feather_k = max(5, int(round(span * 0.10)) | 1)
    alpha = cv2.GaussianBlur(mask_dil.astype(np.float32) / 255.0, (feather_k, feather_k), 0.0)[:, :, None]
    out = img.copy()
    blended = roi_f * (1.0 - alpha) + fill_f * alpha
    out[ry0:ry1, rx0:rx1] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return out, stats


def prepare_seeds(args):
    xjtlu_dir = Path(args.xjtlu_dir).resolve()
    out_dir = Path(args.out).resolve()
    bg_dir = out_dir / "erased_bg"
    bg_dir.mkdir(parents=True, exist_ok=True)

    classes = (xjtlu_dir / "classes.txt").read_text().splitlines()
    rng = random.Random(args.seed)

    # 仅挑选不含 B3/R3、不含 1 号 (B1/R1) 且非大装甲板帧的小装甲板真实图作为背景供体
    off_prob = float(getattr(args, "off_prob", 0.10))
    donors = []
    for lbl_p in sorted((xjtlu_dir / "labels").glob("*.txt")):
        if is_skip_frame_id(lbl_p.stem):
            continue
        img_p = xjtlu_dir / "images" / f"{lbl_p.stem}.jpg"
        if not img_p.exists():
            continue
        objs = parse_xjtlu_label(lbl_p, classes)
        if not objs:
            continue
        cnames = {o["class"] for o in objs}
        if "B3" in cnames or "R3" in cnames or "B1" in cnames or "R1" in cnames:
            continue
        donors.append((img_p, objs))

    rng.shuffle(donors)

    # 占位 paste_fn，仅复用 PlateSynth 的采样与擦除逻辑
    synth = PlateSynth(lambda a, c: None, seed=args.seed)
    items = []

    for img_p, objs in donors:
        if len(items) >= args.num:
            break
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        h, w = im.shape[:2]

        # 对整张图上所有装甲板先采样统计，再统一擦除并求解 PnP 位姿
        erased = im.copy()
        armors_meta = []
        valid_frame = True

        for obj in objs:
            kpts_px = obj["kpts_norm"] * np.array([w, h], dtype=np.float64)
            # 过滤过小或贴边装甲板
            diag = float(np.linalg.norm(kpts_px[2] - kpts_px[0]))
            if diag < 22.0:
                valid_frame = False
                break
            if armor_aspect_ratio(kpts_px) > 3.0:
                valid_frame = False
                break
            pnp = solve_armor_pnp(kpts_px, w, h)
            if pnp is None:
                valid_frame = False
                break

            res = erase_armor_with_platesynth(synth, erased, kpts_px)
            if res is None:
                valid_frame = False
                break
            erased, stats = res

            optical = estimate_optical_seeds(im, kpts_px, stats)
            if rng.random() < off_prob:
                target_color = 2  # 2=gray (不发光/熄灭状态)
            else:
                target_color = 0 if obj["class"].startswith("R") else 1
            armors_meta.append(
                {
                    "orig_class": obj["class"],
                    "target_color": target_color,  # 0=red, 1=blue, 2=gray(off)
                    "orig_kpts_px": kpts_px.tolist(),
                    "pnp": pnp,
                    "optical": optical,
                }
            )

        if not valid_frame or not armors_meta:
            continue

        bg_name = f"bg_{img_p.stem}.png"
        cv2.imwrite(str(bg_dir / bg_name), erased)
        items.append(
            {
                "id": img_p.stem,
                "orig_img": str(img_p),
                "erased_bg": str(bg_dir / bg_name),
                "width": w,
                "height": h,
                "armors": armors_meta,
            }
        )

    manifest = {"count": len(items), "items": items}
    (out_dir / "seeds_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[prepare_3d_seeds] Prepared {len(items)} frames -> {out_dir / 'seeds_manifest.json'}")


def _motion_blur_kernel(length: int, angle_deg: float) -> np.ndarray:
    """生成 2D 方向性线性运动模糊核。"""
    k = max(3, int(length) | 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, M, (k, k), flags=cv2.INTER_LINEAR)
    s = float(kernel.sum())
    return kernel / s if s > 1e-6 else kernel


def _degrade_fg_v3(
    fg_bgr: np.ndarray,
    alpha: np.ndarray,
    armor_diag: float,
    base_sigma: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """v3 强化模糊与低清退化：方向性运动拖影 + 散焦模糊 + 低清下采样回放。"""
    h, w = fg_bgr.shape[:2]

    # A. 低清缩放退化 (40% 概率：先缩小再放大，抹平 CG 过锐高频)
    if rng.random() < 0.40:
        scale = float(rng.uniform(0.38, 0.78))
        sw = max(16, int(round(w * scale)))
        sh = max(16, int(round(h * scale)))
        fg_bgr = cv2.resize(fg_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        fg_bgr = cv2.resize(fg_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)

    # B. 方向性 2D 运动模糊 (50% 概率：模拟云台横扫/小陀螺拖影)
    if rng.random() < 0.50:
        max_len = int(np.clip(armor_diag * 0.14, 3, 13))
        if max_len >= 3:
            klen = int(rng.integers(3, max_len + 1))
            # 70% 偏水平甩动 (±28°)，30% 任意方向
            if rng.random() < 0.70:
                ang = float(rng.uniform(-28.0, 28.0))
            else:
                ang = float(rng.uniform(0.0, 180.0))
            kern = _motion_blur_kernel(klen, ang)
            fg_bgr = cv2.filter2D(fg_bgr, -1, kern, borderType=cv2.BORDER_REPLICATE)
            alpha = cv2.filter2D(alpha, -1, kern, borderType=cv2.BORDER_REPLICATE)

    # C. 光学散焦 / 镜头 PSF 模糊 (总是施加基础 PSF，40% 概率叠加更强散焦)
    sigma = base_sigma * float(rng.uniform(0.95, 1.55))
    if rng.random() < 0.40:
        extra = float(np.clip(armor_diag * rng.uniform(0.015, 0.042), 0.7, 2.8))
        sigma = math.hypot(sigma, extra)
    if sigma > 0.2:
        fg_bgr = cv2.GaussianBlur(fg_bgr, (0, 0), sigmaX=sigma)
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=max(sigma * 0.85, 0.55))

    return fg_bgr, np.clip(alpha, 0.0, 1.0)


def _degrade_fg_v3b(
    fg_bgr: np.ndarray,
    alpha: np.ndarray,
    armor_diag: float,
    base_sigma: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """v3b 去拉伸版：无缩放回放、无方向性拉糊，保护灯条特征，仅用清晰/轻中度各向同性模糊做随机化。"""
    # 55% 清晰（锐利灯条+数字），30% 轻模糊，15% 中度模糊（肉眼可分辨清晰/模糊差异且灯条与数字仍清晰可辨）
    r = rng.random()
    if r < 0.55:
        sigma = float(np.clip(base_sigma * rng.uniform(0.55, 0.90), 0.15, 0.55))
    elif r < 0.85:
        sigma = float(rng.uniform(0.55, 0.90))
    else:
        sigma = float(rng.uniform(0.90, 1.25))

    # 仅对极小目标做上限保护（绝不随大目标 diag 放大，避免抹除灯条宽度特征）
    size_cap = max(0.70, float(armor_diag) * 0.022)
    sigma = min(sigma, size_cap)

    if sigma > 0.15:
        fg_bgr = cv2.GaussianBlur(fg_bgr, (0, 0), sigmaX=sigma)
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=max(sigma * 0.65, 0.35))

    return fg_bgr, np.clip(alpha, 0.0, 1.0)


def post_composite_degrade_v3(
    comp_bgr: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """贴合后的整图联合退化：统一前景与背景的微噪声、轻微全图抖动与 JPEG 压缩块感。"""
    out = comp_bgr.astype(np.float32)
    # 1. 18% 概率叠加轻微整图光学柔化，统一前景与背景的锐度上限
    if rng.random() < 0.18:
        s = float(rng.uniform(0.45, 1.10))
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=s)
    # 2. 统一传感器微粒噪点（极轻，避免破坏原图质量，同时消除贴片边界颗粒度差异）
    g_std = float(rng.uniform(0.8, 2.8))
    out = out + rng.normal(0.0, g_std, size=out.shape).astype(np.float32)
    out_u8 = np.clip(out, 0.0, 255.0).astype(np.uint8)
    # 3. 中低码率 JPEG 质量采样 (48-88)，让前景与背景共享一致的压缩伪影
    jpeg_q = int(rng.integers(48, 89))
    return out_u8, jpeg_q


def apply_hikrobot_pipeline(
    img_bgr: np.ndarray,
    kpts_list_norm: list,
    rng: np.random.Generator,
    dist_prob: float = 0.45,
    defocus_prob: float = 0.35,
    awb_jitter: float = 0.06,
) -> tuple[np.ndarray, list]:
    """模拟 thirdparty/hikrobot 实机全局快门成像链路 (无 rolling shutter)：
    径向畸变 (同步映射 4 点 GT) -> 轻微散焦 -> BayerRG8 双线性解码 -> 连续 AWB 增益抖动。
    """
    h, w = img_bgr.shape[:2]
    out = img_bgr
    out_kpts = [list(map(list, kp)) for kp in kpts_list_norm]

    # 1. 轻微径向畸变 (k1, k2) 与 4 点 GT 同步精确映射
    if rng.random() < dist_prob:
        k1 = float(rng.uniform(-0.18, 0.08))
        k2 = float(rng.uniform(-0.04, 0.04))
        cx, cy = w * 0.5, h * 0.5
        f = max(w, h) * 0.85
        # 构造逆向映射表: 目标畸变像素 (u_d, v_d) -> 源理想像素 (u_u, v_u)
        xs = (np.arange(w, dtype=np.float32) - cx) / f
        ys = (np.arange(h, dtype=np.float32) - cy) / f
        xg, yg = np.meshgrid(xs, ys)
        # 6 次不动点迭代求精确逆映射，将角落误差从 ~2.4px 压至 <0.001px (实测 0.0004px)
        xu = xg.copy()
        yu = yg.copy()
        for _ in range(6):
            r2 = xu * xu + yu * yu
            denom = np.clip(1.0 + k1 * r2 + k2 * r2 * r2, 0.70, 1.35)
            xu = xg / denom
            yu = yg / denom
        map_x = xu * f + cx
        map_y = yu * f + cy
        out = cv2.remap(out, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # 同步将归一化 4 角点 GT 从理想像素正向映射到畸变后像素
        new_kpts = []
        for kp in out_kpts:
            nk = []
            for p in kp:
                xu = (float(p[0]) * w - cx) / f
                yu = (float(p[1]) * h - cy) / f
                ru2 = xu * xu + yu * yu
                s = float(np.clip(1.0 + k1 * ru2 + k2 * ru2 * ru2, 0.70, 1.35))
                ud = (xu * s * f + cx) / float(w)
                vd = (yu * s * f + cy) / float(h)
                nk.append([float(np.clip(ud, 0.0, 1.0)), float(np.clip(vd, 0.0, 1.0))])
            new_kpts.append(nk)
        out_kpts = new_kpts

    # 2. 轻微全局快门散焦 (无 rolling shutter)
    if rng.random() < defocus_prob:
        sigma = float(rng.uniform(0.35, 0.90))
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)

    # 3. 连续 AWB 轻微通道增益抖动 (BalanceWhiteAuto=CONTINUOUS)
    if awb_jitter > 0.0:
        gains = rng.uniform(1.0 - awb_jitter, 1.0 + awb_jitter, size=(1, 1, 3)).astype(np.float32)
        out = np.clip(out.astype(np.float32) * gains, 0.0, 255.0).astype(np.uint8)

    # 4. BayerRG8 -> OpenCV COLOR_BayerRG2RGB 双线性解码 (匹配 hikrobot.cpp)
    rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    h_even, w_even = (h // 2) * 2, (w // 2) * 2
    if h_even >= 2 and w_even >= 2:
        bayer = np.zeros((h_even, w_even), dtype=np.uint8)
        # BayerRG: (0,0)=R, (0,1)=G, (1,0)=G, (1,1)=B
        bayer[0::2, 0::2] = rgb[0:h_even:2, 0:w_even:2, 0]
        bayer[0::2, 1::2] = rgb[0:h_even:2, 1:w_even:2, 1]
        bayer[1::2, 0::2] = rgb[1:h_even:2, 0:w_even:2, 1]
        bayer[1::2, 1::2] = rgb[1:h_even:2, 1:w_even:2, 2]
        # OpenCV 中 COLOR_BayerRG2RGB 实际按 BGGR 解码，对 RGGB 输入直接输出 BGR（与 hikrobot.cpp 一致）
        bgr_demosaic = cv2.cvtColor(bayer, cv2.COLOR_BayerRG2RGB)
        if h_even == h and w_even == w:
            out = bgr_demosaic
        else:
            out = out.copy()
            out[:h_even, :w_even] = bgr_demosaic

    return out, out_kpts


def apply_dark_high_gain_dr(
    img_bgr: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """全域暗场 / 高增益 / 白芯过曝域随机化：
    - 对数均匀采样环境曝光倍率 [0.05, 1.15]（覆盖全黑暗室到明亮场馆）
    - 保护高亮 LED 灯条不随暗场一同熄灭，模拟低曝光下“背景极暗 + 灯条亮白芯过曝”
    - 按 1/sqrt(exp_scale) 平滑叠加传感器亮度与轻微色度噪点（匹配实机高增益）
    """
    f = img_bgr.astype(np.float32)
    log_s = float(rng.uniform(math.log(0.05), math.log(1.15)))
    exp_scale = float(math.exp(log_s))

    # 高光 LED 保护权重：暗场时背景压暗，但灯条/过曝芯保留发光动态范围
    lum = np.max(f, axis=2)
    chroma = lum - np.min(f, axis=2)
    led_w = np.clip(((lum - 145.0) / 80.0) * np.clip(chroma / 35.0 + (lum - 210.0) / 45.0, 0.0, 1.0), 0.0, 1.0)
    eff_scale = exp_scale + (1.0 - exp_scale) * (led_w * 0.90)
    out = f * eff_scale[..., None]

    # 高增益白芯轻微肩部放大，模拟暗场高增益下灯条发白削顶
    if exp_scale < 0.45 and rng.random() < 0.70:
        gain_boost = float(rng.uniform(1.05, 1.55))
        out = np.where(led_w[..., None] > 0.25, out * gain_boost, out)

    # 黑电平微扰 + 随暗场/高增益增强的传感器噪点
    if exp_scale < 0.65:
        bl = float(rng.uniform(0.0, 6.0))
        out = out + bl
        inv_s = min(1.0 / math.sqrt(max(exp_scale, 0.05)), 4.5)
        luma_std = float(rng.uniform(0.6, 2.6)) * inv_s
        luma_noise = rng.normal(0.0, luma_std, size=(out.shape[0], out.shape[1], 1)).astype(np.float32)
        chroma_noise = rng.normal(0.0, luma_std * 0.35, size=out.shape).astype(np.float32)
        out = out + luma_noise + chroma_noise

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def composite_single_frame(
    bg_bgr: np.ndarray,
    fg_rgba: np.ndarray,
    optical: dict,
    target_color: int,
    rng: np.random.Generator,
    gt_kpts_norm: list | None = None,
    degrade_v3: bool = False,
    degrade_v3b: bool = False,
    crop: dict | None = None,
    bloom_boost: bool = False,
    plan_a3: bool = False,
) -> np.ndarray:
    """将 Blender 透明背景 RGBA 渲染图经相机 ISP 随机化（白平衡/黑电平/HDR白芯Bloom/色散/PSF/噪声）合成到背景帧。"""
    if crop is not None:
        full_h, full_w = bg_bgr.shape[:2]
        cx = int(crop["x"])
        cy = int(crop["y"])
        cw = int(crop["w"])
        ch = int(crop["h"])
        fg_h, fg_w = fg_rgba.shape[:2]
        if fg_h != ch or fg_w != cw:
            cw, ch = fg_w, fg_h
        pad = 16
        rx0 = max(0, cx - pad)
        ry0 = max(0, cy - pad)
        rx1 = min(full_w, cx + cw + pad)
        ry1 = min(full_h, cy + ch + pad)
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw <= 0 or rh <= 0:
            return bg_bgr
        roi_bg = bg_bgr[ry0:ry1, rx0:rx1]
        roi_fg = np.zeros((rh, rw, 4), dtype=fg_rgba.dtype)
        dx0 = max(rx0, cx)
        dy0 = max(ry0, cy)
        dx1 = min(rx1, cx + cw)
        dy1 = min(ry1, cy + ch)
        if dx1 <= dx0 or dy1 <= dy0:
            return bg_bgr
        roi_fg[dy0 - ry0 : dy1 - ry0, dx0 - rx0 : dx1 - rx0] = fg_rgba[
            dy0 - cy : dy1 - cy, dx0 - cx : dx1 - cx
        ]
        roi_kpts = None
        if gt_kpts_norm is not None and len(gt_kpts_norm) == 4:
            roi_kpts = [
                [(float(p[0]) * full_w - rx0) / float(rw), (float(p[1]) * full_h - ry0) / float(rh)]
                for p in gt_kpts_norm
            ]
        roi_comp = composite_single_frame(
            roi_bg,
            roi_fg,
            optical,
            target_color,
            rng,
            gt_kpts_norm=roi_kpts,
            degrade_v3=degrade_v3,
            degrade_v3b=degrade_v3b,
            crop=None,
            bloom_boost=bloom_boost,
            plan_a3=plan_a3,
        )
        out = bg_bgr.copy()
        out[ry0:ry1, rx0:rx1] = roi_comp
        return out

    h, w = bg_bgr.shape[:2]
    fg_bgr = fg_rgba[:, :, :3].astype(np.float32)
    alpha = fg_rgba[:, :, 3].astype(np.float32) / 255.0

    mask = alpha > 0.05
    if not mask.any():
        return bg_bgr

    is_off = int(target_color) == 2

    # 1. 贴纸中亮区对比度对齐 + 轻微随机化，模拟不同顶灯照度下的反光动态范围
    fg_gray = cv2.cvtColor(fg_rgba[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    sticker_mask = (alpha > 0.6) & (fg_gray > 22.0) & (fg_gray < 185.0)
    if sticker_mask.sum() > 20:
        cur_p80 = float(np.percentile(fg_gray[sticker_mask], 80))
        target_p80 = float(np.clip(optical["p90_gray"] * rng.uniform(0.95, 1.30), 38.0, 215.0))
        scale = float(np.clip(target_p80 / max(cur_p80, 14.0), 0.75, 1.85))
        w_low = np.clip((fg_gray - 14.0) / 22.0, 0.0, 1.0)
        w_high = np.clip((205.0 - fg_gray) / 40.0, 0.0, 1.0)
        w_mid = (w_low * w_high)[..., None]
        fg_bgr = fg_bgr * (1.0 + (scale - 1.0) * w_mid)

    # 2. 相机白平衡色偏对齐 (保护灯条高光区，让贴纸与黑板吃进现场冷紫/暖黄色偏)
    wb_bgr = np.asarray(optical.get("wb_bgr", [1.0, 1.0, 1.0]), dtype=np.float32)
    wb_jitter = rng.uniform(0.92, 1.08, size=(3,)).astype(np.float32)
    wb_eff = np.clip(wb_bgr * wb_jitter, 0.60, 1.60)
    non_led_w = np.ones((h, w, 1), dtype=np.float32) if is_off else np.clip((195.0 - fg_gray) / 55.0, 0.0, 1.0)[..., None]
    fg_bgr = fg_bgr * (1.0 + (wb_eff[None, None, :] - 1.0) * non_led_w)

    # 3. 暗部黑电平抬升 (Black Level Lift)：plan_a3 取并集扩区间（低黑电平高对比 + 发灰旧板均保留）
    bl_bgr = np.asarray(optical.get("black_level_bgr", [8.0, 8.0, 8.0]), dtype=np.float32)
    if plan_a3:
        bl_eff = np.clip(bl_bgr * float(rng.uniform(0.25, 1.25)), 0.0, 32.0)
    else:
        bl_eff = bl_bgr * float(rng.uniform(0.75, 1.15))
    shadow_w = np.exp(-np.clip(fg_gray, 0.0, 255.0) / 48.0)[..., None]
    fg_bgr = fg_bgr + bl_eff[None, None, :] * shadow_w

    ys, xs = np.where(mask)
    armor_diag = max(math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min())), 16.0)

    # 4. HDR 过曝灯条白芯 + 带真实色相的物理 Additive Bloom (熄灭状态跳过；plan_a3 扩域涵盖紧/松掩码、弱/强光晕、深蓝到电光青蓝)
    bloom = np.zeros((h, w, 3), dtype=np.float32)
    if not is_off:

        # 基于左右灯条线段构建空间掩码；plan_a3 混合紧掩码与放松掩码
        led_spatial_mask = np.ones((h, w), dtype=np.float32)
        if gt_kpts_norm is not None and len(gt_kpts_norm) == 4:
            pts = np.array(gt_kpts_norm, dtype=np.float32) * np.array([w, h], dtype=np.float32)
            led_spatial_mask = np.zeros((h, w), dtype=np.float32)
            use_wide_mask = plan_a3 and (rng.random() < 0.50)
            thick_ratio = float(rng.uniform(0.20, 0.28)) if use_wide_mask else (float(rng.uniform(0.14, 0.19)) if plan_a3 else 0.16)
            bar_thick = max(4, int(round(armor_diag * thick_ratio)))
            cv2.line(led_spatial_mask, tuple(pts[0].astype(int)), tuple(pts[1].astype(int)), 1.0, bar_thick)
            cv2.line(led_spatial_mask, tuple(pts[2].astype(int)), tuple(pts[3].astype(int)), 1.0, bar_thick)
            led_spatial_mask = cv2.GaussianBlur(led_spatial_mask, (0, 0), sigmaX=max(1.5, bar_thick * (0.35 if use_wide_mask else 0.25)))
            if use_wide_mask:
                led_spatial_mask = np.clip(led_spatial_mask + float(rng.uniform(0.0, 0.18)), 0.0, 1.0)

        if int(target_color) == 0:
            led_ch = np.maximum(fg_bgr[:, :, 2] - 0.55 * fg_bgr[:, :, 0], fg_gray)
            if plan_a3:
                tint_bgr = np.array(
                    [float(rng.uniform(0.02, 0.12)), float(rng.uniform(0.10, 0.30)), 1.0],
                    dtype=np.float32,
                )
            else:
                tint_bgr = np.array([0.08, 0.16, 1.0], dtype=np.float32)
        else:
            led_ch = np.maximum(fg_bgr[:, :, 0] - 0.55 * fg_bgr[:, :, 2], fg_gray)
            if plan_a3:
                # 连续覆盖原蓝紫到真实电光青蓝
                tint_bgr = np.array(
                    [1.0, float(rng.uniform(0.22, 0.74)), float(rng.uniform(0.02, 0.16))],
                    dtype=np.float32,
                )
            else:
                tint_bgr = np.array([1.0, 0.34, 0.08], dtype=np.float32)

        led_core = np.clip((led_ch - 140.0) / 115.0, 0.0, 1.5) * alpha * led_spatial_mask
        if bloom_boost or plan_a3:
            # 展宽概率与强度按扩域覆盖无展宽到强展宽
            dilate_p = 0.55 if (plan_a3 and not bloom_boost) else (0.75 if plan_a3 else 0.70)
            if rng.random() < dilate_p:
                kw = max(3, int(round(armor_diag * rng.uniform(0.030, 0.092 if plan_a3 else 0.085))))
                kw = kw if (kw % 2 == 1) else (kw + 1)
                kw = min(kw, 25)
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, max(3, kw // 3 | 1)))
                led_core = cv2.dilate(led_core, kernel, iterations=1)
                led_core = cv2.GaussianBlur(led_core, (0, 0), sigmaX=max(1.2, kw * 0.22), sigmaY=max(0.8, kw * 0.08))
            white_boost = float(rng.uniform(45.0, 245.0) if plan_a3 else rng.uniform(110.0, 210.0))
        else:
            white_boost = float(rng.uniform(45.0, 130.0))
        fg_bgr = fg_bgr + (led_core ** 1.25)[..., None] * white_boost

        halo_sigma = float(np.clip(armor_diag * rng.uniform(0.040, 0.072), 1.6, 10.5))
        if bloom_boost or plan_a3:
            halo_scale = float(rng.uniform(0.85, 1.85)) if (plan_a3 and not bloom_boost) else float(rng.uniform(1.25, 1.80 if plan_a3 else 1.75))
            halo_sigma = float(np.clip(halo_sigma * halo_scale, 2.0, 22.0 if plan_a3 else 20.0))
        led_intensity = np.clip(led_ch - 130.0, 0.0, 255.0) * alpha * led_spatial_mask
        if bloom_boost or plan_a3:
            led_intensity = np.maximum(led_intensity, np.clip(led_core * 210.0, 0.0, 255.0))
        led_colored = led_intensity[..., None] * tint_bgr[None, None, :]
        bloom_tight = cv2.GaussianBlur(led_colored, (0, 0), sigmaX=halo_sigma * 0.55)
        bloom_wide = cv2.GaussianBlur(led_colored, (0, 0), sigmaX=halo_sigma * 1.95)
        bloom_gain = float(rng.uniform(0.75, 2.60)) if plan_a3 else (float(rng.uniform(1.45, 2.35)) if bloom_boost else float(rng.uniform(0.85, 1.50)))
        bloom = (bloom_tight * 0.92 + bloom_wide * 0.50) * bloom_gain
        if plan_a3 and rng.random() < 0.50:
            # CMOS 高光过曝肩部截断（50% 概率，保留线性截断分支）
            fg_bgr = np.where(fg_bgr > 225.0, 225.0 + (fg_bgr - 225.0) * 1.35, fg_bgr)

    # 5. 轻微镜头红/蓝通道色散 (Chromatic Aberration)
    ca_px = float(rng.uniform(0.0, 1.0))
    if ca_px > 0.2:
        dx = float(rng.choice([-1.0, 1.0])) * ca_px
        dy = float(rng.uniform(-0.4, 0.4)) * ca_px
        M_r = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        M_b = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
        fg_bgr[:, :, 2] = cv2.warpAffine(fg_bgr[:, :, 2], M_r, (w, h), borderMode=cv2.BORDER_REPLICATE)
        fg_bgr[:, :, 0] = cv2.warpAffine(fg_bgr[:, :, 0], M_b, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # 6. 镜头 PSF 模糊与边缘柔和羽化 (v3 启用三重叠加退化；v3b 去拉伸，仅用清晰/轻中度模糊随机化)
    if degrade_v3b:
        fg_bgr, alpha = _degrade_fg_v3b(fg_bgr, alpha, armor_diag, float(optical["blur_sigma"]), rng)
    elif degrade_v3:
        fg_bgr, alpha = _degrade_fg_v3(fg_bgr, alpha, armor_diag, float(optical["blur_sigma"]), rng)
    else:
        blur_sigma = float(optical["blur_sigma"]) * float(rng.uniform(0.85, 1.30))
        if blur_sigma > 0.15:
            fg_bgr = cv2.GaussianBlur(fg_bgr, (0, 0), sigmaX=blur_sigma)
            alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=max(blur_sigma * 0.75, 0.45))

    # 7. 前景注入与真实背景同方差的传感器亮度+色度噪声 (plan_a3 温和扩域高增益颗粒，避免 BayerRG8 前过度放大色度噪点造成彩点伪影)
    noise_mult = float(rng.uniform(0.85, 1.25))
    if plan_a3 and rng.random() < 0.18:
        noise_mult *= float(rng.uniform(1.20, 1.85))
    noise_std = np.asarray(optical["noise_std_bgr"], dtype=np.float32) * noise_mult
    chroma_scale = 0.45 if plan_a3 else 0.75
    luma_noise = rng.normal(0.0, 1.0, size=(h, w, 1)).astype(np.float32) * float(noise_std.mean()) * 0.65
    chroma_noise = rng.normal(0.0, 1.0, size=(h, w, 3)).astype(np.float32) * noise_std[None, None, :] * chroma_scale
    fg_bgr = np.clip(fg_bgr + luma_noise + chroma_noise, 0.0, 255.0)

    # 8. Alpha 混合 + Contact Shadow (AO) + 边缘色彩溢出 + Additive Bloom
    bg_f = bg_bgr.astype(np.float32)
    if degrade_v3 or degrade_v3b:
        # 8a. 装甲板外圈轻微接触阴影 (Contact Shadow / AO)，让板子“嵌进”底盘而非浮在表面
        ao_sigma = float(np.clip(armor_diag * rng.uniform(0.035, 0.085), 1.5, 9.0))
        ao_halo = np.clip(cv2.GaussianBlur(alpha, (0, 0), sigmaX=ao_sigma) - alpha, 0.0, 1.0)
        ao_strength = float(rng.uniform(0.12, 0.30))
        bg_f = bg_f * (1.0 - ao_halo[..., None] * ao_strength)
        # 8b. 外边缘 1-2px 轻微吸收周边背景色 (Color Spill)，消除硬切边感
        edge_band = np.clip(alpha * (1.0 - alpha) * 4.0, 0.0, 1.0)[..., None]
        bg_soft = cv2.GaussianBlur(bg_f, (0, 0), sigmaX=max(1.2, armor_diag * 0.02))
        fg_bgr = fg_bgr * (1.0 - 0.35 * edge_band) + bg_soft * (0.35 * edge_band)

    a3 = np.clip(alpha, 0.0, 1.0)[..., None]
    comp = bg_f * (1.0 - a3) + fg_bgr * a3 + bloom
    return np.clip(comp, 0.0, 255.0).astype(np.uint8)


def composite_all(args):
    out_dir = Path(args.out).resolve()
    render_meta = json.loads((out_dir / "render_meta.json").read_text())
    comp_dir = out_dir / "images"
    comp_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    sanity_panels = []
    final_items = []

    for item in render_meta["items"]:
        bg = cv2.imread(item["erased_bg"])
        orig = cv2.imread(item["orig_img"])
        if bg is None:
            continue
        comp = bg.copy()
        for armor in item["armors"]:
            fg_rgba = cv2.imread(armor["render_rgba"], cv2.IMREAD_UNCHANGED)
            if fg_rgba is None:
                continue
            comp = composite_single_frame(
                comp,
                fg_rgba,
                armor["optical"],
                armor["target_color"],
                rng,
                gt_kpts_norm=armor.get("gt_kpts_norm"),
                crop=armor.get("crop"),
            )

        out_path = comp_dir / f"bf3d_{item['id']}.jpg"
        cv2.imwrite(str(out_path), comp, [int(cv2.IMWRITE_JPEG_QUALITY), int(rng.integers(85, 96))])
        item["comp_img"] = str(out_path)
        final_items.append(item)

        if len(sanity_panels) < 6 and orig is not None and item["armors"]:
            h, w = comp.shape[:2]
            vis = comp.copy()
            for a in item["armors"]:
                pts = (np.array(a["gt_kpts_norm"]) * np.array([w, h])).astype(int)
                cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
                for pt in pts:
                    cv2.circle(vis, tuple(pt), 3, (0, 255, 0), -1)
            k0 = np.array(item["armors"][0]["gt_kpts_norm"]) * np.array([w, h])
            cx, cy = k0.mean(axis=0)
            span = max(k0[:, 0].max() - k0[:, 0].min(), k0[:, 1].max() - k0[:, 1].min()) * 2.4
            x0 = max(0, int(cx - span * 0.5))
            y0 = max(0, int(cy - span * 0.5))
            x1 = min(w, int(cx + span * 0.5))
            y1 = min(h, int(cy + span * 0.5))
            c_orig = cv2.resize(orig[y0:y1, x0:x1], (260, 260))
            c_comp = cv2.resize(comp[y0:y1, x0:x1], (260, 260))
            c_vis = cv2.resize(vis[y0:y1, x0:x1], (260, 260))
            panel = np.hstack([c_orig, c_comp, c_vis])
            cv2.putText(panel, "Orig | 3D Blender Backfill | +GT", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            sanity_panels.append(panel)

    if len(sanity_panels) >= 4:
        rows = [sanity_panels[i] for i in range(min(6, len(sanity_panels)))]
        cv2.imwrite(str(out_dir / "backfill_3d_sanity_grid.jpg"), np.vstack(rows))

    (out_dir / "final_meta.json").write_text(json.dumps({"count": len(final_items), "items": final_items}, indent=2, ensure_ascii=False))
    print(f"[composite_3d_backfill] Composited {len(final_items)} images -> {comp_dir}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--xjtlu-dir", type=str, default=str(ROOT / "data/xjtlu_2023/XJTLU_2023_Keypoints_ALL"))
    p_prep.add_argument("--out", type=str, default=str(ROOT / "tmp/backfill_3d_check"))
    p_prep.add_argument("--num", type=int, default=60)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--off-prob", type=float, default=0.10, help="装甲板不发光(熄灭灰灯)概率")

    p_comp = sub.add_parser("composite")
    p_comp.add_argument("--out", type=str, default=str(ROOT / "tmp/backfill_3d_check"))
    p_comp.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    if args.cmd == "prepare":
        prepare_seeds(args)
    else:
        composite_all(args)


if __name__ == "__main__":
    main()
