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

# 与 blender/armor_A_B1_red.blend 中 Part 外灯罩精确一致的物理尺寸 (米)
DIFFUSER_W = 0.1258
DIFFUSER_H = 0.0596
LARGE_ARMOR_W = 0.2250


def parse_xjtlu_label(lbl_path: Path, classes: list[str]) -> list[dict]:
    objs = []
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 13:
            continue
        cid = int(parts[0])
        cname = classes[cid]
        kpts = np.array([float(x) for x in parts[5:13]], dtype=np.float64).reshape(4, 2)
        objs.append({"class": cname, "kpts_norm": kpts})
    return objs


def estimate_camera_intrinsics(w: int, h: int) -> tuple[float, float, float, float]:
    """按典型 RoboMaster 工业相机水平视场角 (~55 deg) 估算内参。"""
    fx = float(w) * 0.96
    fy = fx
    cx = float(w) * 0.5
    cy = float(h) * 0.5
    return fx, fy, cx, cy


def solve_armor_pnp(kpts_px: np.ndarray, w: int, h: int, is_large: bool) -> dict | None:
    """用 4 角点 (lt, lb, rb, rt) 求解装甲板 6-DoF 位姿 (OpenCV 相机坐标系)。"""
    fx, fy, cx, cy = estimate_camera_intrinsics(w, h)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    hw = (LARGE_ARMOR_W if is_large else DIFFUSER_W) * 0.5
    hh = DIFFUSER_H * 0.5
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
    img_pts = kpts_px.astype(np.float64).reshape(4, 2)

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


def erase_armor_with_platesynth(synth: PlateSynth, img: np.ndarray, kpts_px: np.ndarray, is_large: bool) -> tuple[np.ndarray, dict] | None:
    """复用 ArmorDatasetConverter 的 _sample + _fill 擦除原装甲板，返回擦除后的背景和暗区统计。"""
    spec_key = "large" if is_large else "small"
    spec = synth.config["plate_types"][spec_key]
    orig_w = float(spec["size"]["width"])
    orig_h = float(spec["size"]["height"])
    samp_w = float(spec["sample"]["width"])
    samp_h = float(spec["sample"]["height"])
    fill_w = float(spec["fill"]["width"])
    fill_h = float(spec["fill"]["height"])

    H = solve_homography(plane_corners(orig_w * 0.5, orig_h * 0.5), kpts_px.astype(np.float64))
    w_px = 0.5 * (np.linalg.norm(kpts_px[3] - kpts_px[0]) + np.linalg.norm(kpts_px[2] - kpts_px[1]))
    h_px = 0.5 * (np.linalg.norm(kpts_px[1] - kpts_px[0]) + np.linalg.norm(kpts_px[2] - kpts_px[3]))
    ppm_w = float(w_px) / orig_w
    ppm_h = float(h_px) / orig_h
    sample_target = synth._target(H, ppm_w, ppm_h, samp_w, samp_h)
    fill_target = synth._target(H, ppm_w, ppm_h, fill_w, fill_h)

    stats = synth._sample(img, sample_target)
    if stats is None:
        return None

    out = img.copy()
    synth._fill(out, fill_target, stats)
    return out, stats


def prepare_seeds(args):
    xjtlu_dir = Path(args.xjtlu_dir).resolve()
    out_dir = Path(args.out).resolve()
    bg_dir = out_dir / "erased_bg"
    bg_dir.mkdir(parents=True, exist_ok=True)

    classes = (xjtlu_dir / "classes.txt").read_text().splitlines()
    rng = random.Random(args.seed)

    # 仅挑选不含 B3/R3 的真实 XJTLU 图作为背景供体，防止数据泄漏
    small_only = not getattr(args, "allow_large", False)
    off_prob = float(getattr(args, "off_prob", 0.10))
    donors = []
    for lbl_p in sorted((xjtlu_dir / "labels").glob("*.txt")):
        img_p = xjtlu_dir / "images" / f"{lbl_p.stem}.jpg"
        if not img_p.exists():
            continue
        objs = parse_xjtlu_label(lbl_p, classes)
        if not objs:
            continue
        cnames = {o["class"] for o in objs}
        if "B3" in cnames or "R3" in cnames:
            continue
        if small_only and ("B1" in cnames or "R1" in cnames):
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
            is_large = obj["class"] in ("B1", "R1")
            pnp = solve_armor_pnp(kpts_px, w, h, is_large=is_large)
            if pnp is None:
                valid_frame = False
                break

            res = erase_armor_with_platesynth(synth, erased, kpts_px, is_large=is_large)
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


def composite_single_frame(
    bg_bgr: np.ndarray,
    fg_rgba: np.ndarray,
    optical: dict,
    target_color: int,
    rng: np.random.Generator,
    gt_kpts_norm: list | None = None,
    degrade_v3: bool = False,
) -> np.ndarray:
    """将 Blender 透明背景 RGBA 渲染图经相机 ISP 随机化（白平衡/黑电平/HDR白芯Bloom/色散/PSF/噪声）合成到背景帧。"""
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

    # 3. 暗部黑电平抬升 (Black Level Lift)：消除塑料底板死黑贴片感，与背景暗部自然融合
    bl_bgr = np.asarray(optical.get("black_level_bgr", [8.0, 8.0, 8.0]), dtype=np.float32)
    bl_eff = bl_bgr * float(rng.uniform(0.75, 1.15))
    shadow_w = np.exp(-np.clip(fg_gray, 0.0, 255.0) / 48.0)[..., None]
    fg_bgr = fg_bgr + bl_eff[None, None, :] * shadow_w

    ys, xs = np.where(mask)
    armor_diag = max(math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min())), 16.0)

    # 4. HDR 过曝灯条白芯 + 带真实色相的物理 Additive Bloom (熄灭状态跳过；限定在左右灯条附近避免贴纸反光误触发)
    bloom = np.zeros((h, w, 3), dtype=np.float32)
    if not is_off:

        # 基于左右灯条线段构建空间掩码，防止中间贴纸轻微反光被误加灯条光晕
        led_spatial_mask = np.ones((h, w), dtype=np.float32)
        if gt_kpts_norm is not None and len(gt_kpts_norm) == 4:
            pts = np.array(gt_kpts_norm, dtype=np.float32) * np.array([w, h], dtype=np.float32)
            led_spatial_mask = np.zeros((h, w), dtype=np.float32)
            bar_thick = max(4, int(round(armor_diag * 0.16)))
            cv2.line(led_spatial_mask, tuple(pts[0].astype(int)), tuple(pts[1].astype(int)), 1.0, bar_thick)
            cv2.line(led_spatial_mask, tuple(pts[2].astype(int)), tuple(pts[3].astype(int)), 1.0, bar_thick)
            led_spatial_mask = cv2.GaussianBlur(led_spatial_mask, (0, 0), sigmaX=max(1.5, bar_thick * 0.25))

        if int(target_color) == 0:
            led_ch = np.maximum(fg_bgr[:, :, 2] - 0.55 * fg_bgr[:, :, 0], fg_gray)
            tint_bgr = np.array([0.08, 0.16, 1.0], dtype=np.float32)
        else:
            led_ch = np.maximum(fg_bgr[:, :, 0] - 0.55 * fg_bgr[:, :, 2], fg_gray)
            tint_bgr = np.array([1.0, 0.34, 0.08], dtype=np.float32)

        led_core = np.clip((led_ch - 140.0) / 115.0, 0.0, 1.5) * alpha * led_spatial_mask
        white_boost = float(rng.uniform(45.0, 130.0))
        fg_bgr = fg_bgr + (led_core ** 1.3)[..., None] * white_boost

        halo_sigma = float(np.clip(armor_diag * rng.uniform(0.040, 0.072), 1.6, 10.5))
        led_intensity = np.clip(led_ch - 130.0, 0.0, 255.0) * alpha * led_spatial_mask
        led_colored = led_intensity[..., None] * tint_bgr[None, None, :]
        bloom_tight = cv2.GaussianBlur(led_colored, (0, 0), sigmaX=halo_sigma * 0.55)
        bloom_wide = cv2.GaussianBlur(led_colored, (0, 0), sigmaX=halo_sigma * 1.85)
        bloom_gain = float(rng.uniform(0.85, 1.50))
        bloom = (bloom_tight * 0.90 + bloom_wide * 0.45) * bloom_gain

    # 5. 轻微镜头红/蓝通道色散 (Chromatic Aberration)
    ca_px = float(rng.uniform(0.0, 1.0))
    if ca_px > 0.2:
        dx = float(rng.choice([-1.0, 1.0])) * ca_px
        dy = float(rng.uniform(-0.4, 0.4)) * ca_px
        M_r = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        M_b = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
        fg_bgr[:, :, 2] = cv2.warpAffine(fg_bgr[:, :, 2], M_r, (w, h), borderMode=cv2.BORDER_REPLICATE)
        fg_bgr[:, :, 0] = cv2.warpAffine(fg_bgr[:, :, 0], M_b, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # 6. 镜头 PSF 模糊与边缘柔和羽化 (v3 启用方向性运动模糊 + 散焦 + 低清缩放退化)
    if degrade_v3:
        fg_bgr, alpha = _degrade_fg_v3(fg_bgr, alpha, armor_diag, float(optical["blur_sigma"]), rng)
    else:
        blur_sigma = float(optical["blur_sigma"]) * float(rng.uniform(0.85, 1.30))
        if blur_sigma > 0.15:
            fg_bgr = cv2.GaussianBlur(fg_bgr, (0, 0), sigmaX=blur_sigma)
            alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=max(blur_sigma * 0.75, 0.45))

    # 7. 前景注入与真实背景同方差的传感器亮度+色度噪声
    noise_std = np.asarray(optical["noise_std_bgr"], dtype=np.float32) * float(rng.uniform(0.85, 1.25))
    luma_noise = rng.normal(0.0, 1.0, size=(h, w, 1)).astype(np.float32) * float(noise_std.mean()) * 0.55
    chroma_noise = rng.normal(0.0, 1.0, size=(h, w, 3)).astype(np.float32) * noise_std[None, None, :] * 0.75
    fg_bgr = np.clip(fg_bgr + luma_noise + chroma_noise, 0.0, 255.0)

    # 8. Alpha 混合 + Contact Shadow (AO) + 边缘色彩溢出 + Additive Bloom
    bg_f = bg_bgr.astype(np.float32)
    if degrade_v3:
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
    p_prep.add_argument("--allow-large", action="store_true", help="是否允许大装甲板供体")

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
