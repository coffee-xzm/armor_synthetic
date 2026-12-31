#!/usr/bin/env python3
"""Full PlanA3c_8000 Hydra dataset builder (apples-to-apples ablation vs PlanA3b_8000).

Reuses clean Blender Cycles renders (render_rgba + erased_bg) from PlanA3b_8000
and leaves legacy pure_synth_v2.py / synth_3d_backfill.py / blender_render_3d_backfill.py untouched.

Key properties (see docs/design.md ADR-09):
  - Layer 2 (fusion): foreground-only optical fusion (supports multi-armor & 4-plate extra_plates);
                      NO camera-level WB jitter, black-level lift, or sensor noise.
  - Layer 3 (camera_isp): single-pass physical global-shutter ISP (4/6 nominal/tail split),
                          applied 100% symmetrically to BOTH positives and negatives:
                          radial distortion (6-iter fixed-point inv) -> optional defocus ->
                          exposure/LED shoulder -> single AWB -> single BL + shot/read noise ->
                          BayerRG8 demosaic -> JPEG encode/decode round-trip.
  - Post-gate (visibility): shared tools/visibility_gate.py on the FINAL decoded JPEG @640:
                            true front-facing LOS (cos_los > 0 + CCW signed_area < 0),
                            NO hard yaw/cos_los cutoff, Rayleigh d_perp_640/eh_640 floor,
                            own-clean IRLS digit preservation, outer-bg-relative chroma SNR.

Usage:
  python3 tools/build_plan_a3c.py build.preview_only=true
  python3 tools/build_plan_a3c.py
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data_pipeline.visibility_gate import evaluate_armor_visibility  # noqa: E402


NAMES_21 = {
    0: "red_sentry", 1: "red_no1", 2: "red_no2", 3: "red_no3", 4: "red_no4", 5: "red_outpost", 6: "red_base",
    7: "blue_sentry", 8: "blue_no1", 9: "blue_no2", 10: "blue_no3", 11: "blue_no4", 12: "blue_outpost", 13: "blue_base",
    14: "gray_sentry", 15: "gray_no1", 16: "gray_no2", 17: "gray_no3", 18: "gray_no4", 19: "gray_outpost", 20: "gray_base",
}
VEHICLE_NAMES = {0: "sentry", 1: "no1", 2: "no2", 3: "no3", 4: "no4", 5: "outpost", 6: "base"}


def compute_cos_los(pnp: dict | None) -> float:
    if not pnp or "R" not in pnp or "t" not in pnp or pnp["t"] is None:
        return 1.0
    R = np.asarray(pnp["R"], dtype=np.float64)
    t = np.asarray(pnp["t"], dtype=np.float64).reshape(3)
    n = -R[:, 2]
    nn = float(np.linalg.norm(n))
    tn = float(np.linalg.norm(t))
    if nn < 1e-9 or tn < 1e-9:
        return 1.0
    return float(np.dot(n / nn, -t / tn))


def cos_los_bin(val: float) -> str:
    if val <= 0.0:
        return "<=0.0"
    if val <= 0.2:
        return "(0.0,0.2]"
    if val <= 0.4:
        return "(0.2,0.4]"
    if val <= 0.6:
        return "(0.4,0.6]"
    if val <= 0.8:
        return "(0.6,0.8]"
    return "(0.8,1.0]"


def layer2_fuse_armor_pass(
    bg_bgr: np.ndarray,
    fg_rgba: np.ndarray,
    optical: dict,
    target_color: int,
    kps_norm_list: list[np.ndarray],
    rng: np.random.Generator,
    cfg_f: DictConfig,
    crop: dict | None = None,
) -> np.ndarray:
    """Layer 2: Foreground-only optical integration for one Blender render pass (primary + extra_plates)."""
    if crop is not None:
        fh, fw = bg_bgr.shape[:2]
        cx, cy = int(crop["x"]), int(crop["y"])
        cw, ch = fg_rgba.shape[1], fg_rgba.shape[0]
        pad = 20
        rx0, ry0 = max(0, cx - pad), max(0, cy - pad)
        rx1, ry1 = min(fw, cx + cw + pad), min(fh, cy + ch + pad)
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw <= 0 or rh <= 0:
            return bg_bgr
        roi_bg = bg_bgr[ry0:ry1, rx0:rx1]
        roi_fg = np.zeros((rh, rw, 4), dtype=fg_rgba.dtype)
        dx0, dy0 = max(rx0, cx), max(ry0, cy)
        dx1, dy1 = min(rx1, cx + cw), min(ry1, cy + ch)
        if dx1 <= dx0 or dy1 <= dy0:
            return bg_bgr
        roi_fg[dy0 - ry0 : dy1 - ry0, dx0 - rx0 : dx1 - rx0] = fg_rgba[dy0 - cy : dy1 - cy, dx0 - cx : dx1 - cx]
        roi_kps = [
            np.column_stack(
                [
                    (kp[:, 0] * fw - rx0) / float(rw),
                    (kp[:, 1] * fh - ry0) / float(rh),
                ]
            ).astype(np.float32)
            for kp in kps_norm_list
        ]
        roi_comp = layer2_fuse_armor_pass(roi_bg, roi_fg, optical, target_color, roi_kps, rng, cfg_f, crop=None)
        out = bg_bgr.copy()
        out[ry0:ry1, rx0:rx1] = roi_comp
        return out

    h, w = bg_bgr.shape[:2]
    fg_bgr = fg_rgba[:, :, :3].astype(np.float32)
    alpha = fg_rgba[:, :, 3].astype(np.float32) / 255.0
    mask = alpha > 0.05
    if not mask.any():
        return bg_bgr

    is_nom = rng.random() < float(cfg_f.nominal_prob)
    is_off = int(target_color) == 2

    # 1. Mild sticker midtone alignment to scene lighting
    fg_gray = cv2.cvtColor(fg_rgba[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    sticker_mask = (alpha > 0.6) & (fg_gray > 16.0) & (fg_gray < 190.0)
    if int(sticker_mask.sum()) > 16:
        cur_p80 = float(np.percentile(fg_gray[sticker_mask], 80))
        scene_p90 = float(optical.get("p90_gray", 96.0))
        target_p80 = float(
            np.clip(
                scene_p90 * rng.uniform(0.95, 1.35),
                float(cfg_f.midtone_target_lo),
                float(cfg_f.midtone_target_hi),
            )
        )
        scale = float(np.clip(target_p80 / max(cur_p80, 14.0), float(cfg_f.midtone_scale_lo), float(cfg_f.midtone_scale_hi)))
        w_low = np.clip((fg_gray - 10.0) / 18.0, 0.0, 1.0)
        w_high = np.clip((210.0 - fg_gray) / 36.0, 0.0, 1.0)
        w_mid = (w_low * w_high)[..., None]
        fg_bgr = fg_bgr * (1.0 + (scale - 1.0) * w_mid)

    # 2. Optional ambient scene tint match (camera AWB lives strictly in Layer 3)
    # Neutralize baked Cycles ambient_rgb blue/purple cast on gray_off plates when enabled.
    wb_scale_lit = float(cfg_f.get("wb_soft_scale_lit", 0.55))
    wb_scale_off = float(cfg_f.get("wb_soft_scale_off", 0.55))
    wb_scale = wb_scale_off if is_off else wb_scale_lit
    if wb_scale > 0.0:
        wb_bgr = np.asarray(optical.get("wb_bgr", [1.0, 1.0, 1.0]), dtype=np.float32)
        wb_soft = np.clip(1.0 + (wb_bgr - 1.0) * wb_scale, 0.78, 1.25)
        non_led_w = np.ones((h, w, 1), dtype=np.float32) if is_off else np.clip((195.0 - fg_gray) / 55.0, 0.0, 1.0)[..., None]
        fg_bgr = fg_bgr * (1.0 + (wb_soft[None, None, :] - 1.0) * non_led_w)

    if is_off and float(cfg_f.get("off_neutralize_prob", 0.0)) > 0.0:
        if rng.random() < float(cfg_f.off_neutralize_prob):
            desat_rng = cfg_f.off_desat_nom if is_nom else cfg_f.off_desat_tail
            desat = float(rng.uniform(float(desat_rng[0]), float(desat_rng[1])))
            luma = (
                0.114 * fg_bgr[:, :, 0] + 0.587 * fg_bgr[:, :, 1] + 0.299 * fg_bgr[:, :, 2]
            )[..., None]
            fg_bgr = fg_bgr * (1.0 - desat) + luma * desat

    if is_off:
        sym_j = float(cfg_f.get("off_sym_tint_nom" if is_nom else "off_sym_tint_tail", 0.0))
        if sym_j > 0.0:
            # Zero-mean symmetric R/B reflection jitter (preserves luminance, zero directional bias)
            rb_shift = float(rng.uniform(-sym_j, sym_j))
            g_shift = float(rng.uniform(-sym_j * 0.35, sym_j * 0.35))
            sym_gain = np.array([1.0 - rb_shift, 1.0 + g_shift, 1.0 + rb_shift], dtype=np.float32)
            sym_gain = sym_gain / max(float(0.114 * sym_gain[0] + 0.587 * sym_gain[1] + 0.299 * sym_gain[2]), 1e-4)
            fg_bgr = fg_bgr * sym_gain[None, None, :]

    ys, xs = np.where(mask)
    # Use primary armor span if available so cluster clones don't inflate blur/bloom scale
    p0 = kps_norm_list[0] * np.array([w, h], dtype=np.float32)
    p_diag = math.hypot(float(p0[:, 0].max() - p0[:, 0].min()), float(p0[:, 1].max() - p0[:, 1].min()))
    armor_diag = max(p_diag, math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min())) * 0.65, 16.0)

    # 3. HDR lightbar white-core + colored additive bloom for ALL visible plates in this pass
    bloom = np.zeros((h, w, 3), dtype=np.float32)
    if is_off:
        darkened_off = False
        dark_prob = float(cfg_f.get("off_dark_gain_prob", 0.0))
        if dark_prob > 0.0 and rng.random() < dark_prob:
            dark_rng = cfg_f.get("off_dark_gain_range", [0.28, 0.65])
            dark_gain = float(rng.uniform(float(dark_rng[0]), float(dark_rng[1])))
            fg_bgr = fg_bgr * dark_gain
            darkened_off = True
        sheen_prob = float(cfg_f.get("off_bar_sheen_prob", 0.0))
        if sheen_prob > 0.0 and rng.random() < sheen_prob:
            bar_mask_off = np.zeros((h, w), dtype=np.float32)
            thick_ratio_off = float(rng.uniform(0.08, 0.14))
            for kp_n in kps_norm_list:
                pts = kp_n * np.array([w, h], dtype=np.float32)
                bar_h = 0.5 * (float(np.linalg.norm(pts[1] - pts[0])) + float(np.linalg.norm(pts[2] - pts[3])))
                bar_w = 0.5 * (float(np.linalg.norm(pts[3] - pts[0])) + float(np.linalg.norm(pts[2] - pts[1])))
                pd = max(math.hypot(bar_w, bar_h), 12.0)
                bar_thick = max(2, int(round(pd * thick_ratio_off)))
                cv2.line(bar_mask_off, tuple(np.round(pts[0]).astype(int)), tuple(np.round(pts[1]).astype(int)), 1.0, bar_thick)
                cv2.line(bar_mask_off, tuple(np.round(pts[2]).astype(int)), tuple(np.round(pts[3]).astype(int)), 1.0, bar_thick)
            bar_mask_off = cv2.GaussianBlur(bar_mask_off, (0, 0), sigmaX=max(0.8, armor_diag * 0.02))
            sheen_rng = cfg_f.get("off_bar_sheen_tail_range", None) if not is_nom else None
            if sheen_rng is None:
                sheen_rng = cfg_f.get("off_bar_sheen_range", [0.10, 0.65])
            sheen_add = float(rng.uniform(float(sheen_rng[0]), float(sheen_rng[1]))) * 95.0
            if darkened_off:
                sheen_add *= 0.25
            fg_bgr = fg_bgr + (bar_mask_off * alpha)[..., None] * sheen_add
    else:
        led_spatial_mask = np.zeros((h, w), dtype=np.float32)
        thick_ratio = float(rng.uniform(0.14, 0.20) if is_nom else rng.uniform(0.16, 0.25))
        for kp_n in kps_norm_list:
            pts = kp_n * np.array([w, h], dtype=np.float32)
            bar_h = 0.5 * (float(np.linalg.norm(pts[1] - pts[0])) + float(np.linalg.norm(pts[2] - pts[3])))
            bar_w = 0.5 * (float(np.linalg.norm(pts[3] - pts[0])) + float(np.linalg.norm(pts[2] - pts[1])))
            pd = max(math.hypot(bar_w, bar_h), 12.0)
            bar_thick = max(3, int(round(pd * thick_ratio)))
            cv2.line(led_spatial_mask, tuple(np.round(pts[0]).astype(int)), tuple(np.round(pts[1]).astype(int)), 1.0, bar_thick)
            cv2.line(led_spatial_mask, tuple(np.round(pts[2]).astype(int)), tuple(np.round(pts[3]).astype(int)), 1.0, bar_thick)
        led_spatial_mask = cv2.GaussianBlur(led_spatial_mask, (0, 0), sigmaX=max(1.2, armor_diag * thick_ratio * 0.28))

        if int(target_color) == 0:
            led_ch = np.maximum(fg_bgr[:, :, 2] - 0.55 * fg_bgr[:, :, 0], fg_gray)
            tint_bgr = np.array([float(rng.uniform(0.02, 0.10)), float(rng.uniform(0.10, 0.28)), 1.0], dtype=np.float32)
        else:
            led_ch = np.maximum(fg_bgr[:, :, 0] - 0.55 * fg_bgr[:, :, 2], fg_gray)
            cyan_prob = float(cfg_f.get("blue_cyan_tail_prob", 0.0))
            if cyan_prob > 0.0 and rng.random() < cyan_prob:
                g_rng = cfg_f.get("blue_cyan_g_range", [0.68, 0.96])
                r_rng = cfg_f.get("blue_cyan_r_range", [0.14, 0.52])
                tint_bgr = np.array(
                    [1.0, float(rng.uniform(float(g_rng[0]), float(g_rng[1]))), float(rng.uniform(float(r_rng[0]), float(r_rng[1])))],
                    dtype=np.float32,
                )
            else:
                tint_bgr = np.array([1.0, float(rng.uniform(0.24, 0.72)), float(rng.uniform(0.02, 0.14))], dtype=np.float32)

        led_core = np.clip((led_ch - 140.0) / 115.0, 0.0, 1.5) * alpha * led_spatial_mask
        if rng.random() < float(cfg_f.bloom_dilate_prob):
            kw = min(21, max(3, int(round(armor_diag * rng.uniform(0.025, 0.075))))) | 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, max(3, (kw // 3) | 1)))
            led_core = cv2.dilate(led_core, kernel, iterations=1)
            led_core = cv2.GaussianBlur(led_core, (0, 0), sigmaX=max(1.0, kw * 0.20), sigmaY=max(0.7, kw * 0.08))

        wb_rng = cfg_f.bloom_white_nom if is_nom else cfg_f.bloom_white_tail
        bg_rng = cfg_f.bloom_gain_nom if is_nom else cfg_f.bloom_gain_tail
        white_boost = float(rng.uniform(float(wb_rng[0]), float(wb_rng[1])))
        core_tint_rng = cfg_f.get("core_tint_boost_range", None)
        if core_tint_rng is not None:
            core_tint_frac = float(rng.uniform(float(core_tint_rng[0]), float(core_tint_rng[1])))
        else:
            core_tint_frac = float(cfg_f.get("core_tint_boost_frac", 0.0))
        core_pow = (led_core ** 1.25)[..., None]
        if core_tint_frac > 0.0:
            fg_bgr = fg_bgr + core_pow * white_boost * (1.0 - core_tint_frac + core_tint_frac * tint_bgr[None, None, :])
        else:
            fg_bgr = fg_bgr + core_pow * white_boost

        # Optional gentle opposite-channel attenuation inside lit bar core to preserve real LED saturation
        # Supports wide randomized range [lo, hi] so BOTH white-core overexposed AND vivid LEDs exist.
        chroma_clean_rng = cfg_f.get("lit_bar_chroma_clean_range", None)
        if chroma_clean_rng is not None:
            chroma_clean = float(rng.uniform(float(chroma_clean_rng[0]), float(chroma_clean_rng[1])))
        else:
            chroma_clean = float(cfg_f.get("lit_bar_chroma_clean", 0.0))
        if chroma_clean > 0.0:
            bar_w = np.clip(led_core, 0.0, 1.0)[..., None]
            if int(target_color) == 0:
                fg_bgr[:, :, 0] *= 1.0 - chroma_clean * bar_w[:, :, 0]
                fg_bgr[:, :, 1] *= 1.0 - 0.55 * chroma_clean * bar_w[:, :, 0]
            else:
                fg_bgr[:, :, 2] *= 1.0 - chroma_clean * bar_w[:, :, 0]
                fg_bgr[:, :, 1] *= 1.0 - 0.35 * chroma_clean * bar_w[:, :, 0]

        halo_sigma = float(np.clip(armor_diag * rng.uniform(0.038, 0.070), 1.5, 11.0))
        if not is_nom:
            halo_sigma = float(np.clip(halo_sigma * rng.uniform(1.0, 1.65), 1.8, 19.0))
        led_intensity = np.maximum(np.clip(led_ch - 130.0, 0.0, 255.0) * alpha * led_spatial_mask, np.clip(led_core * 195.0, 0.0, 255.0))
        led_colored = led_intensity[..., None] * tint_bgr[None, None, :]
        bloom = (
            cv2.GaussianBlur(led_colored, (0, 0), sigmaX=halo_sigma * 0.55) * 0.90
            + cv2.GaussianBlur(led_colored, (0, 0), sigmaX=halo_sigma * 1.90) * 0.45
        ) * float(rng.uniform(float(bg_rng[0]), float(bg_rng[1])))

    # 4. Subtle chromatic aberration
    ca_px = float(rng.uniform(0.0, float(cfg_f.ca_max_px)))
    if ca_px > 0.20:
        dx = float(rng.choice([-1.0, 1.0])) * ca_px
        dy = float(rng.uniform(-0.35, 0.35)) * ca_px
        fg_bgr[:, :, 2] = cv2.warpAffine(fg_bgr[:, :, 2], np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32), (w, h), borderMode=cv2.BORDER_REPLICATE)
        fg_bgr[:, :, 0] = cv2.warpAffine(fg_bgr[:, :, 0], np.array([[1, 0, -dx], [0, 1, -dy]], dtype=np.float32), (w, h), borderMode=cv2.BORDER_REPLICATE)

    # 5. Single-pass foreground PSF blur
    r_p = rng.random()
    if r_p < float(cfg_f.psf_sharp_prob):
        sigma = float(rng.uniform(float(cfg_f.psf_sharp_range[0]), float(cfg_f.psf_sharp_range[1])))
    elif r_p < float(cfg_f.psf_sharp_prob) + float(cfg_f.psf_mild_prob):
        sigma = float(rng.uniform(float(cfg_f.psf_mild_range[0]), float(cfg_f.psf_mild_range[1])))
    else:
        sigma = float(rng.uniform(float(cfg_f.psf_mod_range[0]), float(cfg_f.psf_mod_range[1])))
    sigma = min(sigma, max(0.65, armor_diag * 0.020))
    if sigma > 0.15:
        fg_bgr = cv2.GaussianBlur(fg_bgr, (0, 0), sigmaX=sigma)
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=max(sigma * 0.65, 0.35))

    # 6. Contact shadow (AO) + edge spill + additive bloom
    bg_f = bg_bgr.astype(np.float32)
    ao_sigma = float(np.clip(armor_diag * rng.uniform(0.035, 0.080), 1.5, 8.5))
    ao_halo = np.clip(cv2.GaussianBlur(alpha, (0, 0), sigmaX=ao_sigma) - alpha, 0.0, 1.0)
    ao_strength = float(rng.uniform(float(cfg_f.ao_strength_range[0]), float(cfg_f.ao_strength_range[1])))
    bg_f = bg_f * (1.0 - ao_halo[..., None] * ao_strength)

    edge_band = np.clip(alpha * (1.0 - alpha) * 4.0, 0.0, 1.0)[..., None]
    bg_soft = cv2.GaussianBlur(bg_f, (0, 0), sigmaX=max(1.2, armor_diag * 0.02))
    spill = float(cfg_f.edge_spill_alpha)
    fg_bgr = fg_bgr * (1.0 - spill * edge_band) + bg_soft * (spill * edge_band)

    a3 = np.clip(alpha, 0.0, 1.0)[..., None]
    comp = bg_f * (1.0 - a3) + fg_bgr * a3 + bloom
    return np.clip(comp, 0.0, 255.0).astype(np.uint8)


def layer3_camera_isp_multi(
    img_bgr: np.ndarray,
    kpts_norm_list: list[np.ndarray],
    rng: np.random.Generator,
    cfg_isp: DictConfig,
) -> tuple[np.ndarray, list[np.ndarray], bytes, dict]:
    """Layer 3: Single-pass unified physical global-shutter ISP (identical for pos & neg).

    Returns (decoded_bgr, warped_kpts_list, jpeg_bytes, meta).
    """
    h, w = img_bgr.shape[:2]
    out = img_bgr.astype(np.float32)
    kps_out = [np.asarray(kp, dtype=np.float32).copy() for kp in kpts_norm_list]
    is_nom = rng.random() < float(cfg_isp.nominal_prob)

    # 1. Radial distortion (6-iter fixed-point inverse remap + exact forward GT warp)
    distorted = False
    k1 = k2 = 0.0
    if rng.random() < float(cfg_isp.dist_prob):
        distorted = True
        k1 = float(rng.uniform(float(cfg_isp.k1_range[0]), float(cfg_isp.k1_range[1])))
        k2 = float(rng.uniform(float(cfg_isp.k2_range[0]), float(cfg_isp.k2_range[1])))
        cx, cy = w * 0.5, h * 0.5
        f = max(w, h) * 0.85
        xs = (np.arange(w, dtype=np.float32) - cx) / f
        ys = (np.arange(h, dtype=np.float32) - cy) / f
        xg, yg = np.meshgrid(xs, ys)
        xu, yu = xg.copy(), yg.copy()
        for _ in range(6):
            r2 = xu * xu + yu * yu
            denom = np.clip(1.0 + k1 * r2 + k2 * r2 * r2, 0.70, 1.35)
            xu = xg / denom
            yu = yg / denom
        out = cv2.remap(out, xu * f + cx, yu * f + cy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        for kp in kps_out:
            for i in range(4):
                ux = (float(kp[i, 0]) * w - cx) / f
                uy = (float(kp[i, 1]) * h - cy) / f
                r2 = ux * ux + uy * uy
                s = float(np.clip(1.0 + k1 * r2 + k2 * r2 * r2, 0.70, 1.35))
                kp[i, 0] = float(np.clip((ux * s * f + cx) / float(w), 0.0, 1.0))
                kp[i, 1] = float(np.clip((uy * s * f + cy) / float(h), 0.0, 1.0))

    # 2. Optional mild global defocus
    if rng.random() < float(cfg_isp.defocus_prob):
        sig = float(rng.uniform(float(cfg_isp.defocus_sigma_range[0]), float(cfg_isp.defocus_sigma_range[1])))
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sig)

    # 2b. Optional symmetric wire-mesh/fence occlusion (identical for pos & neg)
    mesh_applied = False
    mesh_prob = float(cfg_isp.get("mesh_occ_prob", 0.0))
    if mesh_prob > 0.0 and rng.random() < mesh_prob:
        mesh_applied = True
        a_rng = cfg_isp.get("mesh_occ_alpha_range", [0.35, 0.78])
        p_rng = cfg_isp.get("mesh_occ_pitch_range", [18, 38])
        t_rng = cfg_isp.get("mesh_occ_thick_range", [1, 2])
        m_alpha = float(rng.uniform(float(a_rng[0]), float(a_rng[1])))
        pitch = int(rng.integers(int(p_rng[0]), int(p_rng[1]) + 1))
        thick = int(rng.integers(int(t_rng[0]), int(t_rng[1]) + 1))
        angle = float(rng.choice([45.0, -45.0]) if rng.random() < 0.20 else rng.uniform(-18.0, 18.0))
        pad = int(math.hypot(h, w) * 0.5)
        gh, gw = h + 2 * pad, w + 2 * pad
        grid = np.zeros((gh, gw), dtype=np.float32)
        ox = int(rng.integers(0, pitch))
        oy = int(rng.integers(0, pitch))
        for x in range(ox, gw, pitch):
            cv2.line(grid, (x, 0), (x, gh - 1), 1.0, thick)
        for y in range(oy, gh, pitch):
            cv2.line(grid, (0, y), (gw - 1, y), 1.0, thick)
        rot_m = cv2.getRotationMatrix2D((gw * 0.5, gh * 0.5), angle, 1.0)
        grid_r = cv2.warpAffine(grid, rot_m, (gw, gh), flags=cv2.INTER_LINEAR, borderValue=0.0)
        mask_m = grid_r[pad : pad + h, pad : pad + w]
        if rng.random() < float(cfg_isp.get("mesh_occ_partial_prob", 0.50)):
            rw = int(w * rng.uniform(0.45, 0.90))
            rh = int(h * rng.uniform(0.45, 0.90))
            rx0 = int(rng.integers(0, max(1, w - rw + 1)))
            ry0 = int(rng.integers(0, max(1, h - rh + 1)))
            win = np.zeros((h, w), dtype=np.float32)
            win[ry0 : ry0 + rh, rx0 : rx0 + rw] = 1.0
            mask_m = mask_m * win
        base_v = float(rng.uniform(5.0, 58.0))
        wire_bgr = np.clip(base_v + rng.uniform(-5.0, 5.0, size=3), 0.0, 255.0).astype(np.float32)
        m3 = np.clip(mask_m * m_alpha, 0.0, 1.0)[..., None]
        out = out * (1.0 - m3) + wire_bgr[None, None, :] * m3

    # 3. Single-pass exposure DR (4/6 nominal/tail split) + gentle LED shoulder
    if is_nom:
        exp_scale = float(rng.uniform(float(cfg_isp.nom_exp_range[0]), float(cfg_isp.nom_exp_range[1])))
    else:
        exp_scale = float(math.exp(rng.uniform(math.log(float(cfg_isp.tail_exp_min)), math.log(float(cfg_isp.tail_exp_max)))))

    lum = np.max(out, axis=2)
    chroma = lum - np.min(out, axis=2)
    led_w = np.clip(((lum - 145.0) / 80.0) * np.clip(chroma / 35.0 + (lum - 210.0) / 45.0, 0.0, 1.0), 0.0, 1.0)
    eff_scale = exp_scale + (1.0 - exp_scale) * (led_w * float(cfg_isp.led_protect_gain))
    out = out * eff_scale[..., None]

    if exp_scale < 0.50 and rng.random() < float(cfg_isp.led_shoulder_prob):
        gb = float(rng.uniform(float(cfg_isp.led_shoulder_range[0]), float(cfg_isp.led_shoulder_range[1])))
        out = np.where(led_w[..., None] > 0.25, out * gb, out)

    # 4. Single-pass continuous AWB jitter
    awb_j = float(cfg_isp.nom_awb_jitter if is_nom else cfg_isp.tail_awb_jitter)
    gains = rng.uniform(1.0 - awb_j, 1.0 + awb_j, size=(1, 1, 3)).astype(np.float32)
    out = out * gains

    # 5. Single-pass black level + shot/read noise BEFORE BayerRG8
    bl_rng = cfg_isp.nom_black_level if is_nom else cfg_isp.tail_black_level
    rn_rng = cfg_isp.nom_read_noise if is_nom else cfg_isp.tail_read_noise
    bl = float(rng.uniform(float(bl_rng[0]), float(bl_rng[1])))
    read_std = float(rng.uniform(float(rn_rng[0]), float(rn_rng[1])))
    inv_s = min(1.0 / math.sqrt(max(exp_scale, 0.12)), 2.8)
    shot_std = np.sqrt(np.maximum(out, 0.0) * float(cfg_isp.shot_noise_k))
    luma_std = np.sqrt((read_std * inv_s) ** 2 + np.mean(shot_std, axis=2, keepdims=True) ** 2)
    luma_n = rng.normal(0.0, 1.0, size=(h, w, 1)).astype(np.float32) * luma_std
    chroma_n = rng.normal(0.0, 1.0, size=out.shape).astype(np.float32) * (read_std * inv_s * float(cfg_isp.chroma_noise_ratio))
    out_u8 = np.clip(out + bl + luma_n + chroma_n, 0.0, 255.0).astype(np.uint8)

    # 6. BayerRG8 mosaic -> COLOR_BayerRG2RGB bilinear demosaic (hikrobot.cpp)
    rgb = cv2.cvtColor(out_u8, cv2.COLOR_BGR2RGB)
    he, we = (h // 2) * 2, (w // 2) * 2
    if he >= 2 and we >= 2:
        bayer = np.zeros((he, we), dtype=np.uint8)
        bayer[0::2, 0::2] = rgb[0:he:2, 0:we:2, 0]
        bayer[0::2, 1::2] = rgb[0:he:2, 1:we:2, 1]
        bayer[1::2, 0::2] = rgb[1:he:2, 0:we:2, 1]
        bayer[1::2, 1::2] = rgb[1:he:2, 1:we:2, 2]
        dem = cv2.cvtColor(bayer, cv2.COLOR_BayerRG2RGB)
        if he == h and we == w:
            out_u8 = dem
        else:
            out_u8[:he, :we] = dem

    # 7. Exact JPEG encode/decode round-trip (post-gate sees exact disk pixels)
    jpeg_q = int(rng.integers(int(cfg_isp.jpeg_q_range[0]), int(cfg_isp.jpeg_q_range[1])))
    ok, buf = cv2.imencode(".jpg", out_u8, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
    if ok:
        jpeg_bytes = buf.tobytes()
        out_dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    else:
        jpeg_bytes = b""
        out_dec = out_u8

    isp_meta = {
        "regime": "nom" if is_nom else "tail",
        "distorted": distorted,
        "k1": round(k1, 4),
        "exp_scale": round(exp_scale, 3),
        "bl": round(bl, 2),
        "jpeg_q": jpeg_q,
        "mesh_occ": mesh_applied,
    }
    return out_dec, kps_out, jpeg_bytes, isp_meta


def make_zoom_pair(img: np.ndarray, kp_norm: np.ndarray, cell: int, line1: str, line2: str, ok: bool) -> np.ndarray:
    h, w = img.shape[:2]
    kp = kp_norm * np.array([w, h], dtype=np.float32)
    cx0, cy0 = float(kp[:, 0].mean()), float(kp[:, 1].mean())
    span = max(float(kp[:, 0].max() - kp[:, 0].min()), float(kp[:, 1].max() - kp[:, 1].min()), 20.0) * 2.5
    x0, y0 = max(0, int(cx0 - span * 0.5)), max(0, int(cy0 - span * 0.5))
    x1, y1 = min(w, int(cx0 + span * 0.5)), min(h, int(cy0 + span * 0.5))
    crop = img[y0:y1, x0:x1].copy()
    pts = (kp - np.array([x0, y0])).astype(np.int32)
    cv2.polylines(crop, [pts], True, (0, 255, 0) if ok else (0, 0, 255), 1, cv2.LINE_AA)
    c_r = cv2.resize(crop, (cell - 4, cell - 4), interpolation=cv2.INTER_LINEAR)
    cv2.putText(c_r, line1, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 255, 180) if ok else (90, 90, 255), 1, cv2.LINE_AA)
    cv2.putText(c_r, line2, (4, cell - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (235, 235, 235), 1, cv2.LINE_AA)

    dst = np.array([[0, 0], [0, 63], [63, 63], [63, 0]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(kp, dst)
    rect = cv2.warpPerspective(img, H, (64, 64))
    g = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY).astype(np.float32)
    inner = g[4:60, 12:52]
    p1, p99 = float(np.percentile(inner, 1)), float(np.percentile(inner, 99))
    st = np.clip((g - p1) / max(p99 - p1, 1.0) * 255.0, 0, 255).astype(np.uint8)
    s_r = cv2.resize(cv2.cvtColor(st, cv2.COLOR_GRAY2BGR), (cell - 4, cell - 4), interpolation=cv2.INTER_NEAREST)
    cv2.putText(s_r, f"str[{int(p1)},{int(p99)}]", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 230, 255), 1, cv2.LINE_AA)
    return np.hstack([c_r, s_r])


def save_pair_sheet(entries: list[dict], title: str, out_path: Path, cell: int = 176, cols: int = 3) -> None:
    if not entries:
        return
    tw = (cell - 4) * 2 + 6
    rows = (len(entries) + cols - 1) // cols
    canvas = np.full((rows * cell + 36, cols * tw, 3), 22, dtype=np.uint8)
    cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 255), 1, cv2.LINE_AA)
    for idx, e in enumerate(entries):
        ri, ci = divmod(idx, cols)
        r = e["res"]
        ctag = ["R", "B", "G"][e["color"]]
        tile = make_zoom_pair(
            e["img"],
            e["kp"],
            cell,
            f"{e['id']} {ctag}{e['veh']} [{r['fail_reason']}] cos={r['cos_los']:.2f}({r['incidence_deg']:.0f}d)",
            f"dp={r['d_perp_640']:.1f} ncc={r['ncc_inlier']:.2f} snr={r['snr_inlier']:.2f} ze={r['z_col_eff']:.1f}",
            bool(e["ok"]),
        )
        px = ci * tw + 3
        py = ri * cell + 36 + 2
        canvas[py : py + cell - 4, px : px + tile.shape[1]] = tile
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])


def save_neg_sheet(entries: list[tuple[str, np.ndarray, dict]], out_path: Path, tw: int = 240, th: int = 148, cols: int = 4) -> None:
    if not entries:
        return
    rows = (len(entries) + cols - 1) // cols
    canvas = np.full((rows * th + 34, cols * tw, 3), 22, dtype=np.uint8)
    cv2.putText(
        canvas,
        "Symmetric Layer 3 ISP Negatives (RMUC Mode B + COCO/ImageNet) - same distortion/exposure/AWB/BL/noise/BayerRG8",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 230, 255),
        1,
        cv2.LINE_AA,
    )
    for idx, (tag, im, meta) in enumerate(entries):
        ri, ci = divmod(idx, cols)
        tile = cv2.resize(im, (tw - 4, th - 4), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"{tag} {meta['regime']} x{meta['exp_scale']:.2f} d={int(meta['distorted'])}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
        px = ci * tw + 2
        py = ri * th + 34 + 2
        canvas[py : py + th - 4, px : px + tw - 4] = tile
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def format_yolo_line(col: int, veh: int, kp_norm: np.ndarray) -> str:
    ka = np.clip(kp_norm, 0.0, 1.0)
    xs, ys = ka[:, 0], ka[:, 1]
    cx = float((xs.min() + xs.max()) * 0.5)
    cy = float((ys.min() + ys.max()) * 0.5)
    bw = float(xs.max() - xs.min())
    bh = float(ys.max() - ys.min())
    k_str = " ".join(f"{float(ka[i, 0]):.6f} {float(ka[i, 1]):.6f} 2" for i in range(4))
    return f"{int(col)} {int(veh)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {k_str}"


def process_positive_frame(item: dict, cfg: DictConfig, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    bg = cv2.imread(item["erased_bg"])
    if bg is None:
        return {"status": "skip_io", "id": item["id"]}

    ch_img, cw_img = bg.shape[:2]
    comp = bg.copy()
    pass_alpha_list: list[tuple[np.ndarray, dict | None]] = []
    # Each object tuple: (col, veh, clean_kp_norm, is_primary, pass_idx, clean_rgba, crop, pnp, orig_cos_los, armor_size)
    objs: list[dict] = []

    for pass_idx, armor in enumerate(item["armors"]):
        fg_rgba = cv2.imread(armor["render_rgba"], cv2.IMREAD_UNCHANGED)
        if fg_rgba is None:
            continue
        if fg_rgba.ndim == 3 and fg_rgba.shape[2] == 4:
            pass_alpha_list.append((fg_rgba[:, :, 3] > 64, armor.get("crop")))
        else:
            pass_alpha_list.append((np.zeros((1, 1), dtype=bool), armor.get("crop")))

        prim_kp = np.clip(np.asarray(armor["gt_kpts_norm"], dtype=np.float32), 0.0, 1.0)
        extra_list = armor.get("extra_plates", [])
        extra_kps = [np.clip(np.asarray(ep["gt_kpts_norm"], dtype=np.float32), 0.0, 1.0) for ep in extra_list]

        comp = layer2_fuse_armor_pass(
            bg_bgr=comp,
            fg_rgba=fg_rgba,
            optical=armor.get("optical", {}),
            target_color=int(armor["target_color"]),
            kps_norm_list=[prim_kp, *extra_kps],
            rng=rng,
            cfg_f=cfg.fusion,
            crop=armor.get("crop"),
        )

        tcol = int(armor["target_color"])
        tveh = int(armor["target_vehicle"])
        pnp_prim = armor.get("pnp")
        objs.append(
            {
                "col": tcol,
                "veh": tveh,
                "clean_kp": prim_kp,
                "is_primary": True,
                "pass_idx": len(pass_alpha_list) - 1,
                "clean_rgba": fg_rgba,
                "crop": armor.get("crop"),
                "pnp": pnp_prim,
                "cos_los": compute_cos_los(pnp_prim),
                "armor_size": str(armor.get("armor_size", "small")),
            }
        )
        for ep, ekp in zip(extra_list, extra_kps):
            objs.append(
                {
                    "col": tcol,
                    "veh": tveh,
                    "clean_kp": ekp,
                    "is_primary": False,
                    "pass_idx": len(pass_alpha_list) - 1,
                    "clean_rgba": fg_rgba,
                    "crop": armor.get("crop"),
                    "pnp": None,  # don't apply primary plate's pose to companion plate
                    "cos_los": float(ep.get("cos_view", 1.0)),
                    "armor_size": str(ep.get("armor_size", armor.get("armor_size", "small"))),
                }
            )

    if not objs:
        return {"status": "skip_io", "id": item["id"]}

    # Cross-pass occlusion check (same safe logic as ADR-03: later pass alpha covering >20% earlier target)
    cross_occ_max = float(cfg.build.cross_pass_occ_max)
    if len(pass_alpha_list) > 1:
        later_union = np.zeros((ch_img, cw_img), dtype=np.uint8)
        for pi in range(len(pass_alpha_list) - 1, -1, -1):
            for o in objs:
                if o["pass_idx"] != pi:
                    continue
                kp_px = np.round(o["clean_kp"] * np.array([cw_img, ch_img], dtype=np.float32)).astype(np.int32)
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
                    if cov / float(area_p) > cross_occ_max:
                        return {
                            "status": "drop_frame",
                            "id": item["id"],
                            "track": str(item.get("track", "unk")),
                            "reason": "cross_pass_occ",
                            "color": str(o["col"]),
                            "cos_los_bin": cos_los_bin(o["cos_los"]),
                        }
            am, crop_m = pass_alpha_list[pi]
            if crop_m is not None:
                cx0, cy0 = int(crop_m["x"]), int(crop_m["y"])
                ah, aw = am.shape[:2]
                later_union[cy0 : cy0 + ah, cx0 : cx0 + aw] |= am.astype(np.uint8)
            elif am.shape[:2] == (ch_img, cw_img):
                later_union |= am.astype(np.uint8)

    # Layer 3: unified single-pass global-shutter ISP + JPEG round-trip
    out_dec, kps_final, jpeg_bytes, isp_meta = layer3_camera_isp_multi(
        comp,
        [o["clean_kp"] for o in objs],
        rng,
        cfg.camera_isp,
    )

    # Post-pipeline v2 visibility gate on FINAL decoded JPEG @640
    kept_lines: list[str] = []
    kept_objs_stats: list[dict] = []
    dropped_extras: list[dict] = []
    first_diag_rec: dict | None = None
    drop_frame = False
    drop_reason = ""
    drop_col = ""
    drop_cbin = ""

    for o, kp_fin in zip(objs, kps_final):
        res = evaluate_armor_visibility(
            img_bgr=out_dec,
            final_kp_norm=kp_fin,
            clean_rgba=o["clean_rgba"],
            clean_crop=o["crop"],
            clean_kp_norm=o["clean_kp"],
            target_color=o["col"],
            pnp=o["pnp"],
            cfg_vis=cfg.visibility,
        )
        ok_vis = (res is not None) and bool(res["all_ok"])
        if first_diag_rec is None and res is not None:
            first_diag_rec = {"res": res, "kp": kp_fin, "color": o["col"], "veh": o["veh"], "ok": ok_vis}
        if not ok_vis:
            r_tag = "geom" if res is None else str(res["fail_reason"])
            if o["is_primary"]:
                drop_frame = True
                drop_reason = r_tag
                drop_col = str(o["col"])
                drop_cbin = cos_los_bin(o["cos_los"])
                first_diag_rec = {"res": res, "kp": kp_fin, "color": o["col"], "veh": o["veh"], "ok": False}
                break
            dropped_extras.append({"reason": r_tag, "color": str(o["col"]), "cos_los_bin": cos_los_bin(o["cos_los"])})
            continue

        kept_lines.append(format_yolo_line(o["col"], o["veh"], kp_fin))
        kept_objs_stats.append(
            {
                "col": o["col"],
                "veh": o["veh"],
                "size": o["armor_size"],
                "is_primary": o["is_primary"],
                "cos_los_bin": cos_los_bin(o["cos_los"]),
                "cos_los": float(res["cos_los"]),
                "ncc_inlier": float(res["ncc_inlier"]),
                "snr_inlier": float(res["snr_inlier"]),
                "z_col_eff": float(res["z_col_eff"]),
            }
        )

    if drop_frame or not kept_lines:
        return {
            "status": "drop_frame",
            "id": item["id"],
            "track": str(item.get("track", "unk")),
            "reason": drop_reason or "empty",
            "color": drop_col or str(objs[0]["col"]),
            "cos_los_bin": drop_cbin or cos_los_bin(objs[0]["cos_los"]),
            "img": out_dec,
            "diag": first_diag_rec,
            "isp": isp_meta,
        }

    return {
        "status": "keep",
        "id": item["id"],
        "track": str(item.get("track", "unk")),
        "jpeg_bytes": jpeg_bytes,
        "labels": kept_lines,
        "kept_objs": kept_objs_stats,
        "dropped_extras": dropped_extras,
        "img": out_dec,
        "diag": first_diag_rec,
        "isp": isp_meta,
    }


_WORKER_CFG = None


def _init_worker(cfg_dict: dict) -> None:
    global _WORKER_CFG
    cv2.setNumThreads(1)
    _WORKER_CFG = OmegaConf.create(cfg_dict)


def _worker_task(args: tuple[dict, int, bool]) -> dict:
    item, seed, keep_img = args
    out = process_positive_frame(item, _WORKER_CFG, seed)
    if not keep_img:
        out.pop("img", None)
    return out


@hydra.main(version_base=None, config_path=str(ROOT / "configs"), config_name="synth/plan_a3c_build")
def main(cfg: DictConfig) -> None:
    t0 = time.time()
    out_root = Path(cfg.build.out_root)
    ds_dir = out_root / cfg.build.ds_name
    preview_only = bool(cfg.build.preview_only)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "effective_config.yaml").write_text(OmegaConf.to_yaml(cfg))

    src_root = Path(cfg.build.src_exp_root)
    meta_items = json.loads((src_root / "bf3d_work/render_meta.json").read_text())["items"]
    rng = np.random.default_rng(int(cfg.build.seed))

    if preview_only:
        # Prioritize oblique boundary samples (cos_los <= 0.40) + random general frames
        oblique = []
        general = []
        for it in meta_items:
            cl = min(compute_cos_los(a.get("pnp")) for a in it["armors"])
            if cl <= 0.40:
                oblique.append(it)
            else:
                general.append(it)
        rng.shuffle(oblique)
        rng.shuffle(general)
        n_ob = min(len(oblique), max(24, int(cfg.build.preview_limit) // 2))
        n_gen = max(0, int(cfg.build.preview_limit) - n_ob)
        items = oblique[:n_ob] + general[:n_gen]
        print(f"[build_plan_a3c] PREVIEW ONLY: {len(items)} frames ({n_ob} oblique cos_los<=0.40 + {n_gen} general)")
    else:
        items = meta_items
        if int(cfg.build.max_frames) > 0:
            items = items[: int(cfg.build.max_frames)]
        if ds_dir.exists():
            shutil.rmtree(ds_dir)
        for sub in ("images/train", "labels/train", "images/val", "labels/val"):
            (ds_dir / sub).mkdir(parents=True, exist_ok=True)
        print(f"[build_plan_a3c] FULL BUILD: {len(items)} frames -> {ds_dir}")

    # Deterministic per-frame seed array
    frame_seeds = rng.integers(0, 2**31 - 1, size=len(items))

    # Tracking stats
    kept_frames = 0
    dropped_frames = 0
    track_counts: Counter[str] = Counter()
    drop_by_reason: Counter[str] = Counter()
    drop_by_color: Counter[str] = Counter()
    drop_by_cbin: Counter[str] = Counter()
    kept_by_cbin: Counter[str] = Counter()
    kept_veh: Counter[int] = Counter()
    kept_col: Counter[int] = Counter()
    kept_size: Counter[str] = Counter()
    kept_extras = 0
    dropped_extras_reason: Counter[str] = Counter()
    dropped_extras_col: Counter[str] = Counter()
    isp_regime: Counter[str] = Counter()
    ncc_list: list[float] = []
    snr_list: list[float] = []
    ze_lit_list: list[float] = []

    oblique_kept: list[dict] = []
    oblique_drop: list[dict] = []
    general_kept: list[dict] = []
    general_drop: list[dict] = []

    def _consume_result(out: dict, idx: int) -> None:
        nonlocal kept_frames, dropped_frames, kept_extras
        if out["status"] == "skip_io":
            return
        if "isp" in out:
            isp_regime[out["isp"]["regime"]] += 1

        diag = out.get("diag")
        is_oblique_sample = diag is not None and diag["res"] is not None and float(diag["res"]["cos_los"]) <= 0.40

        if out["status"] == "drop_frame":
            dropped_frames += 1
            drop_by_reason[out["reason"]] += 1
            drop_by_color[out["color"]] += 1
            drop_by_cbin[out["cos_los_bin"]] += 1
            if diag is not None and diag["res"] is not None and "img" in out:
                entry = {"id": out["id"], "img": out["img"], **diag}
                if is_oblique_sample and len(oblique_drop) < 9:
                    oblique_drop.append(entry)
                elif (not is_oblique_sample) and len(general_drop) < 9:
                    general_drop.append(entry)
            return

        kept_frames += 1
        track_counts[out["track"]] += 1
        prim_cbin = out["kept_objs"][0]["cos_los_bin"]
        kept_by_cbin[prim_cbin] += 1
        for ko in out["kept_objs"]:
            kept_veh[ko["veh"]] += 1
            kept_col[ko["col"]] += 1
            kept_size[ko["size"]] += 1
            if not ko["is_primary"]:
                kept_extras += 1
            ncc_list.append(ko["ncc_inlier"])
            snr_list.append(ko["snr_inlier"])
            if ko["col"] in (0, 1):
                ze_lit_list.append(ko["z_col_eff"])
        for de in out["dropped_extras"]:
            dropped_extras_reason[de["reason"]] += 1
            dropped_extras_col[de["color"]] += 1

        if diag is not None and diag["res"] is not None and "img" in out:
            entry = {"id": out["id"], "img": out["img"], **diag}
            if is_oblique_sample and len(oblique_kept) < 9:
                oblique_kept.append(entry)
            elif (not is_oblique_sample) and len(general_kept) < 9:
                general_kept.append(entry)

        if not preview_only:
            stem = f"{cfg.build.img_prefix}{out['id']}"
            (ds_dir / "images/train" / f"{stem}.jpg").write_bytes(out["jpeg_bytes"])
            (ds_dir / "labels/train" / f"{stem}.txt").write_text("\n".join(out["labels"]) + "\n")

        if (idx + 1) % 1000 == 0 or (idx + 1) == len(items):
            el = time.time() - t0
            print(f"  progress {idx + 1}/{len(items)} | kept={kept_frames} drop={dropped_frames} | {el:.1f}s", flush=True)

    n_workers = max(1, int(cfg.build.workers))
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    if n_workers == 1 or len(items) <= 20:
        for idx, it in enumerate(items):
            _consume_result(process_positive_frame(it, cfg, int(frame_seeds[idx])), idx)
    else:
        print(f"[build_plan_a3c] Parallel workers={n_workers}")
        chunk = 16
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(cfg_dict,)) as ex:
            tasks = [(it, int(frame_seeds[idx]), preview_only or (idx < 400)) for idx, it in enumerate(items)]
            for idx, out in enumerate(ex.map(_worker_task, tasks, chunksize=chunk)):
                _consume_result(out, idx)

    # ---- Negatives: 100% symmetric Layer 3 single-pass ISP ----
    neg_counts: Counter[str] = Counter()
    neg_preview: list[tuple[str, np.ndarray, dict]] = []
    neg_specs = [
        ("rmuc", Path(cfg.build.neg_rmuc_dir), 8 if preview_only else int(cfg.build.neg_rmuc_n)),
        ("coco", Path(cfg.build.neg_coco_dir), 8 if preview_only else int(cfg.build.neg_coco_n)),
    ]
    neg_written = 0
    for src_tag, src_dir, target_n in neg_specs:
        if not src_dir.exists() or target_n <= 0:
            print(f"[build_plan_a3c] WARN: neg dir missing or 0: {src_dir}")
            continue
        files = [p for p in sorted(src_dir.rglob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        rng.shuffle(files)
        got = 0
        for p in files:
            if got >= target_n:
                break
            im_n = cv2.imread(str(p))
            if im_n is None:
                continue
            im_dec, _, jb, isp_m = layer3_camera_isp_multi(im_n, [], rng, cfg.camera_isp)
            if len(neg_preview) < 16 and got < 8:
                neg_preview.append((src_tag, im_dec, isp_m))
            if not preview_only:
                stem = f"neg_{src_tag}_{neg_written:05d}_{p.stem}"
                (ds_dir / "images/train" / f"{stem}.jpg").write_bytes(jb)
                (ds_dir / "labels/train" / f"{stem}.txt").write_text("")
            neg_written += 1
            neg_counts[src_tag] += 1
            got += 1

    # ---- Optional pure procedural structured hard negatives (same Layer 3 ISP) ----
    neg_proc_n = 8 if preview_only and int(cfg.build.get("neg_proc_n", 0)) > 0 else int(cfg.build.get("neg_proc_n", 0))
    if neg_proc_n > 0:
        from data_pipeline.procedural_hard_negs import generate_procedural_hard_neg

        bg_pool: list[Path] = []
        for bd in (Path(cfg.build.neg_rmuc_dir), Path(cfg.build.neg_coco_dir)):
            if bd.exists():
                bg_pool.extend(p for p in sorted(bd.rglob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for pi in range(neg_proc_n):
            base_bg = None
            if bg_pool and rng.random() < 0.75:
                bp = bg_pool[int(rng.integers(0, len(bg_pool)))]
                base_bg = cv2.imread(str(bp))
            im_proc = generate_procedural_hard_neg(rng, base_bg=base_bg, w=1280, h=720)
            im_dec, _, jb, isp_m = layer3_camera_isp_multi(im_proc, [], rng, cfg.camera_isp)
            if pi < 8:
                neg_preview.append(("proc", im_dec, isp_m))
            if not preview_only:
                stem = f"neg_proc_{neg_written:05d}"
                (ds_dir / "images/train" / f"{stem}.jpg").write_bytes(jb)
                (ds_dir / "labels/train" / f"{stem}.txt").write_text("")
            neg_written += 1
            neg_counts["proc"] += 1

    # ---- Hardlink frozen val split + write data.yaml ----
    val_kept = 0
    if not preview_only:
        src_val = Path(cfg.build.src_val_dir)
        for sub in ("images/val", "labels/val"):
            for fp in sorted((src_val / sub).iterdir()):
                if fp.is_file():
                    dst = ds_dir / sub / fp.name
                    if not dst.exists():
                        os.link(fp, dst)
        val_kept = len(list((ds_dir / "images/val").glob("*")))
        data_yaml = {
            "path": str(ds_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "nc": 21,
            "nc_vehicle": 7,
            "nc_color": 3,
            "kpt_shape": [4, 3],
            "flip_idx": [3, 2, 1, 0],
            "names": NAMES_21,
            "vehicle_names": VEHICLE_NAMES,
        }
        (ds_dir / "data.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(data_yaml)))

    # ---- Save preview contact sheets ----
    cell = int(cfg.viz.cell_px)
    cols = int(cfg.viz.n_cols)
    save_pair_sheet(
        oblique_kept + oblique_drop,
        f"PlanA3c Oblique Boundary (cos_los<=0.40, NO hard yaw cap): Top=KEPT ({len(oblique_kept)}) | Bot=DROPPED ({len(oblique_drop)})",
        out_root / "preview_oblique_boundary.jpg",
        cell=cell,
        cols=cols,
    )
    save_pair_sheet(
        general_kept[:6] + general_drop[:6],
        f"PlanA3c General Samples: Top=KEPT | Bot=DROPPED (total drop={dropped_frames}/{len(items)})",
        out_root / "preview_kept_vs_dropped.jpg",
        cell=cell,
        cols=cols,
    )
    save_neg_sheet(neg_preview, out_root / "preview_neg_isp.jpg")

    stats = {
        "preview_only": preview_only,
        "elapsed_s": round(time.time() - t0, 1),
        "input_frames": len(items),
        "pos_kept_frames": kept_frames,
        "pos_kept_pct": round(100.0 * kept_frames / max(1, len(items)), 2),
        "pos_by_track": dict(track_counts),
        "dropped_frames_vis": dropped_frames,
        "dropped_frames_vis_by_reason": dict(drop_by_reason),
        "dropped_frames_vis_by_color": dict(sorted(drop_by_color.items())),
        "kept_by_cos_los_bin": dict(sorted(kept_by_cbin.items())),
        "dropped_by_cos_los_bin": dict(sorted(drop_by_cbin.items())),
        "kept_instances_total": sum(kept_veh.values()),
        "kept_extra_plates": kept_extras,
        "dropped_extra_plates_by_reason": dict(dropped_extras_reason),
        "dropped_extra_plates_by_color": dict(sorted(dropped_extras_col.items())),
        "kept_veh": dict(sorted(kept_veh.items())),
        "kept_col": dict(sorted(kept_col.items())),
        "kept_size": dict(sorted(kept_size.items())),
        "isp_regime": dict(isp_regime),
        "median_ncc_inlier": round(float(np.median(ncc_list)), 3) if ncc_list else 0.0,
        "median_snr_inlier": round(float(np.median(snr_list)), 3) if snr_list else 0.0,
        "median_z_col_eff_lit": round(float(np.median(ze_lit_list)), 2) if ze_lit_list else 0.0,
        "neg_total": neg_written,
        "neg_by_source": dict(neg_counts),
        "train_total": kept_frames + neg_written,
        "val_kept": val_kept,
    }
    stats_name = "preview_stats.json" if preview_only else f"{cfg.build.ds_name}_stats.json"
    (out_root / stats_name).write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"[build_plan_a3c] Done in {stats['elapsed_s']}s:\n{json.dumps(stats, indent=2, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
