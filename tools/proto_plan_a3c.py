#!/usr/bin/env python3
"""PlanA3c 3-layer Hydra synthesis prototype (apples-to-apples vs PlanA3b_8000).

Leaves legacy pure_synth_v2.py and synth_3d_backfill.py untouched.
Reuses already-rendered clean render_rgba + erased_bg from render_meta.json to
demonstrate the decoupled 3-layer design:
  - Layer 1 (priors):   sample batch + pinned diagnostic probe IDs
  - Layer 2 (fusion):   foreground-only optical fusion (NO camera WB/BL/noise)
  - Layer 3 (camera_isp): single-pass physical global-shutter ISP (4/6 split)
                        radial distortion -> optional single defocus -> exposure/shoulder
                        -> single AWB -> single black-level + shot/read noise
                        -> BayerRG8 demosaic -> JPEG
  - Post-gate (visibility): shared tools/visibility_gate.py on FINAL decoded JPEG @640

Usage:
  python3 tools/proto_plan_a3c.py
  python3 tools/proto_plan_a3c.py priors.max_samples=600 camera_isp.tail_exp_min=0.10
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import hydra
import matplotlib
import numpy as np
from omegaconf import DictConfig, OmegaConf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visibility_gate import evaluate_armor_visibility  # noqa: E402


def layer2_fuse_armor(
    bg_bgr: np.ndarray,
    fg_rgba: np.ndarray,
    optical: dict,
    target_color: int,
    clean_kp_norm: np.ndarray,
    rng: np.random.Generator,
    cfg_f: DictConfig,
    crop: dict | None = None,
) -> np.ndarray:
    """Layer 2: Foreground-only optical integration.

    Explicitly omits camera-level WB jitter, black-level lift, and sensor noise
    (all moved to unified single-pass Layer 3 physical camera ISP).
    """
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
        roi_kp = np.column_stack(
            [
                (clean_kp_norm[:, 0] * fw - rx0) / float(rw),
                (clean_kp_norm[:, 1] * fh - ry0) / float(rh),
            ]
        ).astype(np.float32)
        roi_comp = layer2_fuse_armor(roi_bg, roi_fg, optical, target_color, roi_kp, rng, cfg_f, crop=None)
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

    # 1. Mild sticker midtone alignment to background scene lighting (higher floor than A3b!)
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

    # 2. Gentle ambient scene tint match (replaces doubled full WB jitter; camera AWB lives in Layer 3)
    wb_bgr = np.asarray(optical.get("wb_bgr", [1.0, 1.0, 1.0]), dtype=np.float32)
    # Damp extreme scene color casts toward neutral so lit plates don't invert in blue/warm halls
    wb_soft = np.clip(1.0 + (wb_bgr - 1.0) * 0.55, 0.78, 1.25)
    non_led_w = np.ones((h, w, 1), dtype=np.float32) if is_off else np.clip((195.0 - fg_gray) / 55.0, 0.0, 1.0)[..., None]
    fg_bgr = fg_bgr * (1.0 + (wb_soft[None, None, :] - 1.0) * non_led_w)

    ys, xs = np.where(mask)
    armor_diag = max(math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min())), 16.0)

    # 3. HDR lightbar white-core + colored additive bloom (4/6 nominal/tail split)
    bloom = np.zeros((h, w, 3), dtype=np.float32)
    if not is_off:
        pts = clean_kp_norm * np.array([w, h], dtype=np.float32)
        led_spatial_mask = np.zeros((h, w), dtype=np.float32)
        thick_ratio = float(rng.uniform(0.14, 0.20) if is_nom else rng.uniform(0.16, 0.25))
        bar_thick = max(3, int(round(armor_diag * thick_ratio)))
        cv2.line(led_spatial_mask, tuple(pts[0].astype(int)), tuple(pts[1].astype(int)), 1.0, bar_thick)
        cv2.line(led_spatial_mask, tuple(pts[2].astype(int)), tuple(pts[3].astype(int)), 1.0, bar_thick)
        led_spatial_mask = cv2.GaussianBlur(led_spatial_mask, (0, 0), sigmaX=max(1.2, bar_thick * 0.28))

        if int(target_color) == 0:
            led_ch = np.maximum(fg_bgr[:, :, 2] - 0.55 * fg_bgr[:, :, 0], fg_gray)
            tint_bgr = np.array([float(rng.uniform(0.02, 0.10)), float(rng.uniform(0.10, 0.28)), 1.0], dtype=np.float32)
        else:
            led_ch = np.maximum(fg_bgr[:, :, 0] - 0.55 * fg_bgr[:, :, 2], fg_gray)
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
        fg_bgr = fg_bgr + (led_core ** 1.25)[..., None] * white_boost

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

    # 5. Single-pass foreground PSF blur (clean/mild/moderate)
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

    # 6. Contact shadow (AO) + edge spill + additive bloom (NO duplicate noise/BL here!)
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


def layer3_camera_isp(
    img_bgr: np.ndarray,
    kpts_norm: np.ndarray,
    rng: np.random.Generator,
    cfg_isp: DictConfig,
) -> tuple[np.ndarray, np.ndarray, int, dict]:
    """Layer 3: Single-pass unified physical global-shutter camera ISP.

    Exact physical order (symmetric for pos & neg):
      1. Radial distortion (k1, k2) w/ 6-iter fixed-point inverse remap + forward GT warp
      2. Optional mild global defocus PSF
      3. Exposure scaling (4/6 nominal/tail split) + gentle LED-preserving shoulder
      4. Single-pass continuous AWB channel jitter
      5. Single-pass black level + shot/read noise (applied BEFORE BayerRG8!)
      6. BayerRG8 mosaic + COLOR_BayerRG2RGB bilinear demosaic (hikrobot.cpp)
      7. JPEG encode/decode (so post-gate sees the exact training pixels!)
    """
    h, w = img_bgr.shape[:2]
    out = img_bgr.astype(np.float32)
    kp_out = np.asarray(kpts_norm, dtype=np.float32).copy()
    is_nom = rng.random() < float(cfg_isp.nominal_prob)

    # 1. Radial distortion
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
        for i in range(4):
            ux = (float(kp_out[i, 0]) * w - cx) / f
            uy = (float(kp_out[i, 1]) * h - cy) / f
            r2 = ux * ux + uy * uy
            s = float(np.clip(1.0 + k1 * r2 + k2 * r2 * r2, 0.70, 1.35))
            kp_out[i, 0] = float(np.clip((ux * s * f + cx) / float(w), 0.0, 1.0))
            kp_out[i, 1] = float(np.clip((uy * s * f + cy) / float(h), 0.0, 1.0))

    # 2. Optional mild global defocus
    if rng.random() < float(cfg_isp.defocus_prob):
        sig = float(rng.uniform(float(cfg_isp.defocus_sigma_range[0]), float(cfg_isp.defocus_sigma_range[1])))
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sig)

    # 3. Single-pass exposure DR (4/6 nominal/tail split) + gentle LED protection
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

    # 5. Single-pass black level + physical shot/read noise BEFORE BayerRG8!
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

    # 6. BayerRG8 mosaic -> COLOR_BayerRG2RGB bilinear demosaic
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

    # 7. Exact JPEG encode/decode round-trip (matches training disk image)
    jpeg_q = int(rng.integers(int(cfg_isp.jpeg_q_range[0]), int(cfg_isp.jpeg_q_range[1])))
    ok, buf = cv2.imencode(".jpg", out_u8, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
    if ok:
        out_u8 = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    isp_meta = {
        "regime": "nom" if is_nom else "tail",
        "distorted": distorted,
        "k1": round(k1, 4),
        "exp_scale": round(exp_scale, 3),
        "awb_j": round(awb_j, 3),
        "bl": round(bl, 2),
        "jpeg_q": jpeg_q,
    }
    return out_u8, kp_out, jpeg_q, isp_meta


def parse_first_label_line(lbl_path: Path) -> tuple[int, int, np.ndarray] | None:
    if not lbl_path.exists():
        return None
    for line in lbl_path.read_text().splitlines():
        ps = line.strip().split()
        if len(ps) < 17:
            continue
        kpts = np.array([[float(ps[6]), float(ps[7])], [float(ps[9]), float(ps[10])], [float(ps[12]), float(ps[13])], [float(ps[15]), float(ps[16])]], dtype=np.float32)
        return int(ps[0]), int(ps[1]), kpts
    return None


def make_zoom_pair(img: np.ndarray, kp_norm: np.ndarray, cell: int, title: str, sub: str, ok: bool) -> np.ndarray:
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
    cv2.putText(c_r, title, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 255, 180) if ok else (90, 90, 255), 1, cv2.LINE_AA)
    cv2.putText(c_r, sub, (4, cell - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (235, 235, 235), 1, cv2.LINE_AA)

    dst = np.array([[0, 0], [0, 63], [63, 63], [63, 0]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(kp, dst)
    rect = cv2.warpPerspective(img, H, (64, 64))
    g = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY).astype(np.float32)
    inner = g[4:60, 12:52]
    p1, p99 = float(np.percentile(inner, 1)), float(np.percentile(inner, 99))
    st = np.clip((g - p1) / max(p99 - p1, 1.0) * 255.0, 0, 255).astype(np.uint8)
    s_r = cv2.resize(cv2.cvtColor(st, cv2.COLOR_GRAY2BGR), (cell - 4, cell - 4), interpolation=cv2.INTER_NEAREST)
    cv2.putText(s_r, f"str[{int(p1)},{int(p99)}]", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 230, 255), 1, cv2.LINE_AA)
    return np.hstack([c_r, s_r])


def save_showcase(rows_data: list[dict], out_path: Path, cell: int = 152) -> None:
    if not rows_data:
        return
    # 2 samples per row -> each sample has [A3b | A3b_str | A3c | A3c_str]
    pair_w = (cell - 4) * 4 + 12
    cols = 2
    n_rows = (len(rows_data) + cols - 1) // cols
    canvas = np.full((n_rows * cell + 34, cols * pair_w, 3), 22, dtype=np.uint8)
    cv2.putText(
        canvas,
        "PlanA3b (old double-ISP)  vs  PlanA3c (Hydra 3-layer single-pass ISP, 4/6 split)   |   Per sample: [A3b | str | A3c | str]",
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 230, 255),
        1,
        cv2.LINE_AA,
    )
    for idx, d in enumerate(rows_data):
        ri, ci = divmod(idx, cols)
        rb, rc = d["res_b"], d["res_c"]
        c_tag = ["R", "B", "G"][d["color"]]
        left = make_zoom_pair(
            d["img_b"], d["kp_b"], cell,
            f"A3b {d['id']} {c_tag}{d['veh']} [{rb['fail_reason']}]",
            f"ncc={rb['ncc_inlier']:.2f} snr={rb['snr_inlier']:.2f} ze={rb['z_col_eff']:.1f}",
            rb["all_ok"],
        )
        right = make_zoom_pair(
            d["img_c"], d["kp_c"], cell,
            f"A3c ({d['isp']['regime']},x{d['isp']['exp_scale']:.2f}) [{rc['fail_reason']}]",
            f"ncc={rc['ncc_inlier']:.2f} snr={rc['snr_inlier']:.2f} ze={rc['z_col_eff']:.1f}",
            rc["all_ok"],
        )
        sep = np.full((cell - 4, 4, 3), 80, dtype=np.uint8)
        tile = np.hstack([left, sep, right])
        px = ci * pair_w + 4
        py = ri * cell + 34 + 2
        canvas[py : py + cell - 4, px : px + tile.shape[1]] = tile
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])


def save_kept_vs_dropped(kept: list[dict], dropped: list[dict], n_kept_tot: int, n_drop_tot: int, out_path: Path, cell: int = 160) -> None:
    def pick(lst: list[dict], n: int) -> list[dict]:
        if len(lst) <= n:
            return lst
        return [lst[int(i * (len(lst) - 1) / (n - 1))] for i in range(n)]

    sel_k = pick(kept, 6)
    sel_d = pick(dropped, 6)
    # 3 samples per row -> each sample is [img | stretched]
    tw = (cell - 4) * 2 + 6
    cols = 3
    all_rows = sel_k + sel_d
    n_rows = max(1, (len(all_rows) + cols - 1) // cols)
    canvas = np.full((n_rows * cell + 36, cols * tw, 3), 22, dtype=np.uint8)
    cv2.putText(
        canvas,
        f"PlanA3c v2 Gate: Top 2 rows = KEPT (green, n={n_kept_tot})  |  Bottom 2 rows = DROPPED (red, n={n_drop_tot})",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 230, 255),
        1,
        cv2.LINE_AA,
    )
    for idx, d in enumerate(all_rows):
        ri, ci = divmod(idx, cols)
        rc = d["res_c"]
        c_tag = ["R", "B", "G"][d["color"]]
        tile = make_zoom_pair(
            d["img_c"], d["kp_c"], cell,
            f"{d['id']} {c_tag}{d['veh']} [{rc['fail_reason']}] x{d['isp']['exp_scale']:.2f}",
            f"ncc={rc['ncc_inlier']:.2f} snr={rc['snr_inlier']:.2f} ze={rc['z_col_eff']:.1f}",
            rc["all_ok"],
        )
        px = ci * tw + 3
        py = ri * cell + 36 + 2
        canvas[py : py + cell - 4, px : px + tile.shape[1]] = tile
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])


def save_dist_comparison(res_b: list[dict], res_c: list[dict], cfg_vis: DictConfig, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.6), dpi=130)

    # 1. ncc_inlier
    ax = axes[0]
    ax.hist([np.clip(r["ncc_inlier"], -0.4, 1.0) for r in res_b], bins=36, alpha=0.50, color="#7f7f7f", label="PlanA3b (old)")
    ax.hist([np.clip(r["ncc_inlier"], -0.4, 1.0) for r in res_c], bins=36, alpha=0.68, color="#2ca02c", label="PlanA3c (new)")
    ax.axvline(float(cfg_vis.digit.min_ncc_inlier), color="#d62728", linestyle="--", lw=1.6)
    ax.set_title("Digit Inlier NCC", fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # 2. snr_inlier
    ax = axes[1]
    ax.hist([np.clip(r["snr_inlier"], 0.0, 8.0) for r in res_b], bins=36, alpha=0.50, color="#7f7f7f", label="PlanA3b (old)")
    ax.hist([np.clip(r["snr_inlier"], 0.0, 8.0) for r in res_c], bins=36, alpha=0.68, color="#1f77b4", label="PlanA3c (new)")
    ax.axvline(float(cfg_vis.digit.min_snr_inlier), color="#d62728", linestyle="--", lw=1.6)
    ax.set_title("Digit Inlier SNR (clipped 8)", fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # 3. z_col_eff (lit R/B)
    ax = axes[2]
    ax.hist([np.clip(r["z_col_eff"], -8.0, 30.0) for r in res_b if r["color"] in (0, 1)], bins=36, alpha=0.50, color="#7f7f7f", label="PlanA3b (old)")
    ax.hist([np.clip(r["z_col_eff"], -8.0, 30.0) for r in res_c if r["color"] in (0, 1)], bins=36, alpha=0.68, color="#e15759", label="PlanA3c (new)")
    ax.axvline(float(cfg_vis.color.min_z_col_rel), color="black", linestyle="--", lw=1.6)
    ax.set_title("Color eff SNR max(abs, rel) (Lit R/B)", fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # 4. Pass/fail bars
    ax = axes[3]
    n = max(1, len(res_b))
    cats = ["Geom\nfail", "Digit\nfail", "Color\nfail", "TOTAL\nKEPT"]
    vb = [
        100.0 * sum(1 for r in res_b if not r["geom_ok"]) / n,
        100.0 * sum(1 for r in res_b if not r["digit_ok"]) / n,
        100.0 * sum(1 for r in res_b if not r["col_ok"]) / n,
        100.0 * sum(1 for r in res_b if r["all_ok"]) / n,
    ]
    vc = [
        100.0 * sum(1 for r in res_c if not r["geom_ok"]) / n,
        100.0 * sum(1 for r in res_c if not r["digit_ok"]) / n,
        100.0 * sum(1 for r in res_c if not r["col_ok"]) / n,
        100.0 * sum(1 for r in res_c if r["all_ok"]) / n,
    ]
    x = np.arange(len(cats))
    bw = 0.36
    b1 = ax.bar(x - bw * 0.5, vb, bw, color="#7f7f7f", label="PlanA3b (old)")
    b2 = ax.bar(x + bw * 0.5, vc, bw, color="#2ca02c", label="PlanA3c (new)")
    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() * 0.5, hv + 1.2, f"{hv:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 108)
    ax.set_title(f"v2 Gate Retention (n={n} paired)", fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("PlanA3b (double-ISP full-dr) vs PlanA3c (Hydra 3-layer single-pass ISP, 4/6 split) on Identical 3D Renders",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path)
    plt.close(fig)


@hydra.main(version_base=None, config_path="../configs", config_name="synth/plan_a3c")
def main(cfg: DictConfig) -> None:
    out_dir = Path(cfg.priors.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "effective_config.yaml").write_text(OmegaConf.to_yaml(cfg))

    src_root = Path(cfg.priors.src_exp_root)
    img_dir = src_root / cfg.priors.src_ds_name / "images/train"
    lbl_dir = src_root / cfg.priors.src_ds_name / "labels/train"
    meta_items = json.loads((src_root / "bf3d_work/render_meta.json").read_text())["items"]

    rng = np.random.default_rng(int(cfg.priors.seed))
    probe_set = set(str(x) for x in cfg.priors.probe_ids)
    avail = [it for it in meta_items if (img_dir / f"{cfg.priors.src_img_prefix}{it['id']}.jpg").exists()]
    probes_items = [it for it in avail if it["id"] in probe_set]
    other_items = [it for it in avail if it["id"] not in probe_set]
    rng.shuffle(other_items)
    n_other = max(0, int(cfg.priors.max_samples) - len(probes_items))
    selected = probes_items + other_items[:n_other]

    print(f"[plan_a3c] Running 3-layer prototype on {len(selected)} paired renders ({len(probes_items)} probes + {len(selected)-len(probes_items)} random)...")
    records_b: list[dict] = []
    records_c: list[dict] = []
    probe_rows: list[dict] = []
    kept_samples: list[dict] = []
    dropped_samples: list[dict] = []

    for idx, it in enumerate(selected):
        sid = str(it["id"])
        ip_b = img_dir / f"{cfg.priors.src_img_prefix}{sid}.jpg"
        lp_b = lbl_dir / f"{cfg.priors.src_img_prefix}{sid}.txt"
        parsed = parse_first_label_line(lp_b)
        if parsed is None:
            continue
        col, veh, kp_b = parsed
        im_b = cv2.imread(str(ip_b))
        bg = cv2.imread(it["erased_bg"])
        if im_b is None or bg is None:
            continue
        a = it["armors"][0]
        clean_rg = cv2.imread(a["render_rgba"], cv2.IMREAD_UNCHANGED)
        if clean_rg is None:
            continue
        clean_kp = np.asarray(a["gt_kpts_norm"], dtype=np.float32)

        # ---- Old PlanA3b evaluation ----
        res_b = evaluate_armor_visibility(
            img_bgr=im_b,
            final_kp_norm=kp_b,
            clean_rgba=clean_rg,
            clean_crop=a.get("crop"),
            clean_kp_norm=clean_kp,
            target_color=col,
            pnp=a.get("pnp"),
            cfg_vis=cfg.visibility,
        )
        if res_b is None:
            continue

        # ---- New PlanA3c synthesis (Layer 2 + Layer 3) ----
        comp_l2 = layer2_fuse_armor(
            bg_bgr=bg.copy(),
            fg_rgba=clean_rg,
            optical=a.get("optical", {}),
            target_color=col,
            clean_kp_norm=clean_kp,
            rng=rng,
            cfg_f=cfg.fusion,
            crop=a.get("crop"),
        )
        im_c, kp_c, _jq, isp_meta = layer3_camera_isp(comp_l2, clean_kp, rng, cfg.camera_isp)
        res_c = evaluate_armor_visibility(
            img_bgr=im_c,
            final_kp_norm=kp_c,
            clean_rgba=clean_rg,
            clean_crop=a.get("crop"),
            clean_kp_norm=clean_kp,
            target_color=col,
            pnp=a.get("pnp"),
            cfg_vis=cfg.visibility,
        )
        if res_c is None:
            continue

        res_b.update({"id": sid, "color": col, "veh": veh})
        res_c.update({"id": sid, "color": col, "veh": veh})
        records_b.append(res_b)
        records_c.append(res_c)

        entry = {"id": sid, "color": col, "veh": veh, "img_b": im_b, "kp_b": kp_b, "res_b": res_b, "img_c": im_c, "kp_c": kp_c, "res_c": res_c, "isp": isp_meta}
        if sid in probe_set:
            probe_rows.append(entry)
        if res_c["all_ok"] and len(kept_samples) < 40:
            kept_samples.append(entry)
        elif (not res_c["all_ok"]) and len(dropped_samples) < 40:
            dropped_samples.append(entry)

    n = len(records_b)
    def summarize(recs: list[dict]) -> dict:
        return {
            "n": len(recs),
            "kept": sum(1 for r in recs if r["all_ok"]),
            "kept_pct": round(100.0 * sum(1 for r in recs if r["all_ok"]) / max(1, len(recs)), 2),
            "geom_fail": sum(1 for r in recs if not r["geom_ok"]),
            "digit_fail": sum(1 for r in recs if not r["digit_ok"]),
            "color_fail": sum(1 for r in recs if not r["col_ok"]),
            "median_ncc_inlier": round(float(np.median([r["ncc_inlier"] for r in recs])), 3),
            "median_snr_inlier": round(float(np.median([r["snr_inlier"] for r in recs])), 3),
            "median_z_col_rel_lit": round(float(np.median([r["z_col_rel"] for r in recs if r["color"] in (0, 1)])), 2),
        }

    # Order probes stably
    probe_order = {str(x): i for i, x in enumerate(cfg.priors.probe_ids)}
    probe_rows.sort(key=lambda d: probe_order.get(d["id"], 999))

    summary = {
        "n_paired": n,
        "plan_a3b_old": summarize(records_b),
        "plan_a3c_new": summarize(records_c),
        "probes": [
            {
                "id": d["id"],
                "c": d["color"],
                "v": d["veh"],
                "a3b": f"{d['res_b']['fail_reason']} (ncc={d['res_b']['ncc_inlier']:.2f}, snr={d['res_b']['snr_inlier']:.2f}, zr={d['res_b']['z_col_rel']:.1f})",
                "a3c": f"{d['res_c']['fail_reason']} (ncc={d['res_c']['ncc_inlier']:.2f}, snr={d['res_c']['snr_inlier']:.2f}, zr={d['res_c']['z_col_rel']:.1f}, exp={d['isp']['exp_scale']:.2f})",
            }
            for d in probe_rows
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("[plan_a3c] Comparison:", json.dumps({k: summary[k] for k in ("n_paired", "plan_a3b_old", "plan_a3c_new")}, indent=2))
    for pr in summary["probes"]:
        print(f"  {pr['id']:13s} c{pr['c']}v{pr['v']} | A3b: {pr['a3b']:48s} | A3c: {pr['a3c']}")

    save_dist_comparison(records_b, records_c, cfg.visibility, out_dir / "a3b_vs_a3c_distributions.png")
    save_showcase(probe_rows, out_dir / "a3b_vs_a3c_showcase.jpg")
    n_kept_tot = sum(1 for r in records_c if r["all_ok"])
    n_drop_tot = len(records_c) - n_kept_tot
    save_kept_vs_dropped(kept_samples, dropped_samples, n_kept_tot, n_drop_tot, out_dir / "a3c_kept_vs_dropped.jpg")
    print(f"[plan_a3c] Saved outputs -> {out_dir}")


if __name__ == "__main__":
    main()
