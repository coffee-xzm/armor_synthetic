#!/usr/bin/env python3
"""First-principles post-pipeline armor visibility & identifiability gate (v2).

Evaluates three physically/statistically grounded criteria on the FINAL
decoded image (post distortion, ISP, noise, BayerRG8, JPEG) at YOLO input
resolution (imgsz=640):

  1. Geometry (true front-facing LOS + ray separation + Rayleigh sampling floor):
       cos_los = n_cam . (-t_cam / ||t_cam||) > 0   (no hard yaw/cos cap!)
       signed_area < 0                              (CCW front-face winding in y-down image)
       theta_LR = arccos(r_L . r_R)
       d_perp_640 = area_640 / bar_len_640 >= min_ray_sep_px
       eh_640 >= min_bar_len_px
  2. Digit signal preservation (own clean render_rgba vs final image):
       Aligns the armor's OWN clean render_rgba to the FINAL distorted corners
       via homography H_clean2final, fits affine intensity y ~= a*x + b robustly
       (2-step MAD-clipped IRLS to reject localized occlusion such as pellets),
       and measures on the unoccluded inlier pixels:
         - inlier_frac  (fraction of sticker not destroyed/occluded)
         - ncc_inlier   (structural correlation surviving dark/blur/clip)
         - fisher_z     (parameter-free test of H0: rho = 0)
         - snr_inlier   (a * std(x_in) / sigma_in)
  3. Color identifiability (background-relative chroma SNR):
       delta_rb = (R - B)_bar - median((R - B)_ref)
       z_col_rel = mean(top_q(signed_delta_rb)) / sigma_rb
       Eliminates false drops on red plates inside strong blue arena lighting
       while still catching clipped/washed-out or opposite-cast lightbars.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def _robust_affine_fit(
    x: np.ndarray,
    y: np.ndarray,
    mad_k: float,
    occ_floor: float,
    quant_floor: float,
) -> tuple[float, float, float, np.ndarray]:
    """Fit y ~= a*x + b (a >= 0) with 2-step MAD outlier rejection."""
    n = x.size
    if n < 6:
        return 0.0, float(np.median(y)) if n else 0.0, max(quant_floor, 1.0), np.zeros(n, dtype=bool)

    mask = np.ones(n, dtype=bool)
    a = 0.0
    b = float(np.median(y))
    sigma = max(quant_floor, float(np.std(y)) if n else quant_floor)

    for step in range(3):
        xm = x[mask]
        ym = y[mask]
        if xm.size < 6:
            break
        xm_mean = float(xm.mean())
        ym_mean = float(ym.mean())
        xc = xm - xm_mean
        denom = float(np.dot(xc, xc))
        if denom > 1e-6:
            a = max(0.0, float(np.dot(xc, ym - ym_mean) / denom))
        else:
            a = 0.0
        b = ym_mean - a * xm_mean

        resid = y - (a * x + b)
        r_med = float(np.median(resid[mask]))
        mad = 1.4826 * float(np.median(np.abs(resid[mask] - r_med)))
        sigma = max(quant_floor, mad)
        if step < 2:
            thr = max(occ_floor, mad_k * sigma)
            new_mask = np.abs(resid - r_med) <= thr
            if int(new_mask.sum()) >= max(6, int(0.25 * n)):
                mask = new_mask
            else:
                break

    return a, b, sigma, mask


def _pearson_ncc(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 4:
        return 0.0
    xc = x - float(x.mean())
    yc = y - float(y.mean())
    nx = float(np.linalg.norm(xc))
    ny = float(np.linalg.norm(yc))
    if nx < 1e-6 or ny < 1e-6:
        return 0.0
    return float(np.clip(np.dot(xc, yc) / (nx * ny), -1.0, 1.0))


def evaluate_armor_visibility(
    img_bgr: np.ndarray,
    final_kp_norm: np.ndarray,
    clean_rgba: np.ndarray | None,
    clean_crop: dict | None,
    clean_kp_norm: np.ndarray | None,
    target_color: int,
    pnp: dict | None,
    cfg_vis: Any,
) -> dict | None:
    """Evaluate geometry, digit signal preservation, and relative color SNR at imgsz=640."""
    h, w = img_bgr.shape[:2]
    imgsz = int(cfg_vis.camera.imgsz)
    scale_640 = float(imgsz) / float(max(h, w))
    w640 = max(16, int(round(w * scale_640)))
    h640 = max(16, int(round(h * scale_640)))

    kp_final_n = np.asarray(final_kp_norm, dtype=np.float32).reshape(4, 2)
    kp_orig = kp_final_n * np.array([w, h], dtype=np.float32)
    kp_640 = kp_orig * np.array([w640 / float(w), h640 / float(h)], dtype=np.float32)

    # ---- 1. Geometry: true front-facing LOS + ray separation + Rayleigh pixel floor at 640 ----
    cos_los = 1.0
    has_los = False
    if pnp is not None:
        fx = float(pnp.get("fx", max(w, h) * 0.85))
        fy = float(pnp.get("fy", fx))
        cx = float(pnp.get("cx", w * 0.5))
        cy = float(pnp.get("cy", h * 0.5))
        R_pnp = np.asarray(pnp.get("R", np.eye(3)), dtype=np.float64)
        n_vec = -R_pnp[:, 2]
        n_norm = float(np.linalg.norm(n_vec))
        n_unit = n_vec / max(n_norm, 1e-9)
        yaw_abs = abs(math.degrees(math.atan2(n_unit[0], max(1e-6, -n_unit[2]))))
        if "t" in pnp and pnp["t"] is not None:
            t_vec = np.asarray(pnp["t"], dtype=np.float64).reshape(3)
            t_norm = float(np.linalg.norm(t_vec))
            if t_norm > 1e-6 and n_norm > 1e-6:
                to_cam = -t_vec / t_norm
                cos_los = float(np.dot(n_unit, to_cam))
                has_los = True
    else:
        fx = fy = float(max(w, h) * 0.85)
        cx, cy = w * 0.5, h * 0.5
        yaw_abs = 0.0
    incidence_deg = math.degrees(math.acos(float(np.clip(cos_los, -1.0, 1.0))))

    p_l_px = 0.5 * (kp_orig[0] + kp_orig[1])
    p_r_px = 0.5 * (kp_orig[2] + kp_orig[3])
    v_l = np.array([(p_l_px[0] - cx) / fx, (p_l_px[1] - cy) / fy, 1.0], dtype=np.float64)
    v_r = np.array([(p_r_px[0] - cx) / fx, (p_r_px[1] - cy) / fy, 1.0], dtype=np.float64)
    v_l /= max(np.linalg.norm(v_l), 1e-9)
    v_r /= max(np.linalg.norm(v_r), 1e-9)
    theta_lr_deg = math.degrees(math.acos(float(np.clip(np.dot(v_l, v_r), -1.0, 1.0))))

    eh_640 = 0.5 * (float(np.linalg.norm(kp_640[1] - kp_640[0])) + float(np.linalg.norm(kp_640[2] - kp_640[3])))
    ew_640 = 0.5 * (float(np.linalg.norm(kp_640[3] - kp_640[0])) + float(np.linalg.norm(kp_640[2] - kp_640[1])))
    # In OpenCV y-down image coords, front-facing CCW [lt, lb, rb, rt] has signed_area < 0
    xs_q, ys_q = kp_640[:, 0], kp_640[:, 1]
    signed_area = 0.5 * float(np.dot(xs_q, np.roll(ys_q, -1)) - np.dot(ys_q, np.roll(xs_q, -1)))
    area_640 = abs(signed_area)
    d_perp_640 = area_640 / max(eh_640, 1e-3)
    front_facing = (signed_area < -1e-3) and ((not has_los) or (cos_los > 0.0))
    geom_ok = (
        front_facing
        and d_perp_640 >= float(cfg_vis.geometry.min_ray_sep_px)
        and eh_640 >= float(cfg_vis.geometry.min_bar_len_px)
    )

    # Canonical sticker coordinate frame covering full sticker above/below lightbars
    cw_t = int(cfg_vis.digit.canonical_w)
    ch_t = int(cfg_vis.digit.canonical_h)
    y_lo = float(cfg_vis.digit.sticker_y_lo)
    y_hi = float(cfg_vis.digit.sticker_y_hi)

    def rel_y(v: float) -> float:
        return (v - y_lo) / (y_hi - y_lo) * (ch_t - 1)

    can_quad = np.array(
        [
            [0.0, rel_y(0.0)],
            [0.0, rel_y(1.0)],
            [cw_t - 1.0, rel_y(1.0)],
            [cw_t - 1.0, rel_y(0.0)],
        ],
        dtype=np.float32,
    )
    if area_640 < 1.0:
        return {
            "yaw_abs": yaw_abs,
            "cos_los": cos_los,
            "incidence_deg": incidence_deg,
            "front_facing": front_facing,
            "theta_lr_deg": theta_lr_deg,
            "d_perp_640": d_perp_640,
            "eh_640": eh_640,
            "ew_640": ew_640,
            "n_pix": 0,
            "inlier_frac": 0.0,
            "ncc_raw": 0.0,
            "ncc_inlier": 0.0,
            "fisher_z": 0.0,
            "snr_inlier": 0.0,
            "a_gain": 0.0,
            "sigma_in": 0.0,
            "sat_frac": 0.0,
            "zero_frac": 0.0,
            "z_col_rel": 0.0,
            "z_col_abs": 0.0,
            "z_col_eff": 0.0,
            "rb_ref": 0.0,
            "sigma_rb": 0.0,
            "geom_ok": False,
            "digit_ok": False,
            "col_ok": int(target_color) == 2,
            "all_ok": False,
            "fail_reason": "geom",
        }

    # Project canonical sticker corners into 640 coordinates to build tight ROI
    H_c2img = cv2.getPerspectiveTransform(can_quad, kp_640)
    can_corners = np.array([[[0, 0], [0, ch_t - 1], [cw_t - 1, ch_t - 1], [cw_t - 1, 0]]], dtype=np.float32)
    roi_pts = cv2.perspectiveTransform(can_corners, H_c2img)[0]
    pad_roi = max(5, int(round(d_perp_640 * 0.25)))
    rx0 = max(0, int(math.floor(min(roi_pts[:, 0].min(), kp_640[:, 0].min()))) - pad_roi)
    ry0 = max(0, int(math.floor(min(roi_pts[:, 1].min(), kp_640[:, 1].min()))) - pad_roi)
    rx1 = min(w640, int(math.ceil(max(roi_pts[:, 0].max(), kp_640[:, 0].max()))) + pad_roi)
    ry1 = min(h640, int(math.ceil(max(roi_pts[:, 1].max(), kp_640[:, 1].max()))) + pad_roi)
    rw = rx1 - rx0
    rh = ry1 - ry0
    if rw < 4 or rh < 4:
        return None

    # Warp ONLY the relevant patch from the final image to exact 640 resolution
    sx_inv = float(w) / float(w640)
    sy_inv = float(h) / float(h640)
    ox0 = max(0, int(math.floor(rx0 * sx_inv)) - 2)
    oy0 = max(0, int(math.floor(ry0 * sy_inv)) - 2)
    ox1 = min(w, int(math.ceil(rx1 * sx_inv)) + 2)
    oy1 = min(h, int(math.ceil(ry1 * sy_inv)) + 2)
    src_patch = img_bgr[oy0:oy1, ox0:ox1]
    if src_patch.size == 0:
        return None
    rsx = float(w640) / float(w)
    rsy = float(h640) / float(h)
    M_s2r = np.array([[rsx, 0.0, ox0 * rsx - rx0], [0.0, rsy, oy0 * rsy - ry0]], dtype=np.float32)
    roi_bgr = cv2.warpAffine(
        src_patch,
        M_s2r,
        (rw, rh),
        flags=cv2.INTER_AREA if rsx < 1.0 else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    kp_roi = kp_640 - np.array([rx0, ry0], dtype=np.float32)
    H_c2r = cv2.getPerspectiveTransform(can_quad, kp_roi)
    sticker_mask_c = np.zeros((ch_t, cw_t), dtype=np.float32)
    sx0 = int(round(float(cfg_vis.digit.sticker_x_lo) * cw_t))
    sx1 = int(round(float(cfg_vis.digit.sticker_x_hi) * cw_t))
    sy0 = max(1, int(round(float(cfg_vis.digit.sticker_pad_y) * ch_t)))
    sy1 = min(ch_t - 1, ch_t - sy0)
    sticker_mask_c[sy0:sy1, sx0:sx1] = 1.0
    m_warped = cv2.warpPerspective(sticker_mask_c, H_c2r, (rw, rh), flags=cv2.INTER_LINEAR)
    mask_bool = m_warped > 0.5
    n_pix = int(mask_bool.sum())

    # ---- 2. Digit Signal Preservation: own clean render_rgba -> FINAL distorted ROI ----
    inlier_frac = 0.0
    ncc_raw = 0.0
    ncc_inlier = 0.0
    fisher_z = 0.0
    snr_inlier = 0.0
    a_gain = 0.0
    sigma_in = float(cfg_vis.digit.sigma_quant_floor)
    sat_frac = 0.0
    zero_frac = 0.0

    if n_pix >= 6 and clean_rgba is not None and clean_rgba.ndim == 3 and clean_rgba.shape[2] >= 4:
        c_bgr = clean_rgba[:, :, :3].astype(np.float32)
        c_al = clean_rgba[:, :, 3:4].astype(np.float32) / 255.0
        c_gray = cv2.cvtColor(np.clip(c_bgr * c_al, 0.0, 255.0).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Align clean render corners directly onto FINAL distorted ROI corners!
        if clean_kp_norm is not None:
            kp_cl_full = np.asarray(clean_kp_norm, dtype=np.float32).reshape(4, 2) * np.array([w, h], dtype=np.float32)
        else:
            kp_cl_full = kp_orig
        if clean_crop is not None:
            kp_cl = kp_cl_full - np.array([float(clean_crop["x"]), float(clean_crop["y"])], dtype=np.float32)
        else:
            kp_cl = kp_cl_full
        H_cl2r = cv2.getPerspectiveTransform(kp_cl, kp_roi)
        ref_gray_roi = cv2.warpPerspective(c_gray, H_cl2r, (rw, rh), flags=cv2.INTER_AREA if rsx < 1.0 else cv2.INTER_LINEAR)
        ref_alpha_roi = cv2.warpPerspective(c_al[:, :, 0], H_cl2r, (rw, rh), flags=cv2.INTER_LINEAR)

        # Keep pixels inside the canonical sticker AND belonging to the armor plate alpha
        eff_mask = mask_bool & (ref_alpha_roi > 0.5)
        if int(eff_mask.sum()) >= 6:
            x_vec = ref_gray_roi[eff_mask]
            y_vec = roi_gray[eff_mask]
            sat_frac = float((y_vec >= 250.0).mean())
            zero_frac = float((y_vec <= 2.0).mean())
            ncc_raw = _pearson_ncc(x_vec, y_vec)

            a_gain, _b, sigma_in, in_mask = _robust_affine_fit(
                x_vec,
                y_vec,
                mad_k=float(cfg_vis.digit.inlier_mad_k),
                occ_floor=float(cfg_vis.digit.inlier_occ_floor),
                quant_floor=float(cfg_vis.digit.sigma_quant_floor),
            )
            n_in = int(in_mask.sum())
            inlier_frac = float(n_in) / float(max(1, x_vec.size))
            if n_in >= 6:
                x_in = x_vec[in_mask]
                y_in = y_vec[in_mask]
                ncc_inlier = _pearson_ncc(x_in, y_in)
                r_clip = float(np.clip(ncc_inlier, -0.9999, 0.9999))
                fisher_z = math.atanh(max(0.0, r_clip)) * math.sqrt(max(1.0, float(n_in - 3)))
                sig_std = a_gain * float(np.std(x_in))
                snr_inlier = sig_std / max(sigma_in, 1e-6)

    digit_ok = (
        n_pix >= 6
        and inlier_frac >= float(cfg_vis.digit.min_inlier_frac)
        and ncc_inlier >= float(cfg_vis.digit.min_ncc_inlier)
        and fisher_z >= float(cfg_vis.digit.min_fisher_z)
        and snr_inlier >= float(cfg_vis.digit.min_snr_inlier)
    )

    # ---- 3. Color Identifiability: background-relative Δ(R−B) lightbar chroma SNR ----
    bar_mask = np.zeros((rh, rw), dtype=np.uint8)
    bw_px = max(2, int(round(d_perp_640 * float(cfg_vis.color.bar_band_ratio))))
    p0 = tuple(np.round(kp_roi[0]).astype(int))
    p1 = tuple(np.round(kp_roi[1]).astype(int))
    p2 = tuple(np.round(kp_roi[2]).astype(int))
    p3 = tuple(np.round(kp_roi[3]).astype(int))
    cv2.line(bar_mask, p0, p1, 1, bw_px)
    cv2.line(bar_mask, p3, p2, 1, bw_px)
    bar_bool = bar_mask > 0

    rb_map = roi_bgr[:, :, 2].astype(np.float32) - roi_bgr[:, :, 0].astype(np.float32)
    lum_map = np.max(roi_bgr, axis=2)

    # Reference local color cast: sample the OUTER unsaturated non-bar ring (avoids own-bar bloom flooding the sticker!)
    # Expand outer border slightly outside the sticker box to capture true ambient/arena light cast
    outer_ref = (~bar_bool) & (~mask_bool) & (lum_map < 235.0)
    if int(outer_ref.sum()) >= 8:
        ref_bool = outer_ref
    else:
        inner_ref = mask_bool & (~bar_bool) & (lum_map < 235.0)
        ref_bool = inner_ref if int(inner_ref.sum()) >= 8 else (~bar_bool)

    if int(ref_bool.sum()) >= 4:
        rb_ref_vals = rb_map[ref_bool]
        rb_ref = float(np.median(rb_ref_vals))
        mad_rb = 1.4826 * float(np.median(np.abs(rb_ref_vals - rb_ref)))
    else:
        rb_ref = 0.0
        mad_rb = 0.0
    sigma_rb = max(float(cfg_vis.color.sigma_chroma_floor), mad_rb)

    bar_rb = rb_map[bar_bool]
    if bar_rb.size >= 3:
        q = float(cfg_vis.color.top_quantile) * 100.0
        delta_bar = bar_rb - rb_ref
        if int(target_color) == 0:  # red: want positive R - B
            s_rel = delta_bar
            s_abs = bar_rb
            z_col_rel = float(np.mean(s_rel[s_rel >= np.percentile(s_rel, q)])) / sigma_rb
            z_col_abs = float(np.mean(s_abs[s_abs >= np.percentile(s_abs, q)])) / sigma_rb
        elif int(target_color) == 1:  # blue: want positive B - R
            s_rel = -delta_bar
            s_abs = -bar_rb
            z_col_rel = float(np.mean(s_rel[s_rel >= np.percentile(s_rel, q)])) / sigma_rb
            z_col_abs = float(np.mean(s_abs[s_abs >= np.percentile(s_abs, q)])) / sigma_rb
        else:  # gray/off: measure leakage magnitude
            z_col_rel = float(np.percentile(np.abs(delta_bar), 90)) / sigma_rb
            z_col_abs = float(np.percentile(np.abs(bar_rb), 90)) / sigma_rb
    else:
        z_col_rel = 0.0
        z_col_abs = 0.0

    # Effective chroma SNR passes if EITHER absolute bar tint OR ambient-relative contrast is clearly significant.
    # Handles both neutral/bloom-heavy plates (strong z_col_abs) AND red-in-blue-arena plates (strong z_col_rel).
    z_col_eff = z_col_rel if int(target_color) == 2 else max(z_col_abs, z_col_rel)
    if int(target_color) == 2:
        max_z_gray = float(cfg_vis.color.get("max_z_col_gray_rel", 0.0))
        col_ok = True if max_z_gray <= 0.0 else (z_col_rel <= max_z_gray)
    else:
        col_ok = z_col_eff >= float(cfg_vis.color.min_z_col_rel)
    all_ok = geom_ok and digit_ok and col_ok
    if all_ok:
        fail_reason = "ok"
    elif not geom_ok:
        fail_reason = "geom"
    elif not digit_ok:
        fail_reason = "digit"
    else:
        fail_reason = "color"

    return {
        "yaw_abs": yaw_abs,
        "cos_los": cos_los,
        "incidence_deg": incidence_deg,
        "front_facing": front_facing,
        "theta_lr_deg": theta_lr_deg,
        "d_perp_640": d_perp_640,
        "eh_640": eh_640,
        "ew_640": ew_640,
        "n_pix": n_pix,
        "inlier_frac": inlier_frac,
        "ncc_raw": ncc_raw,
        "ncc_inlier": ncc_inlier,
        "fisher_z": fisher_z,
        "snr_inlier": snr_inlier,
        "a_gain": a_gain,
        "sigma_in": sigma_in,
        "sat_frac": sat_frac,
        "zero_frac": zero_frac,
        "z_col_rel": z_col_rel,
        "z_col_abs": z_col_abs,
        "z_col_eff": z_col_eff,
        "rb_ref": rb_ref,
        "sigma_rb": sigma_rb,
        "geom_ok": geom_ok,
        "digit_ok": digit_ok,
        "col_ok": col_ok,
        "all_ok": all_ok,
        "fail_reason": fail_reason,
    }
