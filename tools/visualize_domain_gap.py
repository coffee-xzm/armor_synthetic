#!/usr/bin/env python3
"""Spatial Feature & Physical Parameter Visualization for Sim-vs-Real Domain Gap.

Uses DINOv3 dense patch tokens + perspective-rectified armor crops to pinpoint
EXACTLY WHERE (LED bars / sticker / black plate / surrounding background) and
WHY (exposure, LED saturation/bloom, sharpness/FFT, noise floor) Sim differs from Real.

Outputs under <sim-dir>/gap_viz/:
  1. dinov3_spatial_gap.png    : Per-patch DINOv3 distance heatmap, domain-probe heatmap, and joint PCA
  2. optical_params_compare.png: Rectified horizontal RGB cross-section, radial FFT spectrum, region stats

Usage:
  source ~/.zshrc
  python3 tools/visualize_domain_gap.py --sim-dir tmp/sim_batch_3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import recognize_all as ra  # noqa: E402
import measure_domain_gap as mdg  # noqa: E402


# Canonical rectified canvas (384x384 -> 24x24 DINOv3 patches at patch_size=16)
CANVAS = 384
# Canonical 4 LED endpoints (lt, lb, rb, rt) placed inside the 384x384 canvas
# Standard small armor aspect: width=135mm, lightbar_h=55mm -> ratio ~ 2.45
CANON_KPT = np.array([
    [96.0,  152.0],  # lt
    [96.0,  232.0],  # lb
    [288.0, 232.0],  # rb
    [288.0, 152.0],  # rt
], dtype=np.float32)


def rectify_armor(img_bgr: np.ndarray, kpts_4x2: np.ndarray) -> np.ndarray:
    src = np.asarray(kpts_4x2, dtype=np.float32).reshape(4, 2)
    M = cv2.getPerspectiveTransform(src, CANON_KPT)
    return cv2.warpPerspective(img_bgr, M, (CANVAS, CANVAS), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def build_region_masks(grid_h: int, grid_w: int) -> dict[str, np.ndarray]:
    """Canonical region masks on the DINOv3 patch grid (24x24 for 384x384 canvas)."""
    yy, xx = np.mgrid[0:grid_h, 0:grid_w]
    # Convert patch centers to canvas pixel coords
    px = (xx + 0.5) * (CANVAS / grid_w)
    py = (yy + 0.5) * (CANVAS / grid_h)

    led_l = (np.abs(px - 96) <= 22) & (py >= 136) & (py <= 248)
    led_r = (np.abs(px - 288) <= 22) & (py >= 136) & (py <= 248)
    leds = led_l | led_r
    sticker = (px > 122) & (px < 262) & (py >= 112) & (py <= 272) & (~leds)
    plate = (px >= 76) & (px <= 308) & (py >= 92) & (py <= 292) & (~leds) & (~sticker)
    bg = ~(leds | sticker | plate)
    return {"LED Bars": leds, "Sticker": sticker, "Armor Plate": plate, "Background": bg}


@torch.no_grad()
def extract_patch_tokens(
    images_bgr: list[np.ndarray],
    processor,
    model,
    device: str,
    batch_size: int = 8,
) -> np.ndarray:
    """Return dense patch tokens of shape (N, H_p, W_p, D)."""
    patch_size = int(getattr(model.config, "patch_size", 16))
    n_reg = int(getattr(model.config, "num_register_tokens", 0))
    grid = CANVAS // patch_size
    all_patches = []
    for i in range(0, len(images_bgr), batch_size):
        pils = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in images_bgr[i : i + batch_size]]
        inputs = processor(
            images=pils,
            size={"height": CANVAS, "width": CANVAS},
            do_center_crop=False,
            return_tensors="pt",
        ).to(device)
        out = model(**inputs)
        # Skip [CLS] and register tokens
        tokens = out.last_hidden_state[:, 1 + n_reg :, :]  # (B, grid*grid, D)
        tokens = tokens.reshape(-1, grid, grid, tokens.shape[-1]).float().cpu().numpy()
        all_patches.append(tokens)
    return np.concatenate(all_patches, axis=0)


def compute_radial_fft(gray_imgs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Mean log radial power spectrum across grayscale images."""
    h, w = gray_imgs[0].shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).astype(int)
    max_r = min(cy, cx)
    win = np.outer(np.hanning(h), np.hanning(w))

    spectra = []
    for g in gray_imgs:
        f = np.fft.fftshift(np.fft.fft2(g.astype(np.float64) * win))
        p = np.log1p(np.abs(f) ** 2)
        tbin = np.bincount(rr.ravel(), p.ravel())
        nr = np.bincount(rr.ravel())
        rad = tbin[:max_r] / np.maximum(nr[:max_r], 1)
        spectra.append(rad)
    freqs = np.arange(max_r) / float(max_r)
    return freqs, np.mean(spectra, axis=0)


def overlay_heatmap(img_bgr: np.ndarray, hmap: np.ndarray, vmin: float, vmax: float, alpha: float = 0.55) -> np.ndarray:
    norm = np.clip((hmap - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    up = cv2.resize(norm.astype(np.float32), (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
    up = np.clip(up, 0.0, 1.0)
    colored = cv2.applyColorMap((up * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(img_bgr, 1.0 - alpha, colored, alpha, 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sim-dir", type=str, default="tmp/sim_batch_3")
    p.add_argument("--model", type=str, default="facebook/dinov3-vits16-pretrain-lvd1689m")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sim_dir = Path(args.sim_dir).resolve()
    out_dir = sim_dir / "gap_viz"
    out_dir.mkdir(parents=True, exist_ok=True)

    v8_spec = [m for m in ra.MODELS if m.key == "nn-v8n-armor"][0]
    det = ra.Runner(v8_spec, conf=0.25)

    # 1. Load & rectify Sim images (split red / blue)
    meta = json.loads((sim_dir / "meta.json").read_text())
    sim_red, sim_blue = [], []
    for s in meta["samples"]:
        im = cv2.imread(str(sim_dir / s["file"]))
        dets, _ = det.infer(im)
        if not dets:
            continue
        top = max(dets, key=lambda d: d["score"])
        rect = rectify_armor(im, top["keypoints"])
        if s["color"] == "red":
            sim_red.append((s["file"], rect))
        else:
            sim_blue.append((s["file"], rect))

    # 2. Load & rectify Real images (Red-2 from 6 videos, Blue-3 from 装甲板.mp4)
    vid_dir = ROOT / "thirdparty/26_NNDeployment_Lib_and_Detection_Models/测试视频"
    real_red, real_blue = [], []
    for name, im in mdg.sample_real_frames(vid_dir, per_video=4):
        dets, _ = det.infer(im)
        if dets:
            top = max(dets, key=lambda d: d["score"])
            if top["color_name"] == "red":
                real_red.append((name, rectify_armor(im, top["keypoints"])))

    cap = cv2.VideoCapture(str(vid_dir / "装甲板.mp4"))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for fi in np.linspace(10, max(11, total - 10), 24, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, frame = cap.read()
        if ok:
            dets, _ = det.infer(frame)
            for d in dets:
                if d["class_name"] == "infantry3" and d["color_name"] == "blue":
                    real_blue.append((f"armor_{fi}", rectify_armor(frame, d["box"] if False else d["keypoints"])))
    cap.release()

    print(f"Rectified counts: SimRed={len(sim_red)}, SimBlue={len(sim_blue)}, RealRed={len(real_red)}, RealBlue3={len(real_blue)}")

    # 3. Extract DINOv3 dense patch tokens (24x24x384)
    print(f"Loading {args.model} on {device}...")
    proc = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()

    p_sim_r = extract_patch_tokens([x[1] for x in sim_red], proc, model, device)
    p_sim_b = extract_patch_tokens([x[1] for x in sim_blue], proc, model, device)
    p_real_r = extract_patch_tokens([x[1] for x in real_red], proc, model, device)
    p_real_b = extract_patch_tokens([x[1] for x in real_blue], proc, model, device)

    G = p_sim_b.shape[1]
    masks = build_region_masks(G, G)

    # 4. Compute per-patch cosine distance (Sim -> Real) & Linear Domain Probe on Blue-3 (exact same color & class!)
    def analyze_pair(p_sim: np.ndarray, p_real: np.ndarray, label: str):
        # L2 normalize patch vectors
        sn = p_sim / (np.linalg.norm(p_sim, axis=-1, keepdims=True) + 1e-8)
        rn = p_real / (np.linalg.norm(p_real, axis=-1, keepdims=True) + 1e-8)

        # (A) Spatially aligned cosine distance at each (h, w): 1 - max_{r in Real} cos(sim[n,h,w], real[r,h,w])
        # Shape: (N_sim, N_real, G, G) -> take max over N_real
        cos_aligned = np.einsum("nhwd,mhwd->nmhw", sn, rn)
        dist_map_sim = 1.0 - cos_aligned.max(axis=1)  # (N_sim, G, G)
        # Control: Real leave-one-out spatially aligned distance
        cos_rr = np.einsum("nhwd,mhwd->nmhw", rn, rn)
        for i in range(len(rn)):
            cos_rr[i, i] = -1.0
        dist_map_real = 1.0 - cos_rr.max(axis=1)

        # (B) Patch-level Linear Domain Probe (pooled across all spatial locations)
        X_s = p_sim.reshape(-1, p_sim.shape[-1])
        X_r = p_real.reshape(-1, p_real.shape[-1])
        X = np.vstack([X_s, X_r])
        y = np.array([1] * len(X_s) + [0] * len(X_r))
        scaler = StandardScaler().fit(X)
        clf = LogisticRegression(C=0.05, max_iter=500).fit(scaler.transform(X), y)
        prob_sim = clf.predict_proba(scaler.transform(X_s))[:, 1].reshape(len(p_sim), G, G)
        prob_real = clf.predict_proba(scaler.transform(X_r))[:, 1].reshape(len(p_real), G, G)

        print(f"\n=== REGION-WISE DINOv3 PATCH GAP: {label} ===")
        print(f"{'Region':14s} | {'Sim->Real Dist':>14s} | {'Real->Real Ctrl':>15s} | {'Gap Ratio':>9s} | {'P(Fake|Sim)':>11s} | {'P(Fake|Real)':>12s}")
        print("-" * 92)
        region_stats = {}
        for rname, m in masks.items():
            ds = float(dist_map_sim[:, m].mean())
            dr = float(dist_map_real[:, m].mean())
            ps = float(prob_sim[:, m].mean())
            pr = float(prob_real[:, m].mean())
            region_stats[rname] = (ds, dr, ps, pr)
            print(f"{rname:14s} | {ds:14.3f} | {dr:15.3f} | {ds/max(dr,1e-6):8.2f}x | {ps*100:10.1f}% | {pr*100:11.1f}%")
        return dist_map_sim, dist_map_real, prob_sim, prob_real, region_stats

    d_sim_b, d_real_b, prob_sim_b, prob_real_b, _ = analyze_pair(p_sim_b, p_real_b, "Sim(Blue-3) vs Real(Blue-3) [EXACT MATCH]")
    d_sim_r, d_real_r, prob_sim_r, prob_real_r, _ = analyze_pair(p_sim_r, p_real_r, "Sim(Red-3) vs Real(Red-2)")

    # 5. Joint PCA (top 3 components -> RGB) on Blue-3 Sim+Real patches
    all_b = np.vstack([p_sim_b.reshape(-1, p_sim_b.shape[-1]), p_real_b.reshape(-1, p_real_b.shape[-1])])
    pca = PCA(n_components=3, random_state=42).fit(all_b)
    proj_all = pca.transform(all_b)
    pmin, pmax = np.percentile(proj_all, 2, axis=0), np.percentile(proj_all, 98, axis=0)
    proj_norm = np.clip((proj_all - pmin) / np.maximum(pmax - pmin, 1e-6), 0, 1)
    pca_sim_b = proj_norm[: len(p_sim_b) * G * G].reshape(len(p_sim_b), G, G, 3)
    pca_real_b = proj_norm[len(p_sim_b) * G * G :].reshape(len(p_real_b), G, G, 3)

    # 6. Build Figure 1: DINOv3 Spatial Gap Visualization (Blue-3 exact match: 2 Sim + 2 Real + Mean Gap Maps)
    fig, axes = plt.subplots(4, 4, figsize=(15, 14), dpi=130)
    fig.suptitle("DINOv3 Spatial Domain Gap Diagnosis — Exact Match: Sim(Blue-3) vs Real(Blue-3)", fontsize=14, fontweight="bold")

    col_titles = [
        "Rectified Armor (384x384)",
        "DINOv3 Cosine Dist Map\n(Red = High Feature Gap)",
        "Patch Domain Probe P(Sim)\n(Red = Easily Spotted as Fake)",
        "Joint DINOv3 PCA (RGB)\n(Same Color = Same Feature)",
    ]
    for c, ct in enumerate(col_titles):
        axes[0, c].set_title(ct, fontsize=10, fontweight="bold")

    # Pick 2 representative Sim(Blue-3) (near & mid) and 2 Real(Blue-3)
    rows_spec = [
        ("Sim Blue-3 #1", sim_blue[0][1], d_sim_b[0], prob_sim_b[0], pca_sim_b[0]),
        ("Sim Blue-3 #2", sim_blue[min(3, len(sim_blue)-1)][1], d_sim_b[min(3, len(sim_blue)-1)], prob_sim_b[min(3, len(sim_blue)-1)], pca_sim_b[min(3, len(sim_blue)-1)]),
        ("Real Blue-3 #1", real_blue[0][1], d_real_b[0], prob_real_b[0], pca_real_b[0]),
        ("MEAN Map\n(Top: Sim / Bot: Real)", np.mean([x[1] for x in sim_blue], axis=0).astype(np.uint8), d_sim_b.mean(axis=0), prob_sim_b.mean(axis=0), pca_sim_b.mean(axis=0)),
    ]

    for r_idx, (rlabel, im_bgr, dmap, pmap, pcamap) in enumerate(rows_spec):
        rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        ov_dist = cv2.cvtColor(overlay_heatmap(im_bgr, dmap, vmin=0.05, vmax=0.70, alpha=0.58), cv2.COLOR_BGR2RGB)
        ov_prob = cv2.cvtColor(overlay_heatmap(im_bgr, pmap, vmin=0.0, vmax=1.0, alpha=0.58), cv2.COLOR_BGR2RGB)
        pca_up = cv2.resize(pcamap.astype(np.float32), (CANVAS, CANVAS), interpolation=cv2.INTER_NEAREST)

        axes[r_idx, 0].imshow(rgb)
        axes[r_idx, 0].set_ylabel(rlabel, fontsize=10, fontweight="bold")
        axes[r_idx, 1].imshow(ov_dist)
        axes[r_idx, 2].imshow(ov_prob)
        axes[r_idx, 3].imshow(pca_up)
        for c in range(4):
            axes[r_idx, c].set_xticks([])
            axes[r_idx, c].set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig1_path = out_dir / "dinov3_spatial_gap.png"
    fig.savefig(fig1_path)
    plt.close(fig)

    # 7. Build Figure 2: Physical / Optical Parameter Diagnostics (Blue-3 & Red)
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10), dpi=130)
    fig2.suptitle("Physical & Optical Parameter Comparison (Perspective-Rectified Armors)", fontsize=14, fontweight="bold")

    # (0,0) Horizontal RGB Cross-Section across LEDs + Sticker (y in [172, 212], center band)
    def h_profile(imgs):
        arr = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) for _, im in imgs], axis=0)
        return arr[:, 172:212, :, :].mean(axis=(0, 1))  # (384, 3)

    prof_sb = h_profile(sim_blue)
    prof_rb = h_profile(real_blue)
    xs = np.arange(CANVAS)
    ax = axes2[0, 0]
    for ch, col, name in [(0, "r", "R"), (1, "g", "G"), (2, "b", "B")]:
        ax.plot(xs, prof_sb[:, ch], color=col, linestyle="-", linewidth=2.0, label=f"Sim {name}")
        ax.plot(xs, prof_rb[:, ch], color=col, linestyle="--", linewidth=1.8, alpha=0.85, label=f"Real {name}")
    ax.axvline(96, color="gray", linestyle=":", alpha=0.6)
    ax.axvline(288, color="gray", linestyle=":", alpha=0.6)
    ax.set_title("Horizontal RGB Profile (Blue-3: Left LED -> Sticker -> Right LED)")
    ax.set_xlabel("Rectified X (px)  [LEDs at x=96, 288]")
    ax.set_ylabel("Mean Pixel Value [0-255]")
    ax.set_ylim(-5, 265)
    ax.legend(ncol=3, fontsize=8)
    ax.grid(alpha=0.3)

    # (0,1) Horizontal RGB Profile for Red
    prof_sr = h_profile(sim_red)
    prof_rr = h_profile(real_red)
    ax = axes2[0, 1]
    for ch, col, name in [(0, "r", "R"), (1, "g", "G"), (2, "b", "B")]:
        ax.plot(xs, prof_sr[:, ch], color=col, linestyle="-", linewidth=2.0, label=f"Sim {name}")
        ax.plot(xs, prof_rr[:, ch], color=col, linestyle="--", linewidth=1.8, alpha=0.85, label=f"Real {name}")
    ax.axvline(96, color="gray", linestyle=":", alpha=0.6)
    ax.axvline(288, color="gray", linestyle=":", alpha=0.6)
    ax.set_title("Horizontal RGB Profile (Red: Sim-3 vs Real-2)")
    ax.set_xlabel("Rectified X (px)  [LEDs at x=96, 288]")
    ax.set_ylabel("Mean Pixel Value [0-255]")
    ax.set_ylim(-5, 265)
    ax.legend(ncol=3, fontsize=8)
    ax.grid(alpha=0.3)

    # (1,0) Radial Frequency Spectrum (FFT) — sharpness / blur / noise floor
    freqs, spec_sb = compute_radial_fft([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for _, im in sim_blue])
    _, spec_rb = compute_radial_fft([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for _, im in real_blue])
    _, spec_sr = compute_radial_fft([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for _, im in sim_red])
    _, spec_rr = compute_radial_fft([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for _, im in real_red])
    ax = axes2[1, 0]
    ax.plot(freqs[1:], spec_sb[1:], "b-", lw=2, label="Sim Blue-3")
    ax.plot(freqs[1:], spec_rb[1:], "b--", lw=2, label="Real Blue-3 (640x480)")
    ax.plot(freqs[1:], spec_sr[1:], "r-", lw=2, label="Sim Red-3")
    ax.plot(freqs[1:], spec_rr[1:], "r--", lw=2, label="Real Red-2 (1440x1080)")
    ax.set_title("Radial Spatial Frequency Spectrum (Sharpness vs Blur / Noise)")
    ax.set_xlabel("Normalized Spatial Frequency (0=DC, 1=Nyquist)")
    ax.set_ylabel("Log Power")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # (1,1) Region-wise Pixel Luminance & Noise Std Bar Chart (Blue-3)
    pix_masks = build_region_masks(CANVAS, CANVAS)
    def region_pix_stats(imgs):
        grays = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) for _, im in imgs], axis=0)
        res = {}
        for rn, m in pix_masks.items():
            vals = grays[:, m]
            res[rn] = (float(vals.mean()), float(np.percentile(vals, 95)), float(vals.std()))
        return res

    st_sb = region_pix_stats(sim_blue)
    st_rb = region_pix_stats(real_blue)
    st_sr = region_pix_stats(sim_red)
    st_rr = region_pix_stats(real_red)

    rnames = list(pix_masks.keys())
    x_pos = np.arange(len(rnames))
    w_bar = 0.2
    ax = axes2[1, 1]
    ax.bar(x_pos - 1.5*w_bar, [st_sb[r][0] for r in rnames], w_bar, color="#2b6cb0", label="Sim Blue-3 Mean")
    ax.bar(x_pos - 0.5*w_bar, [st_rb[r][0] for r in rnames], w_bar, color="#90cdf4", label="Real Blue-3 Mean")
    ax.bar(x_pos + 0.5*w_bar, [st_sr[r][0] for r in rnames], w_bar, color="#c53030", label="Sim Red-3 Mean")
    ax.bar(x_pos + 1.5*w_bar, [st_rr[r][0] for r in rnames], w_bar, color="#feb2b2", label="Real Red-2 Mean")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(rnames)
    ax.set_title("Region-Wise Mean Luminance [0-255]")
    ax.set_ylabel("Mean Gray Level")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig2_path = out_dir / "optical_params_compare.png"
    fig2.savefig(fig2_path)
    plt.close(fig2)

    print("\n=== REGION-WISE PIXEL STATS (Mean / P95 / Std) ===")
    for rn in rnames:
        print(f"  {rn:12s} | SimB3={st_sb[rn][0]:5.1f}/{st_sb[rn][1]:5.1f} | RealB3={st_rb[rn][0]:5.1f}/{st_rb[rn][1]:5.1f} | "
              f"SimR3={st_sr[rn][0]:5.1f}/{st_sr[rn][1]:5.1f} | RealR2={st_rr[rn][0]:5.1f}/{st_rr[rn][1]:5.1f}")
    print(f"\nSaved visualizations:\n  1) {fig1_path}\n  2) {fig2_path}")


if __name__ == "__main__":
    main()
