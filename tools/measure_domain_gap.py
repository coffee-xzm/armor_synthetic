#!/usr/bin/env python3
"""Measure Sim-vs-Real Domain Gap in DINOv2 / DINOv3 feature space.

Computes:
  1. FDD  (Frechet DINO Distance — lower is better)
  2. PAD  (Proxy A-Distance via 5-fold Linear SVM / LogReg, in [0, 2] — lower is better)
  3. Mean Cosine Similarity (nearest real neighbor for each sim sample — higher is better)
  4. Density & Coverage (k-NN manifold fidelity & coverage, ICML 2020)

Evaluates BOTH:
  - Full-frame images (measures background + object gap)
  - Armor-cropped patches (isolates pure armor appearance gap)
  - Real-A vs Real-B control baseline (anchors what normal inter-video real gap looks like)

Usage:
  python3 tools/measure_domain_gap.py --sim-dir tmp/sim_batch_3
  # Once HF_TOKEN is set for gated DINOv3:
  HF_TOKEN=hf_xxx python3 tools/measure_domain_gap.py --sim-dir tmp/sim_batch_3 \
      --model facebook/dinov3-vits16-pretrain-lvd1689m
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import linalg
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import recognize_all as ra  # noqa: E402


def sample_real_frames(video_dir: Path, per_video: int = 6) -> list[tuple[str, np.ndarray]]:
    videos = [
        "近距离陀螺.avi",
        "中距离陀螺.avi",
        "远距离陀螺.avi",
        "远距离平移.avi",
        "远处旋转平移.avi",
        "近距离上下陀螺.avi",
    ]
    out = []
    for vn in videos:
        vp = video_dir / vn
        if not vp.exists():
            continue
        cap = cv2.VideoCapture(str(vp))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            continue
        idxs = np.linspace(max(10, int(total * 0.05)), max(11, int(total * 0.92)), per_video, dtype=int)
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, frame = cap.read()
            if ok and frame is not None:
                out.append((f"{vp.stem}_{fi}", frame))
        cap.release()
    return out


def crop_armor(img: np.ndarray, box_xyxy: list[float], expand: float = 1.6) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    side = max(x2 - x1, y2 - y1) * expand
    half = max(side * 0.5, 24.0)
    ix1, iy1 = max(0, int(cx - half)), max(0, int(cy - half))
    ix2, iy2 = min(w, int(cx + half)), min(h, int(cy + half))
    crop = img[iy1:iy2, ix1:ix2]
    return crop if crop.size > 0 else img


@torch.no_grad()
def extract_features(
    images_bgr: list[np.ndarray],
    processor,
    model,
    device: str,
    batch_size: int = 16,
) -> np.ndarray:
    feats = []
    for i in range(0, len(images_bgr), batch_size):
        batch_pil = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in images_bgr[i : i + batch_size]]
        inputs = processor(images=batch_pil, return_tensors="pt").to(device)
        out = model(**inputs)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            vec = out.pooler_output
        else:
            vec = out.last_hidden_state[:, 0]  # CLS token
        feats.append(vec.float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def frechet_distance(f1: np.ndarray, f2: np.ndarray, eps: float = 1e-6) -> float:
    mu1, mu2 = f1.mean(axis=0), f2.mean(axis=0)
    s1 = np.cov(f1, rowvar=False) + np.eye(f1.shape[1]) * eps
    s2 = np.cov(f2, rowvar=False) + np.eye(f2.shape[1]) * eps
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(s1 + s2 - 2.0 * covmean))


def proxy_a_distance(f_sim: np.ndarray, f_real: np.ndarray) -> tuple[float, float]:
    X = np.vstack([f_sim, f_real])
    y = np.array([0] * len(f_sim) + [1] * len(f_real))
    X = StandardScaler().fit_transform(X)
    clf = LogisticRegression(C=0.1, max_iter=1000)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    acc = float(cross_val_score(clf, X, y, cv=skf, scoring="accuracy").mean())
    err = 1.0 - acc
    pad = max(0.0, 2.0 * (1.0 - 2.0 * err))
    return pad, acc


def density_coverage(real_f: np.ndarray, sim_f: np.ndarray, k: int = 5) -> tuple[float, float, float]:
    # L2-normalize features for cosine geometry
    r = real_f / (np.linalg.norm(real_f, axis=1, keepdims=True) + 1e-8)
    s = sim_f / (np.linalg.norm(sim_f, axis=1, keepdims=True) + 1e-8)

    # Pairwise Euclidean distances on unit sphere
    d_rr = np.linalg.norm(r[:, None, :] - r[None, :, :], axis=2)
    np.fill_diagonal(d_rr, np.inf)
    r_kth = np.partition(d_rr, k - 1, axis=1)[:, k - 1]  # (N_real,)

    d_rs = np.linalg.norm(r[:, None, :] - s[None, :, :], axis=2)  # (N_real, N_sim)
    # Density: avg number of real k-NN balls containing each sim sample / k
    in_ball = (d_rs <= r_kth[:, None])  # (N_real, N_sim)
    density = float(in_ball.sum(axis=0).mean() / k)
    # Coverage: fraction of real samples whose nearest sim sample is within their k-NN radius
    min_d_rs = d_rs.min(axis=1)
    coverage = float((min_d_rs <= r_kth).mean())
    # Mean nearest-neighbor cosine similarity (sim -> real)
    cos_sim = float((s @ r.T).max(axis=1).mean())
    return density, coverage, cos_sim


def report_pair(name: str, f_a: np.ndarray, f_b: np.ndarray):
    fdd = frechet_distance(f_a, f_b)
    pad, acc = proxy_a_distance(f_a, f_b)
    dens, cov, cos = density_coverage(f_b, f_a, k=5)
    print(f"{name:34s} | FDD={fdd:7.2f} | PAD={pad:4.2f} (cls={acc*100:5.1f}%) | CosNN={cos:5.3f} | Dens={dens:4.2f} | Cov={cov*100:5.1f}%")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sim-dir", type=str, default="tmp/sim_batch_3")
    p.add_argument("--model", type=str, default="facebook/dinov2-small")
    p.add_argument("--per-video", type=int, default=6)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[measure_domain_gap] Loading {args.model} on {device}...")
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()

    # Load sim images
    sim_dir = Path(args.sim_dir).resolve()
    meta = json.loads((sim_dir / "meta.json").read_text())
    sim_imgs = [cv2.imread(str(sim_dir / s["file"])) for s in meta["samples"]]

    # Load real video frames
    vid_dir = ROOT / "thirdparty/26_NNDeployment_Lib_and_Detection_Models/测试视频"
    real_named = sample_real_frames(vid_dir, per_video=args.per_video)
    real_imgs = [im for _, im in real_named]
    print(f"[measure_domain_gap] Loaded {len(sim_imgs)} sim images, {len(real_imgs)} real frames.")

    # Use nn-v8n-armor to crop armor patches consistently for both sim and real
    v8_spec = [m for m in ra.MODELS if m.key == "nn-v8n-armor"][0]
    det_runner = ra.Runner(v8_spec, conf=0.25)

    sim_crops = []
    for im in sim_imgs:
        dets, _ = det_runner.infer(im)
        if dets:
            top = max(dets, key=lambda d: d["score"])
            sim_crops.append(crop_armor(im, top["box"]))
        else:
            sim_crops.append(im)

    real_crops = []
    real_crop_groups = []
    for name, im in real_named:
        dets, _ = det_runner.infer(im)
        if dets:
            top = max(dets, key=lambda d: d["score"])
            real_crops.append(crop_armor(im, top["box"]))
            real_crop_groups.append(name.split("_")[0])

    print(f"[measure_domain_gap] Extracted {len(sim_crops)} sim armor crops, {len(real_crops)} real armor crops.")

    # Extract DINO features
    f_sim_full = extract_features(sim_imgs, processor, model, device)
    f_real_full = extract_features(real_imgs, processor, model, device)
    f_sim_crop = extract_features(sim_crops, processor, model, device)
    f_real_crop = extract_features(real_crops, processor, model, device)

    # Control baseline: Real-A (first 3 videos: 近/中/远陀螺) vs Real-B (last 3 videos: 远平移/远旋平/近上下陀螺)
    mid_full = len(f_real_full) // 2
    mid_crop = len(f_real_crop) // 2

    print(f"\n=== DINO FEATURE-SPACE DOMAIN GAP ({args.model}, dim={f_sim_full.shape[1]}) ===")
    print(f"{'Comparison':34s} | {'FDD':>11s} | {'PAD (Domain Cls)':>19s} | {'CosNN':>11s} | {'Dens':>9s} | {'Cov':>10s}")
    print("-" * 112)
    report_pair("Control: Real-A vs Real-B (Full)", f_real_full[:mid_full], f_real_full[mid_full:])
    report_pair("Sim vs Real (Full 1440x1080)", f_sim_full, f_real_full)
    print("-" * 112)
    report_pair("Control: Real-A vs Real-B (Crop)", f_real_crop[:mid_crop], f_real_crop[mid_crop:])
    report_pair("Sim vs Real (Armor Crop 1.6x)", f_sim_crop, f_real_crop)


if __name__ == "__main__":
    main()
