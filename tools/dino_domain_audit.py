#!/usr/bin/env python3
"""Compare real (R4/B4 hit & miss) vs synthetic (PlanA2_16000 R4/B4) using:
  1. Pixel/photometric histograms (full_lum, digit_lum, bg_lum, contrast, digit B-R, sat_frac, w/h)
  2. DINOv2 (facebook/dinov2-small, local HF cache) embeddings on armor crops & full frames:
     - Cosine similarity matrix, RBF-MMD^2, kNN distance to synthetic
     - UMAP 2D scatter + outlier gallery (farthest real B4_miss vs nearest synth B4)
"""
from __future__ import annotations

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
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bench_opensource_models as bo
import eval_dualpose_full as edf
import zero_shot_3d_eval as zse

OUT_DIR = ROOT / "tmp" / "dino_audit"


def extract_crop_and_stats(img: np.ndarray, box: np.ndarray, pad: float = 0.28):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    side = max(bw, bh) * (1.0 + 2.0 * pad)
    sx1, sy1 = int(round(cx - side * 0.5)), int(round(cy - side * 0.5))
    sx2, sy2 = int(round(cx + side * 0.5)), int(round(cy + side * 0.5))
    # pad with border replicate if out of bounds
    pl, pt = max(0, -sx1), max(0, -sy1)
    pr, pb = max(0, sx2 - W), max(0, sy2 - H)
    crop = img[max(0, sy1):min(H, sy2), max(0, sx1):min(W, sx2)]
    if crop.size == 0:
        return None, None
    if pl or pt or pr or pb:
        crop = cv2.copyMakeBorder(crop, pt, pb, pl, pr, cv2.BORDER_REPLICATE)

    # photometric stats on tight inner region
    ix1, ix2 = max(0, int(x1 + bw * 0.25)), min(W, int(x2 - bw * 0.25))
    iy1, iy2 = max(0, int(y1 + bh * 0.15)), min(H, int(y2 - bh * 0.15))
    inner = img[iy1:iy2, ix1:ix2]
    fx1, fy1, fx2, fy2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))
    fb = img[fy1:fy2, fx1:fx2].astype(np.float32)
    if inner.size < 12 or fb.size < 12:
        return None, None
    b, g, r = inner[:, :, 0].astype(np.float32), inner[:, :, 1].astype(np.float32), inner[:, :, 2].astype(np.float32)
    gray = 0.114 * b + 0.587 * g + 0.299 * r
    hi = gray >= np.percentile(gray, 90)
    lo = gray <= np.percentile(gray, 35)
    # lightbar color bleed measure: top 15% brightest pixels in full box
    fmax = fb.max(axis=2)
    sat_frac = float((fmax >= 245).mean())
    full_lum = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
    stats = {
        "full_lum": full_lum,
        "digit_lum": float(gray[hi].mean()),
        "bg_lum": float(gray[lo].mean()),
        "contrast": float(gray[hi].mean() - gray[lo].mean()),
        "digit_B-R": float(b[hi].mean() - r[hi].mean()),
        "sat_frac": sat_frac,
        "diag": float(np.hypot(bw, bh)),
        "wh": float(bw / bh),
    }
    return crop, stats


@torch.inference_mode()
def embed_dinov2(images_bgr: list[np.ndarray], processor, model, device: str, bs: int = 64) -> np.ndarray:
    feats = []
    for i in range(0, len(images_bgr), bs):
        batch_pil = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in images_bgr[i:i + bs]]
        inputs = processor(images=batch_pil, return_tensors="pt").to(device)
        out = model(**inputs)
        # L2-normalized CLS token
        cls = out.last_hidden_state[:, 0, :]
        cls = torch.nn.functional.normalize(cls.float(), dim=-1)
        feats.append(cls.cpu().numpy())
    return np.concatenate(feats, axis=0)


def rbf_mmd2(X: np.ndarray, Y: np.ndarray) -> float:
    """Unbiased-ish RBF MMD^2 with median heuristic on L2-normalized vectors."""
    def sq_dist(A, B):
        return np.clip(2.0 - 2.0 * (A @ B.T), 0.0, 4.0)
    dxy = sq_dist(X, Y)
    med = float(np.median(dxy))
    gamma = 1.0 / max(med, 1e-4)
    Kxx = np.exp(-gamma * sq_dist(X, X))
    Kyy = np.exp(-gamma * sq_dist(Y, Y))
    Kxy = np.exp(-gamma * dxy)
    return float(Kxx.mean() + Kyy.mean() - 2.0 * Kxy.mean())


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "facebook/dinov2-small"
    print(f"Loading {model_id} (local_files_only=True) on {device}...")
    processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
    dino = AutoModel.from_pretrained(model_id, local_files_only=True).to(device).eval()

    # 1. Load real val + run PlanA2_8000 to split hit/miss for no4
    YOLO, _, _ = zse.load_ultralytics_ulm()
    det = YOLO(str(ROOT / "tmp/plan_a_eval/plan_a2_8000/runs/PlanA2_8000_MuSGD/weights/best.pt"))
    val_img_dir = ROOT / "tmp/zs_3d_eval/ds_clean_val_full/images/val"
    val_lbl_dir = ROOT / "tmp/zs_3d_eval/ds_clean_val_full/labels/val"
    gt_all = bo.load_val_gt(val_img_dir, val_lbl_dir)
    preds = edf.run_dualpose_predict_dir(det, [x[0] for x in gt_all], imgsz=640, conf=0.25, iou=0.5)

    groups = {k: {"crops": [], "stats": [], "meta": []} for k in ("R4_hit", "R4_miss", "B4_hit", "B4_miss", "Synth_R4", "Synth_B4")}
    real_full_imgs, real_full_tags = [], []
    seen_real = set()

    for ip, w, h, objs in gt_all:
        ps = preds[ip.name]
        img = cv2.imread(str(ip))
        if img is None:
            continue
        has_r4 = has_b4 = False
        for o in objs:
            if o["veh"] != 4:
                continue
            col_c = "R4" if int(o["col"]) == 0 else "B4"
            if col_c == "R4": has_r4 = True
            else: has_b4 = True
            best_iou, best_p = 0.0, None
            for p in ps:
                iou = bo.box_iou(bo.kpts_to_box(p["kpts"]), o["box"])
                if iou > best_iou:
                    best_iou, best_p = iou, p
            hit = (best_p is not None and best_iou >= 0.5 and int(best_p["veh"]) == 4 and int(best_p["col"]) == int(o["col"]))
            gk = f"{col_c}_{'hit' if hit else 'miss'}"
            if o["diag"] < 30:
                continue
            crop, st = extract_crop_and_stats(img, o["box"])
            if crop is not None:
                groups[gk]["crops"].append(cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA))
                groups[gk]["stats"].append(st)
                groups[gk]["meta"].append({"name": ip.name, "diag": float(o["diag"])})
        if (has_r4 or has_b4) and ip.name not in seen_real and len(real_full_imgs) < 260:
            seen_real.add(ip.name)
            real_full_imgs.append(cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA))
            real_full_tags.append("real_B4" if (has_b4 and not has_r4) else ("real_R4" if (has_r4 and not has_b4) else "real_both"))

    # 2. Load synthetic PlanA2_16000 sample
    s_img_dir = OUT_DIR / "synth_sample/images/train"
    s_lbl_dir = OUT_DIR / "synth_sample/labels/train"
    synth_full_imgs = []
    for lp in sorted(s_lbl_dir.glob("*.txt")):
        ip = s_img_dir / f"{lp.stem}.jpg"
        if not ip.exists():
            ip = s_img_dir / f"{lp.stem}.png"
        if not ip.exists():
            continue
        img = cv2.imread(str(ip))
        if img is None:
            continue
        H, W = img.shape[:2]
        if len(synth_full_imgs) < 220:
            synth_full_imgs.append(cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA))
        for ln in lp.read_text().splitlines():
            t = ln.split()
            if len(t) < 6:
                continue
            c, v = int(t[0]), int(t[1])
            if v != 4 or c not in (0, 1):
                continue
            cx, cy, bw, bh = float(t[2]) * W, float(t[3]) * H, float(t[4]) * W, float(t[5]) * H
            box = np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dtype=np.float32)
            diag = float(np.hypot(bw, bh))
            if diag < 30:
                continue
            crop, st = extract_crop_and_stats(img, box)
            gk = "Synth_R4" if c == 0 else "Synth_B4"
            if crop is not None and len(groups[gk]["crops"]) < 320:
                groups[gk]["crops"].append(cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA))
                groups[gk]["stats"].append(st)
                groups[gk]["meta"].append({"name": ip.name, "diag": diag})

    print("Crop counts (diag >= 30px):")
    for k, g in groups.items():
        print(f"  {k:10s}: {len(g['crops'])}")

    # 3. DINOv2 crop embeddings
    all_keys = ["R4_hit", "R4_miss", "B4_hit", "B4_miss", "Synth_R4", "Synth_B4"]
    emb = {}
    for k in all_keys:
        if groups[k]["crops"]:
            emb[k] = embed_dinov2(groups[k]["crops"], processor, dino, device)

    # Full-frame embeddings (real vs synth)
    real_full_emb = embed_dinov2(real_full_imgs, processor, dino, device)
    synth_full_emb = embed_dinov2(synth_full_imgs, processor, dino, device)
    full_mmd = rbf_mmd2(real_full_emb, synth_full_emb)
    full_cos = float((real_full_emb.mean(0) / np.linalg.norm(real_full_emb.mean(0))) @ (synth_full_emb.mean(0) / np.linalg.norm(synth_full_emb.mean(0))))
    print(f"\nFull-frame DINOv2 Real vs Synth: centroid_cos={full_cos:.4f}, RBF-MMD^2={full_mmd:.4f}")

    # 4. Pairwise metrics on crops
    print("\n=== CROP DINOv2 RBF-MMD^2 (lower = closer domain) ===")
    for k in ("R4_hit", "R4_miss", "B4_hit", "B4_miss"):
        mr = rbf_mmd2(emb[k], emb["Synth_R4"])
        mb = rbf_mmd2(emb[k], emb["Synth_B4"])
        same = mb if k.startswith("B") else mr
        sim_b = 1.0 - float((emb[k] @ emb["Synth_B4"].T).max(axis=1).mean())
        sim_r = 1.0 - float((emb[k] @ emb["Synth_R4"].T).max(axis=1).mean())
        same_nn = sim_b if k.startswith("B") else sim_r
        print(f"  {k:8s} vs Synth_R4 MMD2={mr:.4f} | vs Synth_B4 MMD2={mb:.4f} | same-col mean 1NN cos_dist={same_nn:.4f}")

    # Compare pixel histograms summary
    print("\n=== PHOTOMETRIC HISTOGRAM MEDIANS (diag >= 30px) ===")
    feat_keys = ["full_lum", "digit_lum", "bg_lum", "contrast", "digit_B-R", "sat_frac", "wh", "diag"]
    hdr = f"{'Group':10s} | " + " | ".join(f"{fk:>9s}" for fk in feat_keys)
    print(hdr)
    print("-" * len(hdr))
    summary = {"full_frame": {"centroid_cos": full_cos, "mmd2": full_mmd}, "crop_mmd2": {}, "hist_medians": {}}
    for k in all_keys:
        vals = {fk: round(float(np.median([s[fk] for s in groups[k]["stats"]])), 3) for fk in feat_keys}
        summary["hist_medians"][k] = vals
        print(f"{k:10s} | " + " | ".join(f"{vals[fk]:9.3f}" for fk in feat_keys))

    for k in ("R4_hit", "R4_miss", "B4_hit", "B4_miss"):
        summary["crop_mmd2"][k] = {
            "vs_Synth_R4": round(rbf_mmd2(emb[k], emb["Synth_R4"]), 4),
            "vs_Synth_B4": round(rbf_mmd2(emb[k], emb["Synth_B4"]), 4),
            "1nn_cos_dist_same": round(1.0 - float((emb[k] @ emb["Synth_B4" if k.startswith("B") else "Synth_R4"].T).max(axis=1).mean()), 4),
        }

    # 5. Plot combined figure: 6 histograms (real B4/R4 vs synth B4/R4) + DINOv2 UMAP (crops) + DINOv2 PCA (full frames)
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.8), constrained_layout=True)
    h_specs = [
        ("full_lum", "Full-Frame Luminance"),
        ("bg_lum", "Plate Dark Bg Luminance"),
        ("digit_B-R", "Inner Digit (B - R) Tint"),
        ("sat_frac", "Box Saturated Frac (>=245)"),
        ("contrast", "Digit - Bg Contrast"),
        ("wh", "Box Aspect Ratio (W/H)"),
    ]
    colors = {
        "R4_hit": "#d62728", "R4_miss": "#ff9896",
        "B4_hit": "#1f77b4", "B4_miss": "#aec7e8",
        "Synth_R4": "#8c564b", "Synth_B4": "#17becf",
    }
    for idx, (fk, title) in enumerate(h_specs):
        ax = axes[idx // 4, idx % 4]
        for k in ("B4_hit", "B4_miss", "Synth_B4", "R4_hit", "Synth_R4"):
            arr = np.array([s[fk] for s in groups[k]["stats"]])
            if fk == "digit_B-R":
                arr = np.clip(arr, -80, 120)
            ls = "--" if k.startswith("Synth_") else "-"
            lw = 2.0 if k in ("B4_miss", "Synth_B4", "R4_hit") else 1.2
            ax.hist(arr, bins=24, density=True, histtype="step", label=k, color=colors[k], linestyle=ls, linewidth=lw)
        ax.set_title(title)
        ax.grid(alpha=0.2)
        if idx == 0:
            ax.legend(fontsize=7)

    # Panel (1,2): DINOv2 crop PCA->2D (fast, deterministic, preserves global distances)
    ax_c = axes[1, 2]
    X_all = np.concatenate([emb[k] for k in all_keys], axis=0)
    labels_all = sum(([k] * len(emb[k]) for k in all_keys), [])
    pca_c = PCA(n_components=2, random_state=42).fit_transform(X_all)
    off = 0
    for k in all_keys:
        n = len(emb[k])
        mk = "^" if k.startswith("Synth_") else ("x" if "miss" in k else "o")
        al = 0.55 if "hit" in k else 0.72
        ax_c.scatter(pca_c[off:off + n, 0], pca_c[off:off + n, 1], s=18, marker=mk, alpha=al, color=colors[k], label=k)
        off += n
    ax_c.set_title("DINOv2 Crop PCA (2D)\n▲=Synth  ●=Hit  ×=Miss")
    ax_c.legend(fontsize=6.5, ncol=2)
    ax_c.grid(alpha=0.2)

    # Panel (1,3): DINOv2 full-frame PCA->2D
    ax_f = axes[1, 3]
    Xf = np.concatenate([real_full_emb, synth_full_emb], axis=0)
    pca_f = PCA(n_components=2, random_state=42).fit_transform(Xf)
    nr = len(real_full_emb)
    ax_f.scatter(pca_f[:nr, 0], pca_f[:nr, 1], s=18, alpha=0.6, color="#1f77b4", label=f"Real XJTLU ({nr})")
    ax_f.scatter(pca_f[nr:, 0], pca_f[nr:, 1], s=18, alpha=0.6, color="#ff7f0e", marker="^", label=f"Synth PlanA2 ({len(synth_full_emb)})")
    ax_f.set_title(f"DINOv2 Full-Frame PCA\ncos={full_cos:.3f}, MMD²={full_mmd:.3f}")
    ax_f.legend(fontsize=8)
    ax_f.grid(alpha=0.2)

    fig.savefig(OUT_DIR / "dino_and_histograms.png", dpi=150)
    plt.close(fig)

    # 6. Visual gallery: 8 farthest B4_miss crops (from Synth_B4 in DINOv2) | nearest Synth_B4 | nearest B4_hit
    sim_to_synth = emb["B4_miss"] @ emb["Synth_B4"].T
    max_sim_synth = sim_to_synth.max(axis=1)
    nn_synth = sim_to_synth.argmax(axis=1)
    sim_to_hit = emb["B4_miss"] @ emb["B4_hit"].T
    nn_hit = sim_to_hit.argmax(axis=1)

    order = np.argsort(max_sim_synth)[:8]  # lowest cosine sim = largest domain gap
    cell = 160
    canvas = np.zeros((cell * 3 + 60, cell * 8, 3), dtype=np.uint8)
    titles_row = ["B4_miss (farthest)", "NN Synth_B4", "NN Real B4_hit"]
    for col_i, idx in enumerate(order):
        m_img = groups["B4_miss"]["crops"][idx].copy()
        s_img = groups["Synth_B4"]["crops"][int(nn_synth[idx])].copy()
        h_img = groups["B4_hit"]["crops"][int(nn_hit[idx])].copy()
        name = groups["B4_miss"]["meta"][idx]["name"]
        d = groups["B4_miss"]["meta"][idx]["diag"]
        cv2.putText(m_img, f"{name} d={d:.0f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(m_img, f"sim={max_sim_synth[idx]:.2f}", (4, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 200, 255), 1, cv2.LINE_AA)
        cv2.putText(s_img, f"s={max_sim_synth[idx]:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(h_img, f"s={sim_to_hit[idx, nn_hit[idx]]:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 220, 0), 1, cv2.LINE_AA)
        for r_i, im_cell in enumerate((m_img, s_img, h_img)):
            y0 = 20 + r_i * (cell + 20)
            canvas[y0:y0 + cell, col_i * cell:(col_i + 1) * cell] = im_cell
            if col_i == 0:
                cv2.putText(canvas, titles_row[r_i], (4, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT_DIR / "b4_miss_vs_synth_nn.jpg"), canvas)

    # Also save UMAP separately if available (nice nonlinear cluster view)
    try:
        import umap
        reducer = umap.UMAP(n_neighbors=25, min_dist=0.15, metric="cosine", random_state=42)
        u2 = reducer.fit_transform(X_all)
        fig2, ax = plt.subplots(figsize=(8.2, 6.4), constrained_layout=True)
        off = 0
        for k in all_keys:
            n = len(emb[k])
            mk = "^" if k.startswith("Synth_") else ("x" if "miss" in k else "o")
            al = 0.58 if "hit" in k else 0.78
            ax.scatter(u2[off:off + n, 0], u2[off:off + n, 1], s=22, marker=mk, alpha=al, color=colors[k], label=f"{k} ({n})")
            off += n
        ax.set_title("DINOv2 Crop UMAP (cosine): Real R4/B4 (Hit/Miss) vs Synth PlanA2_16000")
        ax.legend(fontsize=8.5, ncol=2)
        ax.grid(alpha=0.2)
        fig2.savefig(OUT_DIR / "dino_umap_crops.png", dpi=150)
        plt.close(fig2)
    except Exception as e:
        print(f"UMAP skipped: {e}")

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved outputs -> {OUT_DIR}")


if __name__ == "__main__":
    main()
