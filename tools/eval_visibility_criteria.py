#!/usr/bin/env python3
"""First-principles post-pipeline armor visibility & identifiability audit v2 (Hydra).

Uses shared tools/visibility_gate.py on FINAL post-ISP/dark-DR/JPEG images at
YOLO input resolution (imgsz=640):
  1. Geometry: ray separation theta_LR & Rayleigh pixel separation d_perp_640
  2. Digit signal preservation: own clean render_rgba aligned to FINAL distorted
     corners (labels/train/*.txt) with robust MAD-IRLS affine fit ->
     inlier_frac, ncc_inlier, fisher_z, snr_inlier
  3. Color identifiability: background-relative chroma SNR z_col_rel (delta R-B)
     vs absolute z_col_abs for direct comparison

Usage:
  python3 tools/eval_visibility_criteria.py
  python3 tools/eval_visibility_criteria.py dataset.max_samples=2000 color.min_z_col_rel=2.5
"""

from __future__ import annotations

import json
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

PROBE_IDS = [
    "bf_2178",
    "bf_5454",
    "bf_6508",
    "bf_6401",
    "bf_5722",
    "bf_1194",
    "bf_830",
    "fp_146_r2",
    "fp_241",
    "fp_2307",
    "fp_1902",
    "bf_5070",
    "bf_3830",
    "fp_1084",
    "rmuc_00763",
]


def parse_first_label_line(lbl_path: Path) -> tuple[int, int, np.ndarray] | None:
    if not lbl_path.exists():
        return None
    for line in lbl_path.read_text().splitlines():
        ps = line.strip().split()
        if len(ps) < 17:
            continue
        col = int(ps[0])
        veh = int(ps[1])
        kpts = np.array(
            [
                [float(ps[6]), float(ps[7])],
                [float(ps[9]), float(ps[10])],
                [float(ps[12]), float(ps[13])],
                [float(ps[15]), float(ps[16])],
            ],
            dtype=np.float32,
        )
        return col, veh, kpts
    return None


def make_contact_sheet(
    records: list[dict],
    title: str,
    out_path: Path,
    cell: int,
    cols: int,
    stretch_panel: bool = False,
) -> None:
    if not records:
        return
    rows = (len(records) + cols - 1) // cols
    tw = cell * 2 if stretch_panel else cell
    canvas = np.full((rows * cell + 34, cols * tw, 3), 20, dtype=np.uint8)
    cv2.putText(canvas, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 230, 255), 1, cv2.LINE_AA)
    im_cache: dict[str, np.ndarray] = {}

    for idx, r in enumerate(records):
        ri, ci = divmod(idx, cols)
        ip = r["img_path"]
        if ip not in im_cache:
            im_cache[ip] = cv2.imread(ip)
        im = im_cache[ip]
        if im is None:
            continue
        h, w = im.shape[:2]
        kp = r["kp_norm"] * np.array([w, h], dtype=np.float32)
        cx0, cy0 = float(kp[:, 0].mean()), float(kp[:, 1].mean())
        span = max(float(kp[:, 0].max() - kp[:, 0].min()), float(kp[:, 1].max() - kp[:, 1].min()), 20.0) * 2.5
        x0, y0 = max(0, int(cx0 - span * 0.5)), max(0, int(cy0 - span * 0.5))
        x1, y1 = min(w, int(cx0 + span * 0.5)), min(h, int(cy0 + span * 0.5))
        crop = im[y0:y1, x0:x1].copy()
        pts = (kp - np.array([x0, y0])).astype(np.int32)
        col_bgr = (0, 255, 0) if r["all_ok"] else (0, 0, 255)
        cv2.polylines(crop, [pts], True, col_bgr, 1, cv2.LINE_AA)
        crop_r = cv2.resize(crop, (cell - 4, cell - 4), interpolation=cv2.INTER_LINEAR)

        c_tag = ["R", "B", "G"][r["color"]]
        tag = r["fail_reason"].upper()
        cv2.putText(
            crop_r,
            f"{r['id']} {c_tag}{r['veh']} [{tag}]",
            (4, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (180, 255, 180) if r["all_ok"] else (90, 90, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            crop_r,
            f"ncc={r['ncc_inlier']:.2f} snr={r['snr_inlier']:.2f} in={r['inlier_frac']:.2f}",
            (4, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            crop_r,
            f"ze={r['z_col_eff']:.1f} za={r['z_col_abs']:.1f} dp={r['d_perp_640']:.1f}",
            (4, cell - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (160, 240, 255),
            1,
            cv2.LINE_AA,
        )

        px = ci * tw + 2
        py = ri * cell + 34 + 2
        canvas[py : py + cell - 4, px : px + cell - 4] = crop_r

        if stretch_panel:
            # Rectify and contrast-stretch inner sticker to confirm visually whether info exists
            dst = np.array([[0, 0], [0, 63], [63, 63], [63, 0]], dtype=np.float32)
            H = cv2.getPerspectiveTransform(kp, dst)
            rect = cv2.warpPerspective(im, H, (64, 64))
            g = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY).astype(np.float32)
            inner = g[4:60, 12:52]
            p1, p99 = float(np.percentile(inner, 1)), float(np.percentile(inner, 99))
            st = np.clip((g - p1) / max(p99 - p1, 1.0) * 255.0, 0, 255).astype(np.uint8)
            st_bgr = cv2.resize(cv2.cvtColor(st, cv2.COLOR_GRAY2BGR), (cell - 4, cell - 4), interpolation=cv2.INTER_NEAREST)
            cv2.putText(st_bgr, f"stretch [{int(p1)},{int(p99)}]", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 230, 255), 1, cv2.LINE_AA)
            canvas[py : py + cell - 4, px + cell : px + cell + cell - 4] = st_bgr

    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])


def pick_spread(items: list[dict], n: int) -> list[dict]:
    if len(items) <= n:
        return items
    idxs = [int(i * (len(items) - 1) / (n - 1)) for i in range(n)]
    return [items[i] for i in idxs]


def make_hist_figure(records: list[dict], cfg: DictConfig, out_path: Path) -> None:
    d_perp = np.clip(np.array([r["d_perp_640"] for r in records]), 0.0, 80.0)
    ncc_in = np.clip(np.array([r["ncc_inlier"] for r in records]), -0.4, 1.0)
    snr_in = np.clip(np.array([r["snr_inlier"] for r in records]), 0.0, 8.0)
    in_frac = np.array([r["inlier_frac"] for r in records])
    z_rel_lit = np.clip(np.array([r["z_col_eff"] for r in records if r["color"] in (0, 1)]), -10.0, 35.0)
    z_abs_lit = np.clip(np.array([r["z_col_abs"] for r in records if r["color"] in (0, 1)]), -10.0, 35.0)

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.5), dpi=130)

    ax = axes[0, 0]
    ax.hist(d_perp, bins=50, color="#4e79a7", alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.axvline(float(cfg.geometry.min_ray_sep_px), color="#d62728", linestyle="--", lw=1.8,
               label=f"Rayleigh={cfg.geometry.min_ray_sep_px:.1f} px")
    ax.set_title("1. Ray Bar Separation d_perp @640 (px)", fontweight="bold")
    ax.set_xlabel("d_perp_640 (px)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.hist(ncc_in, bins=55, color="#59a14f", alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.axvline(float(cfg.digit.min_ncc_inlier), color="#d62728", linestyle="--", lw=1.8,
               label=f"min NCC={cfg.digit.min_ncc_inlier:.2f}")
    ax.set_title("2. Own-Clean Robust Inlier NCC (v2)", fontweight="bold")
    ax.set_xlabel("ncc_inlier (distortion-aligned render_rgba vs final)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[0, 2]
    ax.hist(snr_in, bins=55, color="#f28e2b", alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.axvline(float(cfg.digit.min_snr_inlier), color="#d62728", linestyle="--", lw=1.8,
               label=f"min SNR={cfg.digit.min_snr_inlier:.2f}")
    ax.set_title("3. Inlier Signal-to-Noise Ratio (clipped 8)", fontweight="bold")
    ax.set_xlabel("snr_inlier = a * std(x_in) / sigma_in")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.hist(z_abs_lit, bins=50, alpha=0.45, color="#7f7f7f", label="v1 abs (R-B)/sigma")
    ax.hist(z_rel_lit, bins=50, alpha=0.70, color="#e15759", label="v2 rel Δ(R-B)/sigma")
    ax.axvline(float(cfg.color.min_z_col_rel), color="black", linestyle="--", lw=1.8,
               label=f"min z_rel={cfg.color.min_z_col_rel:.1f}")
    ax.axvline(0.0, color="#d62728", linestyle=":", lw=1.4)
    ax.set_title("4. Color SNR: v1 abs vs v2 max(abs, outer-rel d(R-B))", fontweight="bold")
    ax.set_xlabel("z_col (lit R/B bars @640)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ax.scatter(in_frac, ncc_in, c=[r["color"] for r in records], cmap="coolwarm", s=5, alpha=0.32)
    ax.axvline(float(cfg.digit.min_inlier_frac), color="black", linestyle="--", lw=1.4)
    ax.axhline(float(cfg.digit.min_ncc_inlier), color="#d62728", linestyle="--", lw=1.4)
    ax.set_title("5. Inlier Fraction vs Inlier NCC", fontweight="bold")
    ax.set_xlabel("inlier_frac (survives local occlusion)")
    ax.set_ylabel("ncc_inlier")
    ax.grid(alpha=0.25)

    ax = axes[1, 2]
    n_tot = len(records)
    g_fail = sum(1 for r in records if not r["geom_ok"])
    d_fail = sum(1 for r in records if not r["digit_ok"])
    c_fail_rel = sum(1 for r in records if not r["col_ok"])
    c_fail_abs = sum(1 for r in records if r["color"] in (0, 1) and r["z_col_abs"] < 3.0)
    any_fail = sum(1 for r in records if not r["all_ok"])
    labels = ["Geom fail", "Digit fail\n(own-clean v2)", "Color fail\nv1 abs<3.0", "Color fail\nv2 rel<2.5", "ANY fail\n(v2 union)"]
    vals = [g_fail, d_fail, c_fail_abs, c_fail_rel, any_fail]
    clrs = ["#4e79a7", "#f28e2b", "#a0a0a0", "#9467bd", "#2b2b2b"]
    bars = ax.bar(labels, vals, color=clrs, alpha=0.9)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() * 0.5, v + max(vals) * 0.02,
                f"{v}\n({100.0 * v / max(1, n_tot):.1f}%)", ha="center", va="bottom", fontsize=8.3)
    ax.set_ylim(0, max(vals) * 1.25 + 1)
    ax.set_title(f"6. First-Principles v2 Audit — PlanA3b_8000 (n={n_tot})", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("First-Principles Post-Pipeline Visibility Gate v2 (Own Clean Render + Bg-Relative Δ(R-B))",
                 fontsize=13.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


@hydra.main(version_base=None, config_path="../configs/visibility", config_name="first_principles")
def main(cfg: DictConfig) -> None:
    out_dir = Path(cfg.dataset.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "effective_config.yaml").write_text(OmegaConf.to_yaml(cfg))

    exp_root = Path(cfg.dataset.exp_root)
    ds_dir = exp_root / cfg.dataset.ds_name
    img_dir = ds_dir / "images/train"
    lbl_dir = ds_dir / "labels/train"
    meta_items = json.loads((exp_root / "bf3d_work/render_meta.json").read_text())["items"]

    rng = np.random.default_rng(int(cfg.dataset.seed))
    candidates = [it for it in meta_items if (img_dir / f"{cfg.dataset.img_prefix}{it['id']}.jpg").exists()]
    if int(cfg.dataset.max_samples) > 0 and len(candidates) > int(cfg.dataset.max_samples):
        idxs = rng.choice(len(candidates), size=int(cfg.dataset.max_samples), replace=False)
        candidates = [candidates[int(i)] for i in sorted(idxs)]

    print(f"[fp_vis_v2] Auditing {len(candidates)} FINAL images at imgsz={cfg.camera.imgsz}...")
    records: list[dict] = []
    for k, it in enumerate(candidates):
        stem = f"{cfg.dataset.img_prefix}{it['id']}"
        ip = img_dir / f"{stem}.jpg"
        lp = lbl_dir / f"{stem}.txt"
        parsed = parse_first_label_line(lp)
        if parsed is None:
            continue
        col, veh, kp_norm = parsed
        im = cv2.imread(str(ip))
        if im is None:
            continue
        a = it["armors"][0]
        clean_rg = cv2.imread(a["render_rgba"], cv2.IMREAD_UNCHANGED) if a.get("render_rgba") else None
        res = evaluate_armor_visibility(
            img_bgr=im,
            final_kp_norm=kp_norm,
            clean_rgba=clean_rg,
            clean_crop=a.get("crop"),
            clean_kp_norm=a.get("gt_kpts_norm"),
            target_color=col,
            pnp=a.get("pnp"),
            cfg_vis=cfg,
        )
        if res is None:
            continue
        res.update(
            {
                "id": it["id"],
                "img_path": str(ip),
                "kp_norm": kp_norm,
                "color": col,
                "veh": veh,
                "armor_size": str(a.get("armor_size", "small")),
            }
        )
        records.append(res)
        if (k + 1) % 1500 == 0:
            print(f"  progress {k + 1}/{len(candidates)} (kept {len(records)})")

    n = len(records)
    g_fail = sum(1 for r in records if not r["geom_ok"])
    d_fail = sum(1 for r in records if not r["digit_ok"])
    c_fail_rel = sum(1 for r in records if not r["col_ok"])
    c_fail_abs = sum(1 for r in records if r["color"] in (0, 1) and r["z_col_abs"] < 3.0)
    any_fail = sum(1 for r in records if not r["all_ok"])

    by_id = {r["id"]: r for r in records}
    probe_rows = []
    for pid in PROBE_IDS:
        r = by_id.get(pid)
        if r:
            probe_rows.append(
                {
                    "id": pid,
                    "color": r["color"],
                    "veh": r["veh"],
                    "status": r["fail_reason"],
                    "inlier_frac": round(r["inlier_frac"], 3),
                    "ncc_raw": round(r["ncc_raw"], 3),
                    "ncc_inlier": round(r["ncc_inlier"], 3),
                    "fisher_z": round(r["fisher_z"], 2),
                    "snr_inlier": round(r["snr_inlier"], 3),
                    "z_col_abs": round(r["z_col_abs"], 2),
                    "z_col_rel": round(r["z_col_rel"], 2),
                    "z_col_eff": round(r["z_col_eff"], 2),
                    "rb_ref": round(r["rb_ref"], 1),
                    "d_perp_640": round(r["d_perp_640"], 1),
                }
            )

    summary = {
        "n_evaluated": n,
        "geom_fail": g_fail,
        "digit_fail": d_fail,
        "color_fail_v1_abs_lt_3": c_fail_abs,
        "color_fail_v2_rel": c_fail_rel,
        "any_fail": any_fail,
        "any_fail_pct": round(100.0 * any_fail / max(1, n), 2),
        "by_color_fail": {
            str(c): {
                "n": sum(1 for r in records if r["color"] == c),
                "digit_fail": sum(1 for r in records if r["color"] == c and not r["digit_ok"]),
                "color_fail_rel": sum(1 for r in records if r["color"] == c and not r["col_ok"]),
                "color_fail_abs": sum(1 for r in records if r["color"] == c and c in (0, 1) and r["z_col_abs"] < 3.0),
            }
            for c in (0, 1, 2)
        },
        "percentiles": {
            k: {str(p): round(float(np.percentile([r[k] for r in records], p)), 3) for p in (1, 5, 10, 25, 50, 75, 95)}
            for k in ("d_perp_640", "ncc_inlier", "snr_inlier", "inlier_frac", "fisher_z", "z_col_rel", "z_col_abs")
        },
        "probes": probe_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("[fp_vis_v2] Summary counts:", json.dumps({k: summary[k] for k in ("n_evaluated", "geom_fail", "digit_fail", "color_fail_v1_abs_lt_3", "color_fail_v2_rel", "any_fail", "any_fail_pct", "by_color_fail")}, indent=2))
    print("[fp_vis_v2] Probe IDs:")
    for pr in probe_rows:
        print(f"  {pr['id']:13s} c{pr['color']}v{pr['veh']} [{pr['status']:5s}] in={pr['inlier_frac']:.2f} ncc={pr['ncc_inlier']:+.2f} (raw={pr['ncc_raw']:+.2f}) snr={pr['snr_inlier']:.2f} za={pr['z_col_abs']:+5.1f} zr={pr['z_col_rel']:+5.1f} -> ze={pr['z_col_eff']:+5.1f} (ref={pr['rb_ref']:+5.1f})")

    make_hist_figure(records, cfg, out_dir / "fp_visibility_v2_distributions.png")

    cell = int(cfg.viz.cell_px)
    cols = int(cfg.viz.n_cols)

    # Sheet 1: Probe IDs with side-by-side contrast stretch to verify zero false kills & accurate snow drops
    probes_rec = [by_id[pid] for pid in PROBE_IDS if pid in by_id]
    make_contact_sheet(
        probes_rec,
        "v2 Probe Verification (Left=Final, Right=Stretched): green=OK, red=DROP (check fp_146_r2, fp_241, bf_830, fp_1902, bf_5070!)",
        out_dir / "demo_v2_probes_stretched.jpg",
        cell=168,
        cols=3,
        stretch_panel=True,
    )

    # Sheet 2: Color rescue showcase (failed v1 abs<3.0, rescued by v2 bg-relative delta R-B!)
    rescued_col = sorted(
        [r for r in records if r["color"] in (0, 1) and r["z_col_abs"] < 3.0 and r["col_ok"]],
        key=lambda r: r["z_col_eff"] - r["z_col_abs"],
        reverse=True,
    )
    still_bad_col = sorted(
        [r for r in records if r["color"] in (0, 1) and not r["col_ok"]],
        key=lambda r: r["z_col_eff"],
    )
    make_contact_sheet(
        pick_spread(rescued_col[:60], 12) + pick_spread(still_bad_col[:60], 12),
        "Color v2: Row1-2=RESCUED (v1 abs<3.0 but v2 rel>=2.5)  |  Row3-4=STILL DROPPED (low/flipped d(R-B))",
        out_dir / "demo_v2_color_rescued_vs_dropped.jpg",
        cell=cell,
        cols=cols,
    )

    print(f"[fp_vis_v2] Saved plots & contact sheets -> {out_dir}")


if __name__ == "__main__":
    main()
