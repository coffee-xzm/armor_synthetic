#!/usr/bin/env python3
"""Plot PlanA3f_8000 (noise) vs PlanA3f_NoNoise_8000 (Layer 3 noise=0) ablation summary."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_FIG = ROOT / "results/figures/12_plan_a3f_no_noise_ablation.png"


def load_csv(rel: str) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader((ROOT / rel).open()))
    return {k.strip(): np.array([float(r[k]) for r in rows]) for k in rows[0].keys()}


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def parse_pct(s: str) -> float:
    m = re.search(r"\(([\d.]+)%\)", s)
    return float(m.group(1)) if m else 0.0


def main() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
    })

    c_a3f = "#1f77b4"
    c_non = "#d62728"

    csv_a3f = load_csv("tmp/zs_3d_eval_plan_a3f_8000/runs/PlanA3f_8000_MuSGD/results.csv")
    csv_non = load_csv("tmp/zs_3d_eval_plan_a3f_no_noise_8000/runs/PlanA3f_NoNoise_8000_MuSGD/results.csv")

    j_a3f_763 = load_json("tmp/zs_3d_eval_plan_a3f_8000/plan_a3f_8000_763.json")["PlanA3f_8000"]
    j_non_763 = load_json("tmp/zs_3d_eval_plan_a3f_no_noise_8000/plan_a3f_no_noise_763.json")["PlanA3f_NoNoise_8000"]
    j_a3f_full = load_json("tmp/zs_3d_eval_plan_a3f_8000/plan_a3f_8000_full.json")["PlanA3f_8000"]
    j_non_full = load_json("tmp/zs_3d_eval_plan_a3f_no_noise_8000/plan_a3f_no_noise_full.json")["PlanA3f_NoNoise_8000"]

    gv_a3f = load_json("tmp/zs_3d_eval_plan_a3f_8000/gray_bench_3way.json")["PlanA3f_8000"]
    gv_non = load_json("tmp/zs_3d_eval_plan_a3f_no_noise_8000/gray_bench_no_noise.json")["PlanA3f_NoNoise_8000"]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), dpi=150)
    fig.suptitle(
        "PlanA3f_8000 Single-Variable Ablation: Layer 3 Sensor Noise Floor (With Noise vs NoNoise)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    ep = csv_a3f["epoch"]

    # (0,0) Box mAP50 curve
    ax = axes[0, 0]
    ax.plot(ep, csv_a3f["metrics/mAP50(B)"], color=c_a3f, lw=2.0, label="PlanA3f_8000 (noise)")
    ax.plot(ep, csv_non["metrics/mAP50(B)"], color=c_non, lw=2.0, label="NoNoise_8000 (noise=0)")
    bi_a = int(np.argmax(csv_a3f["metrics/mAP50(B)"]))
    bi_n = int(np.argmax(csv_non["metrics/mAP50(B)"]))
    ax.scatter([ep[bi_a]], [csv_a3f["metrics/mAP50(B)"][bi_a]], color=c_a3f, s=42, zorder=5)
    ax.scatter([ep[bi_n]], [csv_non["metrics/mAP50(B)"][bi_n]], color=c_non, s=42, zorder=5)
    ax.annotate(
        f"ep{int(ep[bi_a])}: {csv_a3f['metrics/mAP50(B)'][bi_a]:.4f}",
        (ep[bi_a], csv_a3f["metrics/mAP50(B)"][bi_a]),
        xytext=(-68, 12), textcoords="offset points", color=c_a3f, fontsize=8.3, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=c_a3f, lw=0.9),
    )
    ax.annotate(
        f"ep{int(ep[bi_n])}: {csv_non['metrics/mAP50(B)'][bi_n]:.4f}",
        (ep[bi_n], csv_non["metrics/mAP50(B)"][bi_n]),
        xytext=(-38, -78), textcoords="offset points", color=c_non, fontsize=8.3, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=c_non, lw=0.9),
    )
    ax.axvline(54, color=c_non, ls=":", lw=1.0, alpha=0.55)
    ax.set_title("Clean Val Box mAP50 (ds_clean_val_763)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP50(B)")
    ax.set_ylim(0.0, 0.59)
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8.5, loc="lower right")

    # (0,1) cls_loss train vs val
    ax = axes[0, 1]
    ax.plot(ep, csv_a3f["val/cls_loss"], color=c_a3f, lw=2.0, label="A3f val/cls_loss")
    ax.plot(ep, csv_non["val/cls_loss"], color=c_non, lw=2.0, label="NoNoise val/cls_loss")
    ax.plot(ep, csv_a3f["train/cls_loss"], color=c_a3f, lw=1.4, ls="--", alpha=0.8, label="A3f train/cls_loss")
    ax.plot(ep, csv_non["train/cls_loss"], color=c_non, lw=1.4, ls="--", alpha=0.8, label="NoNoise train/cls_loss")
    ax.annotate(
        f"ep80 val={csv_non['val/cls_loss'][-1]:.3f}\n(+{csv_non['val/cls_loss'][-1]-csv_a3f['val/cls_loss'][-1]:.3f})",
        (80, csv_non["val/cls_loss"][-1]),
        xytext=(-68, 12), textcoords="offset points", color=c_non, fontsize=8.3, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=c_non, lw=0.9),
    )
    ax.set_title("cls_loss: Same Train Fit, Worse Late Val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_ylim(0.35, 2.35)
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8.2, loc="upper right")

    # (0,2) val/pose_loss & val/color_loss (twin axis)
    ax = axes[0, 2]
    l1 = ax.plot(ep, csv_a3f["val/pose_loss"], color=c_a3f, lw=1.9, label="A3f val/pose")
    l2 = ax.plot(ep, csv_non["val/pose_loss"], color=c_non, lw=1.9, label="NoNoise val/pose")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("val/pose_loss")
    ax.set_ylim(0.55, 1.80)
    ax.grid(True, alpha=0.28)
    ax2 = ax.twinx()
    l3 = ax2.plot(ep, csv_a3f["val/color_loss"], color=c_a3f, lw=1.4, ls="-.", alpha=0.85, label="A3f val/color (R)")
    l4 = ax2.plot(ep, csv_non["val/color_loss"], color=c_non, lw=1.4, ls="-.", alpha=0.85, label="NoNoise val/color (R)")
    ax2.set_ylabel("val/color_loss")
    ax2.set_ylim(0.0, 0.55)
    ax.set_title("val/pose_loss vs val/color_loss")
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8.0, loc="upper right")

    # (1,0) Validation F1 summary bars
    ax = axes[1, 0]
    labels = ["763 B3/R3\n@0.25", "763 ALL\n@0.25", "full B3/R3\n@0.25", "full ALL\n@0.25", "full B3/R3\n@0.50"]
    v_a = [
        j_a3f_763["eval_conf_0.25"]["b3r3"]["F1"],
        j_a3f_763["eval_conf_0.25"]["all_small"]["F1"],
        j_a3f_full["eval_conf_0.25"]["b3r3"]["F1"],
        j_a3f_full["eval_conf_0.25"]["all_small"]["F1"],
        j_a3f_full["eval_conf_0.50"]["b3r3"]["F1"],
    ]
    v_n = [
        j_non_763["eval_conf_0.25"]["b3r3"]["F1"],
        j_non_763["eval_conf_0.25"]["all_small"]["F1"],
        j_non_full["eval_conf_0.25"]["b3r3"]["F1"],
        j_non_full["eval_conf_0.25"]["all_small"]["F1"],
        j_non_full["eval_conf_0.50"]["b3r3"]["F1"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, v_a, width=w, color=c_a3f, label="PlanA3f_8000")
    b2 = ax.bar(x + w / 2, v_n, width=w, color=c_non, label="NoNoise_8000")
    for i, (va, vn) in enumerate(zip(v_a, v_n)):
        ax.text(x[i] - w / 2, va + 0.008, f"{va:.3f}", ha="center", va="bottom", fontsize=7.6, color=c_a3f, fontweight="bold")
        ax.text(x[i] + w / 2, vn + 0.008, f"{vn:.3f}", ha="center", va="bottom", fontsize=7.6, color=c_non, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylim(0.45, 0.72)
    ax.set_ylabel("F1 Score")
    ax.set_title("Frozen Clean-Val F1 Comparison")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=8.3, loc="upper right")

    # (1,1) 763 Recall breakdown by armor diagonal scale & class
    ax = axes[1, 1]
    diag_keys = ["<35", "35-65", "65-110", ">110"]
    cls_keys = ["2", "3", "4", "5"]
    xlabels = ["<35px", "35-65px", "65-110px", ">110px", "cls 2", "cls 3", "cls 4", "cls 5"]
    ra = [parse_pct(j_a3f_763["eval_conf_0.25"]["b3r3"]["recall_by_diag"][k]) for k in diag_keys] + [
        parse_pct(j_a3f_763["eval_conf_0.25"]["all_small"]["per_class_recall"][k]) for k in cls_keys
    ]
    rn = [parse_pct(j_non_763["eval_conf_0.25"]["b3r3"]["recall_by_diag"][k]) for k in diag_keys] + [
        parse_pct(j_non_763["eval_conf_0.25"]["all_small"]["per_class_recall"][k]) for k in cls_keys
    ]
    x = np.arange(len(xlabels))
    ax.bar(x - w / 2, ra, width=w, color=c_a3f, label="PlanA3f_8000")
    ax.bar(x + w / 2, rn, width=w, color=c_non, label="NoNoise_8000")
    for i, (va, vn) in enumerate(zip(ra, rn)):
        diff = vn - va
        top = max(va, vn)
        ax.text(x[i], top + 1.5, f"{diff:+.1f}%", ha="center", va="bottom", fontsize=7.2,
                color=c_non if diff < 0 else c_a3f, fontweight="bold")
    ax.axvline(3.5, color="#555555", ls="--", lw=1.0, alpha=0.6)
    ax.text(1.5, 88.5, "B3/R3 diag", ha="center", fontsize=8.2, color="#444444", fontweight="bold")
    ax.text(5.5, 88.5, "ALL class", ha="center", fontsize=8.2, color="#444444", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.0, rotation=15)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Recall (%)")
    ax.set_title("763 @0.25 Recall Drop (Mid-Range & All Classes)")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=8.2, loc="upper center", ncol=2, frameon=True)

    # (1,2) Real-video color error & flip rate (conf=0.50)
    ax = axes[1, 2]
    vlabels = ["raw1\ncol_err", "raw1\ncol_flip", "raw2\ncol_err", "raw2\ncol_flip", "szu_blue\ncol_err"]
    va_v = [
        gv_a3f["raw1"]["col_err_pct"],
        gv_a3f["raw1"]["col_flip_pct"],
        gv_a3f["raw2"]["col_err_pct"],
        gv_a3f["raw2"]["col_flip_pct"],
        gv_a3f["szu_blue"]["col_err_pct"],
    ]
    vn_v = [
        gv_non["raw1"]["col_err_pct"],
        gv_non["raw1"]["col_flip_pct"],
        gv_non["raw2"]["col_err_pct"],
        gv_non["raw2"]["col_flip_pct"],
        gv_non["szu_blue"]["col_err_pct"],
    ]
    x = np.arange(len(vlabels))
    ax.bar(x - w / 2, va_v, width=w, color=c_a3f, label="PlanA3f_8000")
    ax.bar(x + w / 2, vn_v, width=w, color=c_non, label="NoNoise_8000")
    for i, (va, vn) in enumerate(zip(va_v, vn_v)):
        ax.text(x[i] - w / 2, va + 0.3, f"{va:.2f}%", ha="center", va="bottom", fontsize=7.3, color=c_a3f, fontweight="bold")
        ax.text(x[i] + w / 2, vn + 0.3, f"{vn:.2f}%", ha="center", va="bottom", fontsize=7.3, color=c_non, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(vlabels, fontsize=8.4)
    ax.set_ylim(0, 15.8)
    ax.set_ylabel("Error / Flip Rate (%)")
    ax.set_title("Real-Video Color Stability (conf=0.50, Lower Better)")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=8.2, loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=150)
    print(f"Saved {OUT_FIG} ({OUT_FIG.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
