#!/usr/bin/env python3
"""Generate publication-quality summary plots for:
  13_simreal_gkd_vs_domcov_curves.png:
    - Loss & mAP50(P) curves across PlanA3f / Pretrain / 45tail / DomCov / SimRealMix_GKD
    - Frozen val F1@0.25 comparison (val_763 B3R3, val_763 ALL, val_full ALL)
    - Real-video gray_bench color error rates & jitter summary (conf=0.50)
  14_opensource_and_quant_bench.png:
    - Apples-to-apples val_763 recall by diag@640 bucket (Ours vs open-source P3-P5 models)
    - Clear-floor (CLR >=20 front/mild/side) & overall F1 comparison
    - Real OpenVINO NNCF INT8 PTQ trade-off (C++ latency vs F1@0.25 / F1@0.50)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(rel: str) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader((ROOT / rel).open()))
    return {k.strip(): np.array([float(r[k]) for r in rows]) for k in rows[0].keys()}


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def plot_fig13() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9.0,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
    })

    models = [
        ("PlanA3f_8000", "tmp/zs_3d_eval_plan_a3f_8000/runs/PlanA3f_8000_MuSGD/results.csv", "#1f77b4", 2.0),
        ("Pretrain_8000", "tmp/zs_3d_eval_plan_a3f_8000/runs/PlanA3f_Pretrain_8000_MuSGD/results.csv", "#9467bd", 1.5),
        ("Pretrain_Tuned", "tmp/zs_3d_eval_plan_a3f_8000/runs/PlanA3f_Pretrain_Tuned_8000_MuSGD/results.csv", "#8c564b", 1.5),
        ("45tail_16000", "tmp/zs_3d_eval_plan_a3f_45tail_16000/runs/PlanA3f_45tail_16000_MuSGD/results.csv", "#ff7f0e", 1.6),
        ("DomCov_Pretrain", "tmp/zs_3d_eval_plan_a3f_domcov_8000/runs/PlanA3f_DomCov_Pretrain_8000_MuSGD/results.csv", "#d62728", 2.1),
        ("SimRealMix_GKD", "tmp/zs_3d_eval_simreal_gkd_mix/runs/SimRealMix_GKD_MuSGD/results.csv", "#2ca02c", 2.6),
    ]

    csvs = {name: load_csv(rel) for name, rel, _, _ in models}

    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.8), dpi=150)
    fig.suptitle(
        "SimRealMix_GKD vs Pure-Synth Expansion (DomCov / Pretrain / 45tail): Training Curves & Real Benchmarks",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # (0,0) Pose mAP50
    ax = axes[0, 0]
    for name, _, color, lw in models:
        c = csvs[name]
        ep = c["epoch"]
        y = c["metrics/mAP50(P)"]
        ax.plot(ep, y, color=color, lw=lw, label=name)
        bi = int(np.argmax(y))
        ax.scatter([ep[bi]], [y[bi]], color=color, s=30, zorder=5)
        if name in ("SimRealMix_GKD", "DomCov_Pretrain", "PlanA3f_8000"):
            dx, dy = {"SimRealMix_GKD": (-56, -18), "DomCov_Pretrain": (6, -34), "PlanA3f_8000": (-56, -18)}[name]
            ax.annotate(f"ep{int(ep[bi])}: {y[bi]:.4f}", (ep[bi], y[bi]),
                        xytext=(dx, dy), textcoords="offset points", color=color, fontsize=7.8, fontweight="bold")
    ax.set_title("Validation mAP50(Pose) Trajectory")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP50(P)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower right", ncol=2)

    # (0,1) cls_loss (train dashed vs val solid)
    ax = axes[0, 1]
    for name, _, color, lw in models:
        if name in ("Pretrain_Tuned", "45tail_16000"):
            continue
        c = csvs[name]
        ep = c["epoch"]
        ax.plot(ep, c["val/cls_loss"], color=color, lw=lw, label=f"{name} val")
        ax.plot(ep, c["train/cls_loss"], color=color, lw=lw * 0.75, ls="--", alpha=0.65)
    ax.set_title("cls_loss: Val (solid) vs Train (dashed)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("cls_loss")
    ax.set_ylim(0.25, 1.85)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right")

    # (0,2) color_loss (train dashed vs val solid)
    ax = axes[0, 2]
    for name, _, color, lw in models:
        if name in ("Pretrain_Tuned", "45tail_16000"):
            continue
        c = csvs[name]
        ep = c["epoch"]
        ax.plot(ep, c["val/color_loss"], color=color, lw=lw, label=f"{name} val")
        ax.plot(ep, c["train/color_loss"], color=color, lw=lw * 0.75, ls="--", alpha=0.65)
    ax.set_title("color_loss: Val (solid) vs Train (dashed)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("color_loss")
    ax.set_ylim(0.0, 0.20)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right")

    # (1,0) pose_loss (train dashed vs val solid)
    ax = axes[1, 0]
    for name, _, color, lw in models:
        if name in ("Pretrain_Tuned", "45tail_16000"):
            continue
        c = csvs[name]
        ep = c["epoch"]
        ax.plot(ep, c["val/pose_loss"], color=color, lw=lw, label=f"{name} val")
        ax.plot(ep, c["train/pose_loss"], color=color, lw=lw * 0.75, ls="--", alpha=0.65)
    ax.set_title("pose_loss: Val (solid) vs Train (dashed)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("pose_loss")
    ax.set_ylim(0.1, 1.2)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right")

    # (1,1) Frozen val F1@0.25 comparison
    j_a3f_763 = load_json("tmp/zs_3d_eval_plan_a3f_8000/plan_a3f_8000_763.json")["PlanA3f_8000"]["eval_conf_0.25"]
    j_a3f_full = load_json("tmp/zs_3d_eval_plan_a3f_8000/plan_a3f_8000_full.json")["PlanA3f_8000"]["eval_conf_0.25"]
    j_pre_763 = load_json("tmp/zs_3d_eval_plan_a3f_8000/plan_a3f_pretrain_8000_763.json")
    j_pre_763 = next(iter(j_pre_763.values()))["eval_conf_0.25"]
    j_pre_full = load_json("tmp/zs_3d_eval_plan_a3f_8000/plan_a3f_pretrain_8000_full.json")
    j_pre_full = next(iter(j_pre_full.values()))["eval_conf_0.25"]
    j_dom_763 = load_json("tmp/zs_3d_eval_plan_a3f_domcov_8000/plan_a3f_domcov_8000_763.json")["PlanA3f_DomCov_Pretrain_8000_MuSGD"]["eval_conf_0.25"]
    j_dom_full = load_json("tmp/zs_3d_eval_plan_a3f_domcov_8000/plan_a3f_domcov_8000_full.json")["PlanA3f_DomCov_Pretrain_8000_MuSGD"]["eval_conf_0.25"]
    j_mix_763 = load_json("tmp/zs_3d_eval_simreal_gkd_mix/simreal_gkd_mix_763.json")["SimRealMix_GKD"]["eval_conf_0.25"]
    j_mix_full = load_json("tmp/zs_3d_eval_simreal_gkd_mix/simreal_gkd_mix_full.json")["SimRealMix_GKD"]["eval_conf_0.25"]

    bar_labels = ["PlanA3f_8000", "Pretrain_8000", "DomCov_Pretrain", "SimRealMix_GKD"]
    b3r3_vals = [j_a3f_763["b3r3"]["F1"], j_pre_763["b3r3"]["F1"], j_dom_763["b3r3"]["F1"], j_mix_763["b3r3"]["F1"]]
    all763_vals = [j_a3f_763["all_small"]["F1"], j_pre_763["all_small"]["F1"], j_dom_763["all_small"]["F1"], j_mix_763["all_small"]["F1"]]
    allfull_vals = [j_a3f_full["all_small"]["F1"], j_pre_full["all_small"]["F1"], j_dom_full["all_small"]["F1"], j_mix_full["all_small"]["F1"]]

    ax = axes[1, 1]
    x = np.arange(len(bar_labels))
    w = 0.25
    b1 = ax.bar(x - w, b3r3_vals, w, label="val_763 B3/R3", color="#4e79a7")
    b2 = ax.bar(x, all763_vals, w, label="val_763 ALL", color="#f28e2b")
    b3 = ax.bar(x + w, allfull_vals, w, label="val_full ALL", color="#2ca02c")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels, fontsize=8.2, rotation=10)
    ax.set_ylim(0.45, 0.90)
    ax.set_ylabel("F1 @ conf=0.25")
    ax.set_title("Frozen Validation F1@0.25 (eval_dualpose_full)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left")

    # (1,2) Real-video gray_bench @0.50 color error %
    g4 = load_json("tmp/zs_3d_eval_plan_a3f_45tail_16000/gray_bench_4way_c050.json")
    g3 = load_json("tmp/zs_3d_eval_simreal_gkd_mix/gray_bench_3way_c050.json")
    gv_labels = ["PlanA3f_8000", "Pretrain_8000", "Pretrain_Tuned", "45tail_16000", "DomCov_Pretrain", "SimRealMix_GKD"]
    gv_src = [
        g3["PlanA3f_8000"],
        g4["PlanA3f_Pretrain_8000"],
        g4["PlanA3f_Pretrain_Tuned_8000"],
        g4["PlanA3f_45tail_16000"],
        g3["PlanA3f_DomCov_Pretrain_8000"],
        g3["SimRealMix_GKD_MuSGD"],
    ]
    raw1_e = [d["raw1"]["col_err_pct"] for d in gv_src]
    raw2_e = [d["raw2"]["col_err_pct"] for d in gv_src]
    szu_e = [d["szu_blue"]["col_err_pct"] for d in gv_src]

    ax = axes[1, 2]
    x = np.arange(len(gv_labels))
    w = 0.25
    b1 = ax.bar(x - w, raw1_e, w, label="raw1 gray_off err%", color="#e15759")
    b2 = ax.bar(x, raw2_e, w, label="raw2 gray_off err%", color="#b07aa1")
    b3 = ax.bar(x + w, szu_e, w, label="szu_blue err%", color="#59a14f")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            if h >= 0.3:
                ax.text(rect.get_x() + rect.get_width() / 2, h + 0.3, f"{h:.1f}", ha="center", va="bottom", fontsize=6.6, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(gv_labels, fontsize=7.6, rotation=18, ha="right")
    ax.set_ylim(0, 24.5)
    ax.set_ylabel("Color Error Rate (%) @ conf=0.50")
    ax.set_title("Real-Video gray_bench Color Error (lower=better)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left")
    ax.annotate(
        "SimRealMix_GKD:\nszu_blue 400/400, 0.00%, jit=0.16px!\nraw1/2 err biased to B\n(GKD B:R=3.9:1, G=0)",
        xy=(5 - w, 17.73), xytext=(1.95, 18.8),
        fontsize=7.0, color="#222222",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fffbe6", ec="#d4b106", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#d4b106", lw=0.9),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out = OUT_DIR / "13_simreal_gkd_vs_domcov_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig14() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9.2,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
    })

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=150)
    fig.suptitle(
        "Apples-to-Apples Open-Source Comparison (val_763, kpt-bbox IoU>=0.5) & OpenVINO NNCF INT8 PTQ",
        fontsize=13.0,
        fontweight="bold",
        y=0.99,
    )

    # (0,0) Recall by diag@640 bucket
    buckets = ["<15", "15-20", "20-25", "25-35", "35-65", ">=65"]
    series = [
        ("OURS PlanA3f_8000 (P3-P5, 640)", [9, 51, 76, 78, 88, 89], "#1f77b4", "--", "o"),
        ("OURS SimRealMix_GKD (P3-P5, 640)", [28, 80, 89, 88, 94, 93], "#2ca02c", "-", "s"),
        ("SZU v8n (P3-P5, 480x640)", [28, 71, 86, 88, 96, 99], "#ff7f0e", ":", "^"),
        ("HEBUST C2PSA (P3-P5, 640)", [54, 85, 92, 93, 88, 96], "#9467bd", "-.", "D"),
        ("HEBUST CoordAtt (P3-P5, 576x768)", [62, 86, 94, 94, 92, 95], "#d62728", "-", "v"),
    ]
    ax = axes[0]
    xb = np.arange(len(buckets))
    for label, vals, color, ls, mk in series:
        ax.plot(xb, vals, label=label, color=color, ls=ls, marker=mk, lw=2.0, ms=5.5)
    ax.set_xticks(xb)
    ax.set_xticklabels([f"{b}px" for b in buckets])
    ax.set_ylim(0, 106)
    ax.set_xlabel("Armor Diagonal @ 640 (px)")
    ax.set_ylabel("Recall (%) @ conf=0.25")
    ax.set_title("Small-Target Cliff: Ours vs Open-Source")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower right")

    # (0,1) CLR >=20 (front/mild/side) + overall F1
    ax = axes[1]
    names = ["PlanA3f\n8000", "SimRealMix\nGKD", "SZU v8n\n480x640", "HEBUST\nC2PSA 640", "HEBUST\n576x768"]
    clr_f = [100, 100, 91, 98, 97]
    clr_m = [100, 100, 93, 100, 100]
    clr_s = [80, 93, 87, 87, 93]
    f1_pct = [62.8, 71.2, 72.7, 79.3, 82.2]
    x = np.arange(len(names))
    w = 0.2
    ax.bar(x - 1.5 * w, clr_f, w, label="CLR>=20 Front", color="#4e79a7")
    ax.bar(x - 0.5 * w, clr_m, w, label="CLR>=20 Mild", color="#76b7b2")
    ax.bar(x + 0.5 * w, clr_s, w, label="CLR>=20 Side", color="#e15759")
    ax.bar(x + 1.5 * w, f1_pct, w, label="Overall F1×100", color="#f28e2b")
    for xi, (fv, sv, f1v) in enumerate(zip(clr_f, clr_s, f1_pct)):
        ax.text(xi + 0.5 * w, sv + 1.2, f"{sv}", ha="center", fontsize=6.6, color="#a02a2c", fontweight="bold")
        ax.text(xi + 1.5 * w, f1v + 1.2, f"{f1v:.1f}", ha="center", fontsize=6.6, color="#9e5a11", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.0)
    ax.set_ylim(50, 112)
    ax.set_ylabel("Percent (%)")
    ax.set_title("Clear-Floor Bottom Line (CLR>=20) & F1")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left", ncol=2)

    # (0,2) OpenVINO NNCF INT8 PTQ trade-off (from tmp/int8_ptq_bench/summary.json)
    ptq = {d["label"]: d for d in load_json("tmp/int8_ptq_bench/summary.json")}
    # C++ wall-clock latency from docs/log.md (120 frames, CPU/sync) where recorded; else json ms
    pts = [
        ("legacy FP16", 26.42, ptq["legacy_fp16"]["all25"]["F1"], ptq["legacy_fp16"]["all50"]["F1"], "#7f7f7f", "o"),
        ("legacy INT8 PERF", 9.09, ptq["legacy_int8_perf"]["all25"]["F1"], ptq["legacy_int8_perf"]["all50"]["F1"], "#d62728", "x"),
        ("legacy INT8 MIXED", 9.40, ptq["legacy_int8_mixed"]["all25"]["F1"], ptq["legacy_int8_mixed"]["all50"]["F1"], "#ff7f0e", "x"),
        ("raw12_sig FP16", 25.95, ptq["raw12_sig_fp16"]["all25"]["F1"], ptq["raw12_sig_fp16"]["all50"]["F1"], "#1f77b4", "o"),
        ("raw12_sig INT8 MIXED", 8.29, ptq["raw12_sig_int8_mixed"]["all25"]["F1"], ptq["raw12_sig_int8_mixed"]["all50"]["F1"], "#2ca02c", "*"),
        ("raw12_sig INT8 PERF", 8.95, ptq["raw12_sig_int8_perf"]["all25"]["F1"], ptq["raw12_sig_int8_perf"]["all50"]["F1"], "#9467bd", "^"),
    ]
    ax = axes[2]
    for label, ms, f25, f50, color, mk in pts:
        sz = 180 if mk == "*" else 65
        ax.scatter([ms], [f25], color=color, marker=mk, s=sz, zorder=5, label=f"{label} ({ms:.2f}ms)")
        dx, dy = {
            "legacy FP16": (-55, -14),
            "legacy INT8 PERF": (6, -12),
            "legacy INT8 MIXED": (6, 4),
            "raw12_sig FP16": (-70, 6),
            "raw12_sig INT8 MIXED": (6, 6),
            "raw12_sig INT8 PERF": (6, -4),
        }[label]
        ax.annotate(f"{f25:.4f}", (ms, f25), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.0, color=color, fontweight="bold")
    ax.set_xlabel("C++ CPU/sync Mean Latency (ms, lower=better)")
    ax.set_ylabel("val_763 ALL@0.25 F1 (higher=better)")
    ax.set_title("NNCF INT8 PTQ: 3.19× Speedup, -0.0048 F1")
    ax.set_xlim(6.5, 29.0)
    ax.set_ylim(0.555, 0.625)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=6.9, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "14_opensource_and_quant_bench.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_fig13()
    plot_fig14()
