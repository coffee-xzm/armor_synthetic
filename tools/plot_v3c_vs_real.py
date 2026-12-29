#!/usr/bin/env python3
"""Compare training/validation loss and mAP curves: PureSynth v3b/v3c vs Real_Oracle_All_MuSGD."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_csv(path: Path) -> dict[str, list[float]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    out: dict[str, list[float]] = {}
    for k in rows[0]:
        ks = k.strip()
        vals: list[float] = []
        for r in rows:
            v = r[k].strip()
            vals.append(float(v) if v else float("nan"))
        out[ks] = vals
    return out


def main() -> None:
    runs = [
        (
            "Real_Oracle_All (val: legacy 1000, uncanon)",
            Path("tmp/zs_3d_eval_real/runs/Real_Oracle_All_MuSGD/results.csv"),
            "#1f77b4",
            "-",
            2.0,
        ),
        (
            "PureSynth v3b_4000 (val: 763, uncanon)",
            Path("tmp/zs_3d_eval_v3b_4000/runs/PureSynth_v3b_4000_MuSGD/results.csv"),
            "#ff7f0e",
            "--",
            1.6,
        ),
        (
            "PureSynth v3b_8000 (val: 763, uncanon)",
            Path("tmp/zs_3d_eval_v3b_8000/runs/PureSynth_v3b_8000_MuSGD/results.csv"),
            "#2ca02c",
            "--",
            1.6,
        ),
        (
            "PureSynth v3c_4000 (val: clean 760, canon)",
            Path("tmp/zs_3d_eval_v3c_4000/runs/PureSynth_v3c_4000_MuSGD/results.csv"),
            "#d62728",
            "-",
            2.2,
        ),
    ]

    loaded = []
    for label, p, color, ls, lw in runs:
        if not p.exists():
            print(f"[skip] missing {p}")
            continue
        d = load_csv(p)
        bi = max(range(len(d["metrics/mAP50-95(B)"])), key=lambda i: d["metrics/mAP50-95(B)"][i])
        print(
            f"{label}: best_box95_ep={int(d['epoch'][bi])} "
            f"box50={d['metrics/mAP50(B)'][bi]:.4f} box95={d['metrics/mAP50-95(B)'][bi]:.4f} "
            f"pose50={d['metrics/mAP50(P)'][bi]:.4f} pose95={d['metrics/mAP50-95(P)'][bi]:.4f} "
            f"val_box={d['val/box_loss'][bi]:.3f} val_pose={d['val/pose_loss'][bi]:.3f} "
            f"val_cls={d['val/cls_loss'][bi]:.3f} val_col={d['val/color_loss'][bi]:.3f} "
            f"| ep100 tr_box={d['train/box_loss'][-1]:.3f} tr_pose={d['train/pose_loss'][-1]:.3f} "
            f"tr_cls={d['train/cls_loss'][-1]:.3f} tr_col={d['train/color_loss'][-1]:.3f}"
        )
        loaded.append((label, d, color, ls, lw))

    fig, axes = plt.subplots(2, 4, figsize=(18, 8.2), dpi=150)
    panels = [
        ("train/box_loss", "Train box_loss", (0.3, 2.2)),
        ("train/pose_loss", "Train pose_loss", (0.0, 2.2)),
        ("train/cls_loss", "Train cls_loss", (0.2, 2.5)),
        ("train/color_loss", "Train color_loss", (0.0, 0.25)),
        ("val/box_loss", "Val box_loss", (1.0, 2.5)),
        ("val/pose_loss", "Val pose_loss (note: canon vs uncanon)", (0.2, 4.2)),
        ("val/cls_loss", "Val cls_loss", (0.4, 2.4)),
        ("metrics/mAP50-95(B)", "Val Box mAP50-95", (0.0, 0.50)),
    ]

    for ax, (key, title, ylim) in zip(axes.flat, panels):
        for label, d, color, ls, lw in loaded:
            ax.plot(d["epoch"], d[key], label=label, color=color, linestyle=ls, linewidth=lw, alpha=0.92)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=9)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=9.5, frameon=True, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(
        "Loss & mAP Curves: PureSynth v3b/v3c vs Real_Oracle_All_MuSGD (100 ep, MuSGD, imgsz=640)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.008,
        "Note: Real_Oracle_All validated on legacy 1000-img val (uncanonicalized) & v3b validated on 763-img val (uncanonicalized), "
        "so their val/pose_loss (~3.0) is inflated by CW/CCW corner flips; v3c_4000 validated on canonicalized clean 760-img val.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.90])
    out_path = Path("docs/assets/curves_v3c_vs_real.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
