#!/usr/bin/env python3
"""绘制 PureSynth v3b scaling (2k vs 4k vs 8k) 对比曲线并输出最佳轮次统计。"""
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


def summarize(name: str, data: dict[str, list[float]]) -> None:
    pose95 = data["metrics/mAP50-95(P)"]
    best_i = max(range(len(pose95)), key=lambda i: pose95[i])
    print(
        f"{name}: epochs={len(pose95)} best_ep={int(data['epoch'][best_i])} "
        f"box50={data['metrics/mAP50(B)'][best_i]:.4f} "
        f"box50-95={data['metrics/mAP50-95(B)'][best_i]:.4f} "
        f"pose50={data['metrics/mAP50(P)'][best_i]:.4f} "
        f"pose50-95={pose95[best_i]:.4f} "
        f"val_box={data['val/box_loss'][best_i]:.3f} "
        f"val_pose={data['val/pose_loss'][best_i]:.3f} "
        f"val_cls={data['val/cls_loss'][best_i]:.3f} "
        f"| ep100 tr_box={data['train/box_loss'][-1]:.3f} "
        f"tr_pose={data['train/pose_loss'][-1]:.3f} "
        f"tr_cls={data['train/cls_loss'][-1]:.3f}"
    )


def main() -> None:
    runs = [
        ("v3b_2000 (2000A)", Path("tmp/zs_3d_eval_v3b/PureSynth_v3b_2000_MuSGD_results.csv"), "#1f77b4"),
        ("v3b_4000 (1759A+2241B)", Path("tmp/zs_3d_eval_v3b_4000/PureSynth_v3b_4000_MuSGD_results.csv"), "#d62728"),
        (
            "v3b_8000 (3518A+4482B)",
            Path("tmp/zs_3d_eval_v3b_8000/runs/PureSynth_v3b_8000_MuSGD/results.csv"),
            "#2ca02c",
        ),
    ]
    loaded = []
    for label, p, color in runs:
        if not p.exists():
            print(f"[skip] missing {p}")
            continue
        d = load_csv(p)
        summarize(label, d)
        loaded.append((label, d, color))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)
    panels = [
        ("metrics/mAP50(B)", "Clean Val Box mAP50", None),
        ("metrics/mAP50-95(P)", "Clean Val Pose mAP50-95", None),
        ("val/cls_loss", "Clean Val cls_loss (ep10+ range)", (0.85, 2.2)),
        ("val/pose_loss", "Clean Val pose_loss (ep10+ range)", (2.9, 3.8)),
    ]
    for ax, (key, title, ylim) in zip(axes.flat, panels):
        for label, d, color in loaded:
            ax.plot(d["epoch"], d[key], label=label, color=color, linewidth=1.8)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    fig.suptitle("PureSynth v3b Scaling Curves (Clean 763-img Small-Armor No-#1 Val, MuSGD)", fontsize=13)
    fig.tight_layout()
    out_path = Path("docs/assets/scaling_curves_v3b.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
