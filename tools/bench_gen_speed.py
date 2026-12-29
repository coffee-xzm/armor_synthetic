#!/usr/bin/env python3
"""数据生成管线速度基准脚本（供本地与 CI 回归检查使用）。

默认基准仅覆盖 CPU 合成阶段（solve_armor_pnp、estimate_optical_seeds、composite_single_frame）；
在具备 GPU 与 Blender 环境的机器上可追加 --with-blender 测量端到端渲染吞吐。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import synth_3d_backfill as s3d  # noqa: E402


def make_synthetic_inputs(w: int = 1280, h: int = 720, crop_w: int = 160, crop_h: int = 120):
    rng = np.random.default_rng(42)
    bg = rng.integers(15, 90, size=(h, w, 3), dtype=np.uint8)
    fg = np.zeros((crop_h, crop_w, 4), dtype=np.uint8)
    fg[20:100, 30:44, :3] = (20, 40, 255)
    fg[20:100, 116:130, :3] = (20, 40, 255)
    fg[25:95, 55:105, :3] = (230, 230, 230)
    fg[18:102, 26:134, 3] = 255
    kpts_px = np.array(
        [[540.0, 310.0], [540.0, 390.0], [660.0, 390.0], [660.0, 310.0]],
        dtype=np.float64,
    )
    crop = {"x": 510, "y": 290, "w": crop_w, "h": crop_h}
    sample_stats = {"mean": np.array([25.0, 28.0, 30.0]), "var": np.array([16.0, 18.0, 20.0])}
    return bg, fg, kpts_px, crop, sample_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark synthetic armor generation pipeline speed")
    parser.add_argument("--iters", type=int, default=200, help="CPU benchmark iterations")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup iterations")
    parser.add_argument("--max-comp-ms", type=float, default=0.0, help="Optional fail threshold for composite ms/armor (>0 enables)")
    parser.add_argument("--max-pnp-ms", type=float, default=0.0, help="Optional fail threshold for PnP+optical ms/armor (>0 enables)")
    parser.add_argument("--out", type=Path, default=ROOT / "tmp" / "gen_speed_bench.json", help="JSON output path")
    args = parser.parse_args()

    bg, fg, kpts_px, crop, sample_stats = make_synthetic_inputs()
    h, w = bg.shape[:2]
    rng = np.random.default_rng(123)

    # 预热
    for _ in range(args.warmup):
        s3d.solve_armor_pnp(kpts_px, w, h)
        optical = s3d.estimate_optical_seeds(bg, kpts_px, sample_stats)
        s3d.composite_single_frame(bg, fg, optical, 0, rng, degrade_v3b=True, crop=crop)

    t0 = time.perf_counter()
    optical_last = None
    for _ in range(args.iters):
        s3d.solve_armor_pnp(kpts_px, w, h)
        optical_last = s3d.estimate_optical_seeds(bg, kpts_px, sample_stats)
    pnp_ms = (time.perf_counter() - t0) * 1000.0 / args.iters

    t1 = time.perf_counter()
    for _ in range(args.iters):
        s3d.composite_single_frame(bg, fg, optical_last, 0, rng, degrade_v3b=True, crop=crop)
    comp_roi_ms = (time.perf_counter() - t1) * 1000.0 / args.iters

    fg_full = np.zeros((h, w, 4), dtype=np.uint8)
    fg_full[290:290 + fg.shape[0], 510:510 + fg.shape[1]] = fg
    full_iters = max(10, args.iters // 5)
    t2 = time.perf_counter()
    for _ in range(full_iters):
        s3d.composite_single_frame(bg, fg_full, optical_last, 0, rng, degrade_v3b=True, crop=None)
    comp_full_ms = (time.perf_counter() - t2) * 1000.0 / full_iters

    report = {
        "iters": args.iters,
        "resolution": f"{w}x{h}",
        "pnp_and_optical_ms_per_armor": round(pnp_ms, 3),
        "composite_roi_v3b_ms_per_armor": round(comp_roi_ms, 3),
        "composite_full_v3b_ms_per_armor": round(comp_full_ms, 3),
        "composite_roi_armors_per_sec": round(1000.0 / max(comp_roi_ms, 1e-6), 1),
        "roi_speedup_vs_full": round(comp_full_ms / max(comp_roi_ms, 1e-6), 2),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    if args.max_pnp_ms > 0 and pnp_ms > args.max_pnp_ms:
        raise RuntimeError(f"PnP+optical regression: {pnp_ms:.3f} ms > {args.max_pnp_ms:.3f} ms")
    if args.max_comp_ms > 0 and comp_roi_ms > args.max_comp_ms:
        raise RuntimeError(f"Composite ROI regression: {comp_roi_ms:.3f} ms > {args.max_comp_ms:.3f} ms")


if __name__ == "__main__":
    main()
