#!/usr/bin/env python3
"""纯旋转/透视不变量检查: 有向面积 (area2 < 0 为逆时针 CCW, > 0 为顺时针 CW) + 起点检查。"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import synth_3d_backfill as s3d


def signed_area2(kpts: np.ndarray) -> float:
    return float(sum(kpts[i, 0] * kpts[(i + 1) % 4, 1] - kpts[(i + 1) % 4, 0] * kpts[i, 1] for i in range(4)))


def main() -> None:
    vi = Path("tmp/zs_3d_eval/ds_pure_synth_1000/images/val")
    vl = Path("tmp/zs_3d_eval/ds_pure_synth_1000/labels/val")
    for label, clean_only in [("CLEAN_763_VAL", True), ("LEGACY_1000_VAL", False)]:
        all_w = Counter()
        b3_w = Counter()
        by_diag = defaultdict(Counter)
        for img_p in sorted(vi.glob("*.jpg")):
            if clean_only and s3d.is_skip_frame_id(img_p.stem):
                continue
            lp = vl / f"{img_p.stem}.txt"
            im = cv2.imread(str(img_p))
            vh, vw = im.shape[:2]
            for line in lp.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) < 18:
                    continue
                veh = int(parts[1])
                if clean_only and veh == 1:
                    continue
                k_px = np.array(
                    [
                        [float(parts[6]) * vw, float(parts[7]) * vh],
                        [float(parts[9]) * vw, float(parts[10]) * vh],
                        [float(parts[12]) * vw, float(parts[13]) * vh],
                        [float(parts[15]) * vw, float(parts[16]) * vh],
                    ],
                    dtype=np.float64,
                )
                if clean_only and s3d.armor_aspect_ratio(k_px) > 3.0:
                    continue
                a2 = signed_area2(k_px)
                wtag = "CCW(OK_winding)" if a2 < 0 else "CW(IMPOSSIBLE_FOR_LT-LB-RB-RT)"
                all_w[wtag] += 1
                if veh == 3:
                    b3_w[wtag] += 1
                    diag = float(np.linalg.norm(k_px[2] - k_px[0]))
                    db = "<35" if diag < 35 else ("35-65" if diag < 65 else ("65-110" if diag < 110 else ">110"))
                    by_diag[db]["CCW" if a2 < 0 else "CW"] += 1
        print(f"=== {label} ===")
        tot = sum(all_w.values())
        print(f"All (n={tot}): {dict(all_w)} | CW%={all_w['CW(IMPOSSIBLE_FOR_LT-LB-RB-RT)']/tot*100:.1f}%")
        tot3 = sum(b3_w.values())
        print(f"B3/R3 (n={tot3}): {dict(b3_w)} | CW%={b3_w['CW(IMPOSSIBLE_FOR_LT-LB-RB-RT)']/tot3*100:.1f}%")
        for db in ("<35", "35-65", "65-110", ">110"):
            d = by_diag[db]
            print(f"  {db:8s}: CCW={d['CCW']:3d}, CW={d['CW']:3d} (CW%={d['CW']/max(1,d['CCW']+d['CW'])*100:.1f}%)")
        print()


if __name__ == "__main__":
    main()
