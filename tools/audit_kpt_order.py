#!/usr/bin/env python3
"""精确拓扑检查 XJTLU 2023 与 clean_val 的 4 角点顺序（避免大倾角被质心象限误判）。"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import synth_3d_backfill as s3d


def topo_order(kpts: np.ndarray) -> str:
    """用有向面积 + 两条相对边方向判断 4 角点拓扑顺序。

    标准 armor-ulm 顺序为 [lt, lb, rb, rt] (图像系 x右y下 为逆时针, area2 < 0):
      - edge 0->1 (lt->lb): 向下的左灯条 (dy > 0)
      - edge 2->3 (rb->rt): 向上的右灯条 (dy < 0)
      - p0,p1 整体在 p2,p3 左侧
    """
    p0, p1, p2, p3 = kpts
    # 判断自交 (蝴蝶结形)
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    area2 = sum(kpts[i, 0] * kpts[(i + 1) % 4, 1] - kpts[(i + 1) % 4, 0] * kpts[i, 1] for i in range(4))
    # 检查对角线或边自交: 凸四边形的 4 个叉积符号应全部一致
    cs = [cross(kpts[i], kpts[(i + 1) % 4], kpts[(i + 2) % 4]) for i in range(4)]
    if not (all(c > 0 for c in cs) or all(c < 0 for c in cs)):
        return "SELF_INTERSECT_OR_CONCAVE"

    # 边 0->1 与边 1->2 哪组更像“竖直灯条”? 用相邻边长度比与 |dy|/|dx| 辅助判断
    d01 = p1 - p0
    d12 = p2 - p1
    d23 = p3 - p2
    d30 = p0 - p3
    # 图像系: area2 < 0 表示逆时针 (CCW), area2 > 0 表示顺时针 (CW)
    is_ccw = area2 < 0

    # 用几何均值确定左右两组 (p0,p1) vs (p2,p3) 还是 (p0,p3) vs (p1,p2)
    e01_vert = (abs(d01[1]) + abs(d23[1])) > (abs(d12[1]) + abs(d30[1]))
    if e01_vert:
        # 灯条是 (0,1) 和 (2,3)
        left_01 = (p0[0] + p1[0]) < (p2[0] + p3[0])
        down_01 = p1[1] > p0[1]
        if left_01 and down_01:
            return "OK_LT-LB-RB-RT(CCW)" if is_ccw else "WEIRD_CCW_MISMATCH"
        if left_01 and not down_01:
            return "BAD_LB-LT-RT-RB(CW)"
        if not left_01 and down_01:
            return "BAD_RT-RB-LB-LT(CW)"
        return "BAD_RB-RT-LT-LB(CCW_180)"
    else:
        # 灯条是 (0,3) 和 (1,2) —— 说明 0->1 是横边 (顺时针或起点错)!
        left_03 = (p0[0] + p3[0]) < (p1[0] + p2[0])
        down_03 = p3[1] > p0[1]
        if left_03 and down_03:
            return "BAD_LT-RT-RB-LB(CW)"
        if left_03 and not down_03:
            return "BAD_LB-RB-RT-LT(CCW)"
        if not left_03 and down_03:
            return "BAD_RT-LT-LB-RB(CCW)"
        return "BAD_RB-LB-LT-RT(CW)"


def audit_dir(img_dir: Path, lbl_dir: Path, clean_only: bool) -> None:
    cnt_all = Counter()
    cnt_b3 = Counter()
    by_b3_diag = defaultdict(Counter)
    for img_p in sorted(img_dir.glob("*.jpg")):
        if clean_only and s3d.is_skip_frame_id(img_p.stem):
            continue
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        vh, vw = im.shape[:2]
        for line in lbl_p.read_text().splitlines():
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
            tag = topo_order(k_px)
            cnt_all[tag] += 1
            if veh == 3:
                cnt_b3[tag] += 1
                diag = float(np.linalg.norm(k_px[2] - k_px[0]))
                db = "<35" if diag < 35 else ("35-65" if diag < 65 else ("65-110" if diag < 110 else ">110"))
                by_b3_diag[db]["OK" if tag == "OK_LT-LB-RB-RT(CCW)" else "BAD"] += 1

    name = "CLEAN_763_VAL" if clean_only else "LEGACY_1000_VAL"
    tot = sum(cnt_all.values())
    ok = cnt_all["OK_LT-LB-RB-RT(CCW)"]
    print(f"=== {name} ===")
    print(f"All (n={tot}): OK={ok} ({ok/tot*100:.1f}%), BAD={tot-ok} ({(tot-ok)/tot*100:.1f}%)")
    for k, v in cnt_all.most_common():
        print(f"  {k:28s}: {v}")
    tot3 = sum(cnt_b3.values())
    ok3 = cnt_b3["OK_LT-LB-RB-RT(CCW)"]
    print(f"veh==3 (n={tot3}): OK={ok3} ({ok3/tot3*100:.1f}%), BAD={tot3-ok3} ({(tot3-ok3)/tot3*100:.1f}%)")
    for k, v in cnt_b3.most_common():
        print(f"  {k:28s}: {v}")
    print("veh==3 OK/BAD by diag:")
    for db in ("<35", "35-65", "65-110", ">110"):
        print(f"  {db:8s}: {dict(by_b3_diag[db])}")


def main() -> None:
    vi = Path("tmp/zs_3d_eval/ds_pure_synth_1000/images/val")
    vl = Path("tmp/zs_3d_eval/ds_pure_synth_1000/labels/val")
    audit_dir(vi, vl, clean_only=True)
    print()
    audit_dir(vi, vl, clean_only=False)


if __name__ == "__main__":
    main()
