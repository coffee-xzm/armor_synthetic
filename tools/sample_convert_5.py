#!/usr/bin/env python3
"""随机抽取 N 张（默认 5 张）XJTLU 真实图片执行 3D 物理渲染回填转换，
并输出原始图、转换结果图、单张对比卡（全图+局部放大+GT四点）以及总览拼图，方便人工审阅与提建议。

用法:
  python3 tools/sample_convert_5.py
  python3 tools/sample_convert_5.py --num 5 --seed 1234 --out outputs/review_5
"""

from __future__ import annotations

import argparse
import json
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XJTLU = ROOT / "data/xjtlu_2023/XJTLU_2023_Keypoints_ALL"
DEFAULT_BLENDER = Path("/home/coffee/blender-5.2.2-linux-x64/blender")
DEFAULT_BLEND = ROOT / "blender/armor_A_B1_red.blend"


def resize_keep_aspect(img: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = target_h / max(h, 1)
    new_w = max(1, int(round(w * scale)))
    return cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)


def draw_label_bar(img: np.ndarray, text: str) -> np.ndarray:
    bar_h = 28
    out = np.zeros((img.shape[0] + bar_h, img.shape[1], 3), dtype=np.uint8)
    out[:bar_h, :] = (28, 28, 28)
    out[bar_h:, :] = img
    cv2.putText(
        out,
        text,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return out


def draw_kpts(img: np.ndarray, armors: list[dict]) -> np.ndarray:
    vis = img.copy()
    h, w = vis.shape[:2]
    colors_kpt = [(0, 255, 255), (0, 255, 0), (255, 200, 0), (255, 100, 255)]
    for a in armors:
        pts = (np.array(a["gt_kpts_norm"], dtype=np.float64) * np.array([w, h])).astype(int)
        cv2.polylines(vis, [pts], True, (0, 255, 0), 2, cv2.LINE_AA)
        for idx, pt in enumerate(pts):
            cv2.circle(vis, tuple(pt), 3, colors_kpt[idx % 4], -1, cv2.LINE_AA)
    return vis


def crop_roi(img: np.ndarray, kpts_norm: list, expand: float = 2.6, size: int = 320) -> np.ndarray:
    h, w = img.shape[:2]
    pts = np.array(kpts_norm, dtype=np.float64) * np.array([w, h])
    cx, cy = pts.mean(axis=0)
    span = max(pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min(), 24.0) * expand
    x0 = max(0, int(round(cx - span * 0.5)))
    y0 = max(0, int(round(cy - span * 0.5)))
    x1 = min(w, int(round(cx + span * 0.5)))
    y1 = min(h, int(round(cy + span * 0.5)))
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        crop = img
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)


def build_compare_card(orig: np.ndarray, comp: np.ndarray, item: dict) -> tuple[np.ndarray, np.ndarray]:
    comp_gt = draw_kpts(comp, item["armors"])

    # 1. 全图并排对比 (等高缩放)
    full_h = 360
    f_orig = draw_label_bar(resize_keep_aspect(orig, full_h), f"Original (id={item['id']})")
    f_comp = draw_label_bar(resize_keep_aspect(comp, full_h), "3D Physical Backfill")
    f_gt = draw_label_bar(resize_keep_aspect(comp_gt, full_h), "3D Backfill + GT 4-Kpts")
    top_row = np.hstack([f_orig, f_comp, f_gt])

    # 2. 装甲板局部放大对比 (主目标 ROI)
    a0 = item["armors"][0]
    tgt_map = {0: "R3", 1: "B3", 2: "G3(Off)"}
    tgt_tag = tgt_map.get(int(a0["target_color"]), "3")
    h, w = comp.shape[:2]
    align_diff = a0.get("align_diff_px")
    if align_diff is None and "orig_kpts_px" in a0 and "gt_kpts_norm" in a0:
        gt_px = np.array(a0["gt_kpts_norm"], dtype=np.float64) * np.array([w, h])
        orig_px = np.array(a0["orig_kpts_px"], dtype=np.float64)
        align_diff = float(np.linalg.norm(gt_px - orig_px, axis=1).mean())
    align_str = f"{align_diff:.2f}px" if align_diff is not None else "n/a"
    dr = a0.get("dr", {})
    dr_str = (
        f"exp={dr['t_exp_ms']:.1f}ms v={dr['v_mps']:.1f} w={dr['omega_rads']:.0f}"
        + (" OCC" if dr.get("occluded") else "")
        if dr
        else f"exp={a0['optical']['exposure']:.2f}"
    )
    info = f"{a0.get('orig_class', '?')}->{tgt_tag} | {align_str} | {dr_str}"
    roi_size = 320
    r_orig = draw_label_bar(crop_roi(orig, a0["gt_kpts_norm"], size=roi_size), f"ROI Orig ({a0.get('orig_class', '?')})")
    r_comp = draw_label_bar(crop_roi(comp, a0["gt_kpts_norm"], size=roi_size), f"ROI Converted ({tgt_tag})")
    r_gt = draw_label_bar(crop_roi(comp_gt, a0["gt_kpts_norm"], size=roi_size), info)
    roi_strip = np.hstack([r_orig, r_comp, r_gt])

    # 对齐宽度拼成单张对比卡
    card_w = max(top_row.shape[1], roi_strip.shape[1])
    if top_row.shape[1] < card_w:
        top_row = cv2.copyMakeBorder(top_row, 0, 0, 0, card_w - top_row.shape[1], cv2.BORDER_CONSTANT, value=(20, 20, 20))
    if roi_strip.shape[1] < card_w:
        pad_l = (card_w - roi_strip.shape[1]) // 2
        pad_r = card_w - roi_strip.shape[1] - pad_l
        roi_strip_padded = cv2.copyMakeBorder(roi_strip, 0, 0, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(20, 20, 20))
    else:
        roi_strip_padded = roi_strip

    card = np.vstack([top_row, roi_strip_padded])
    return card, roi_strip


def run_cmd(cmd: list[str], desc: str):
    print(f"[sample_convert] {desc}: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description="随机抽取 5 张真实图做 3D 物理回填并生成对比图")
    p.add_argument("--num", type=int, default=5, help="随机转换的图片数量 (默认 5)")
    p.add_argument("--seed", type=int, default=None, help="随机种子 (不填则每次随机)")
    p.add_argument("--samples", type=int, default=24, help="Blender Cycles 采样数")
    p.add_argument("--xjtlu-dir", type=str, default=str(DEFAULT_XJTLU))
    p.add_argument("--blender", type=str, default=str(DEFAULT_BLENDER))
    p.add_argument("--blend", type=str, default=str(DEFAULT_BLEND))
    p.add_argument("--out", type=str, default=str(ROOT / "outputs/review_5"))
    args = p.parse_args()

    seed = args.seed if args.seed is not None else secrets.randbelow(1_000_000)
    out_dir = Path(args.out).resolve()
    work_dir = out_dir / "_work"
    orig_dir = out_dir / "orig"
    conv_dir = out_dir / "converted"
    cmp_dir = out_dir / "compare"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for d in (work_dir, orig_dir, conv_dir, cmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"[sample_convert] Using seed={seed}, num={args.num}, out={out_dir}")

    # 1. 提取物理种子与擦除原装甲板
    run_cmd(
        [
            sys.executable,
            str(ROOT / "tools/synth_3d_backfill.py"),
            "prepare",
            "--xjtlu-dir",
            args.xjtlu_dir,
            "--out",
            str(work_dir),
            "--num",
            str(args.num),
            "--seed",
            str(seed),
        ],
        "Step 1/3 Prepare 3D seeds & erase original armors",
    )

    # 2. 调用 Blender Cycles GPU 渲染透明背景 3D 装甲板
    run_cmd(
        [
            args.blender,
            "--background",
            args.blend,
            "--python",
            str(ROOT / "tools/blender_render_3d_backfill.py"),
            "--",
            "--manifest",
            str(work_dir / "seeds_manifest.json"),
            "--samples",
            str(args.samples),
            "--seed",
            str(seed),
        ],
        "Step 2/3 Render 3D armors in Blender Cycles GPU",
    )

    # 3. 光学退化、Bloom、PSF、噪声与 Alpha 合成
    run_cmd(
        [
            sys.executable,
            str(ROOT / "tools/synth_3d_backfill.py"),
            "composite",
            "--out",
            str(work_dir),
            "--seed",
            str(seed),
        ],
        "Step 3/3 Composite onto erased backgrounds",
    )

    # 4. 整理产物：原始图、结果图、单张对比卡、总览拼图
    final_meta = json.loads((work_dir / "final_meta.json").read_text())
    roi_rows = []
    summary_items = []

    for item in final_meta["items"]:
        img_id = item["id"]
        orig_path = Path(item["orig_img"])
        comp_path = Path(item["comp_img"])
        orig = cv2.imread(str(orig_path))
        comp = cv2.imread(str(comp_path))
        if orig is None or comp is None:
            continue

        dst_orig = orig_dir / f"{img_id}.jpg"
        dst_comp = conv_dir / f"{img_id}.jpg"
        shutil.copy2(orig_path, dst_orig)
        shutil.copy2(comp_path, dst_comp)

        card, roi_strip = build_compare_card(orig, comp, item)
        dst_cmp = cmp_dir / f"compare_{img_id}.jpg"
        cv2.imwrite(str(dst_cmp), card, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        roi_rows.append(roi_strip)

        summary_items.append(
            {
                "id": img_id,
                "orig": str(dst_orig),
                "converted": str(dst_comp),
                "compare": str(dst_cmp),
                "num_armors": len(item["armors"]),
                "armors": [
                    {
                        "orig_class": a.get("orig_class"),
                        "target": {0: "R3", 1: "B3", 2: "G3(Off)"}.get(int(a["target_color"]), "3"),
                        "align_diff_px": round(
                            float(
                                np.linalg.norm(
                                    np.array(a["gt_kpts_norm"], dtype=np.float64)
                                    * np.array([comp.shape[1], comp.shape[0]])
                                    - np.array(a["orig_kpts_px"], dtype=np.float64),
                                    axis=1,
                                ).mean()
                            ),
                            2,
                        )
                        if ("orig_kpts_px" in a and "gt_kpts_norm" in a)
                        else None,
                        "exposure": a["optical"]["exposure"],
                        "blur_sigma": a["optical"]["blur_sigma"],
                        "dr": a.get("dr"),
                    }
                    for a in item["armors"]
                ],
            }
        )

    overview_path = out_dir / "overview_grid.jpg"
    if roi_rows:
        cv2.imwrite(str(overview_path), np.vstack(roi_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    summary = {
        "seed": seed,
        "count": len(summary_items),
        "overview_grid": str(overview_path),
        "items": summary_items,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[sample_convert] Done! Converted {len(summary_items)} images (seed={seed}).")
    print(f"  Overview grid : {overview_path}")
    print(f"  Compare cards : {cmp_dir}")
    print(f"  Original imgs : {orig_dir}")
    print(f"  Converted imgs: {conv_dir}")


if __name__ == "__main__":
    main()
