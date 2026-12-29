#!/usr/bin/env python3
"""验证角点规范化、Armor.KP.* 锚点投影与 NME 评测指标修复。"""
from __future__ import annotations

import itertools
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import pure_synth_v2 as pv2  # noqa: E402
import synth_3d_backfill as s3d  # noqa: E402
import zero_shot_3d_eval as zse  # noqa: E402


def signed_area2(kpts: np.ndarray) -> float:
    return float(
        sum(
            kpts[i, 0] * kpts[(i + 1) % 4, 1] - kpts[(i + 1) % 4, 0] * kpts[i, 1]
            for i in range(4)
        )
    )


def is_convex_ccw(kpts: np.ndarray) -> bool:
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    cs = [cross(kpts[i], kpts[(i + 1) % 4], kpts[(i + 2) % 4]) for i in range(4)]
    return all(c < 0 for c in cs)


def is_convex(kpts: np.ndarray) -> bool:
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    cs = [cross(kpts[i], kpts[(i + 1) % 4], kpts[(i + 2) % 4]) for i in range(4)]
    return all(c > 0 for c in cs) or all(c < 0 for c in cs)


def test_canonicalize_xjtlu() -> None:
    lbl_dir = ROOT / "data/xjtlu_2023/XJTLU_2023_Keypoints_ALL/labels"
    total = 0
    bad_area = 0
    bad_convex_ccw = 0
    degen_raw = 0
    non_idem = 0
    for lp in sorted(lbl_dir.glob("*.txt")):
        for line in lp.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 13:
                continue
            raw = np.array([float(x) for x in parts[5:13]], dtype=np.float64).reshape(4, 2)
            if abs(signed_area2(raw)) < 1e-8:
                continue
            canon = s3d.canonicalize_armor_kpts(raw)
            canon2 = s3d.canonicalize_armor_kpts(canon)
            total += 1
            if signed_area2(canon) >= 0:
                bad_area += 1
            if not is_convex_ccw(canon):
                if is_convex(raw):
                    bad_convex_ccw += 1
                    print(f"  bad_convex_ccw {lp.name}: raw={raw.tolist()} canon={canon.tolist()}")
                else:
                    degen_raw += 1
            if np.linalg.norm(canon - canon2) > 1e-9:
                non_idem += 1
    print(
        f"[1] XJTLU canonicalize: total={total}, bad_area={bad_area}, "
        f"bad_convex_ccw={bad_convex_ccw}, raw_degenerate_collinear={degen_raw}, non_idempotent={non_idem}"
    )
    assert bad_area == 0 and bad_convex_ccw == 0 and non_idem == 0


def test_canonicalize_permutations() -> None:
    rng = np.random.default_rng(42)
    perms = list(itertools.permutations(range(4)))
    checked = 0
    failed = 0
    for yaw in (-65.0, -45.0, -30.0, 0.0, 30.0, 45.0, 65.0):
        for pitch in (-25.0, 0.0, 25.0):
            for roll in (-20.0, -10.0, 0.0, 10.0, 20.0):
                R = pv2.euler_to_rot_cv(yaw, pitch, roll)
                t = np.array([float(rng.uniform(-0.8, 0.8)), float(rng.uniform(-0.4, 0.4)), 3.2])
                gt = pv2.project_small_armor(R, t, 1228.8, 1228.8, 640.0, 360.0)
                for p in perms:
                    perm_pts = gt[list(p)]
                    out = s3d.canonicalize_armor_kpts(perm_pts)
                    err = float(np.linalg.norm(out - gt, axis=1).max())
                    checked += 1
                    if err > 1e-6:
                        failed += 1
                        if p == (0, 1, 2, 3):
                            print(f"  fail yaw={yaw} pitch={pitch} roll={roll} err={err:.2f}")
    print(f"[2] 24-permutation invariance (yaw±65, pitch±25, roll±20): passed {checked - failed}/{checked}")
    assert failed == 0


def build_clean_canon_val() -> Path:
    src = ROOT / "tmp/zs_3d_eval/ds_pure_synth_1000"
    dst = ROOT / "tmp/zs_3d_eval/ds_clean_val_763"
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "images/val").mkdir(parents=True)
    (dst / "labels/val").mkdir(parents=True)

    kept_imgs = 0
    kept_objs = 0
    cw_after = 0
    for img_p in sorted((src / "images/val").glob("*.jpg")):
        if s3d.is_skip_frame_id(img_p.stem):
            continue
        lbl_p = src / "labels/val" / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        vh, vw = im.shape[:2]
        lines = []
        for line in lbl_p.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 18 or int(parts[1]) == 1:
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
            k_px = s3d.canonicalize_armor_kpts(k_px)
            if s3d.armor_aspect_ratio(k_px) > 3.0:
                continue
            if signed_area2(k_px) >= 0:
                cw_after += 1
            k_norm = np.clip(k_px / np.array([vw, vh], dtype=np.float64), 0.0, 1.0)
            x0, y0 = k_norm.min(axis=0)
            x1, y1 = k_norm.max(axis=0)
            if x1 <= x0 or y1 <= y0:
                continue
            bbox = [(x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0]
            lines.append(zse.format_ulm_lines([(int(parts[0]), int(parts[1]), bbox, k_norm)]).strip())
        if not lines:
            continue
        os.link(img_p, dst / "images/val" / img_p.name)
        (dst / "labels/val" / lbl_p.name).write_text("\n".join(lines) + "\n")
        kept_imgs += 1
        kept_objs += len(lines)

    yaml_text = (src / "data.yaml").read_text()
    yaml_lines = [f"path: {dst.resolve()}" if ln.startswith("path:") else ln for ln in yaml_text.splitlines()]
    (dst / "data.yaml").write_text("\n".join(yaml_lines) + "\n")
    print(f"[3] Built {dst.relative_to(ROOT)}: {kept_imgs} imgs, {kept_objs} objs, cw_after={cw_after}")
    assert cw_after == 0
    return dst


def test_blender_smoke() -> None:
    smoke_dir = ROOT / "tmp/smoke_anchor_fix"
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    smoke_dir.mkdir(parents=True)
    # 选取 1 张原图构造 2 个样本 (Track A 近正对 + Track B 大侧角)
    classes = (ROOT / "data/xjtlu_2023/XJTLU_2023_Keypoints_ALL/classes.txt").read_text().splitlines()
    img_p = ROOT / "data/xjtlu_2023/XJTLU_2023_Keypoints_ALL/images/1000.jpg"
    lbl_p = ROOT / "data/xjtlu_2023/XJTLU_2023_Keypoints_ALL/labels/1000.txt"
    im = cv2.imread(str(img_p))
    h, w = im.shape[:2]
    objs = s3d.parse_xjtlu_label(lbl_p, classes)
    k_px = objs[0]["kpts_norm"] * np.array([w, h], dtype=np.float64)
    pnp_a = pv2.solve_armor_pnp_relaxed(k_px, w, h)
    assert pnp_a is not None
    opt = s3d.estimate_optical_seeds(im, k_px, {"mean": [20.0, 20.0, 20.0], "var": [16.0, 16.0, 16.0]})

    R_b = pv2.euler_to_rot_cv(35.0, -5.0, 4.0)
    t_b = np.array([0.0, 0.0, 2.2], dtype=np.float64)
    fx, fy, cx, cy = s3d.estimate_camera_intrinsics(w, h)
    k_b = pv2.project_small_armor(R_b, t_b, fx, fy, cx, cy)
    pnp_b = {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "R": R_b.tolist(), "t": t_b.tolist(), "reproj_err": 0.0}

    manifest = {
        "out_dir": str(smoke_dir),
        "items": [
            {
                "id": "smoke_a",
                "track": "backfill_jitter",
                "orig_img": str(img_p),
                "erased_bg": str(img_p),
                "width": w,
                "height": h,
                "armors": [
                    {
                        "track": "backfill_jitter",
                        "orig_class": "R3",
                        "target_vehicle": 3,
                        "target_color": 0,
                        "orig_kpts_px": k_px.tolist(),
                        "pnp": pnp_a,
                        "optical": opt,
                    }
                ],
            },
            {
                "id": "smoke_b",
                "track": "free_pose",
                "orig_img": str(img_p),
                "erased_bg": str(img_p),
                "width": w,
                "height": h,
                "armors": [
                    {
                        "track": "free_pose",
                        "orig_class": "B3",
                        "target_vehicle": 3,
                        "target_color": 1,
                        "orig_kpts_px": k_b.tolist(),
                        "pnp": pnp_b,
                        "optical": opt,
                    }
                ],
            },
        ],
    }
    mp = smoke_dir / "seeds_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2))
    print(f"[4] Prepared Blender smoke manifest -> {mp.relative_to(ROOT)}")


def test_ulm_diag(clean_val: Path) -> None:
    YOLO, _, _ = zse.load_ultralytics_ulm()
    model = YOLO(str(ROOT / "thirdparty/armor-ulm/weights/armor-ulm-640.pt"))
    diag = pv2.run_diagnostic(model, clean_val / "images/val", clean_val / "labels/val", imgsz=640)
    print("[5] run_diagnostic(armor-ulm-640.pt) on ds_clean_val_763:")
    print(json.dumps(diag, indent=2, ensure_ascii=False))
    # 规范化干净验证集上 raw 与 canon 指标应当接近完全一致
    assert diag["kpt_err_mean"] == diag["canon_kpt_err_mean"], (diag["kpt_err_mean"], diag["canon_kpt_err_mean"])
    assert int(diag["recall_by_yaw"]["pnp_fail"].split("/")[1].split()[0]) <= 25


def main() -> None:
    test_canonicalize_xjtlu()
    test_canonicalize_permutations()
    clean_val = build_clean_canon_val()
    test_blender_smoke()
    test_ulm_diag(clean_val)


if __name__ == "__main__":
    main()
