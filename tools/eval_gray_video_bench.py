#!/usr/bin/env python3
"""Repeatable real-video color-bias, class-flip, and corner-jitter benchmark.

Evaluates DualPose OpenVINO IR models on:
  - Unlit (gray_off) real Hikrobot videos: deploy/outputs/hikrobot_raw1.mp4, raw2.mp4, raw.mp4
  - Lit blue reference video: thirdparty/26_NNDeployment_Lib_and_Detection_Models/测试视频/装甲板.mp4

Reports per model & video:
  - Color distribution (R / B / G) and false-blue / false-red / false-gray rates
  - Class distribution and flip rate
  - Center-subtracted residual corner jitter (native px, @640 px, % diag, |dx|/|dy|)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import openvino as ov


DEFAULT_VIDEOS = [
    ("raw1", "deploy/outputs/hikrobot_raw1.mp4", 600, 1, 2),       # expected=gray_off(2)
    ("raw2", "deploy/outputs/hikrobot_raw2.mp4", 600, 2, 2),       # expected=gray_off(2)
    ("szu_blue", "thirdparty/26_NNDeployment_Lib_and_Detection_Models/测试视频/装甲板.mp4", 400, 1, 1),  # expected=blue(1)
]


def letterbox(img: np.ndarray, size: int = 640, pad_val: int = 114) -> tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    sc = min(size / w, size / h)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    t, l = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), pad_val, dtype=np.uint8)
    out[t : t + nh, l : l + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, sc, l, t


def decode_dualpose(out: np.ndarray, sc: float, px: int, py: int, conf: float = 0.5) -> list[tuple]:
    cls_scores = out[4:11, :]
    best_cls = np.argmax(cls_scores, axis=0)
    best_s = cls_scores[best_cls, np.arange(out.shape[1])]
    keep = np.where(best_s >= conf)[0]
    if len(keep) == 0:
        return []
    cands = []
    for i in keep:
        cx, cy, bw, bh = out[0:4, i]
        pts = np.array(
            [[(out[11 + k * 3, i] - px) / sc, (out[12 + k * 3, i] - py) / sc] for k in range(4)],
            dtype=np.float32,
        )
        cands.append(
            (
                float(best_s[i]),
                int(best_cls[i]),
                int(np.argmax(out[23:26, i])),
                np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dtype=np.float32),
                pts,
            )
        )
    cands.sort(key=lambda x: -x[0])
    kept = []
    for c in cands:
        ok = True
        for k in kept:
            ix1 = max(c[3][0], k[3][0])
            iy1 = max(c[3][1], k[3][1])
            ix2 = min(c[3][2], k[3][2])
            iy2 = min(c[3][3], k[3][3])
            inter = max(0.0, float(ix2 - ix1)) * max(0.0, float(iy2 - iy1))
            a1 = float((c[3][2] - c[3][0]) * (c[3][3] - c[3][1]))
            a2 = float((k[3][2] - k[3][0]) * (k[3][3] - k[3][1]))
            iou = inter / max(a1 + a2 - inter, 1e-6)
            iomin = inter / max(min(a1, a2), 1e-6)
            if (c[1] == k[1] and iou > 0.5) or iomin >= 0.6:
                ok = False
                break
        if ok:
            kept.append(c)
    return kept


def eval_video(req, vpath: str, max_frames: int, step: int, expected_col: int, conf: float) -> dict:
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return {"error": f"cannot open {vpath}"}
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = min(n_total, max_frames) if max_frames > 0 else n_total
    prev = []
    col_cnt = {0: 0, 1: 0, 2: 0}
    cls_cnt: dict[int, int] = {}
    pairs = col_flips = cls_flips = det_frames = n_eval = tiny_dets = 0
    jit, jit_dx, jit_dy, jit_rel = [], [], [], []
    sc_ref = min(640 / w, 640 / h)

    for fi in range(0, limit, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, f = cap.read()
        if not ok:
            break
        n_eval += 1
        im, sc, px, py = letterbox(f, 640, 114)
        inp = im[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = req.infer({0: inp})[0][0]
        dets = decode_dualpose(out, sc, px, py, conf=conf)
        if dets:
            det_frames += 1
        for d in dets:
            diag_640 = float(np.linalg.norm(d[4][2] - d[4][0])) * sc
            if diag_640 < 20.0:
                tiny_dets += 1
            col_cnt[d[2]] = col_cnt.get(d[2], 0) + 1
            cls_cnt[d[1]] = cls_cnt.get(d[1], 0) + 1
            dc = d[4].mean(0)
            bp, bd = None, 35.0
            for p in prev:
                dist = float(np.linalg.norm(dc - p[4].mean(0)))
                if dist < bd:
                    bd = dist
                    bp = p
            if bp is not None:
                pairs += 1
                if bp[2] != d[2]:
                    col_flips += 1
                if bp[1] != d[1]:
                    cls_flips += 1
                if bp[1] == d[1] and step == 1:
                    diag = float(np.linalg.norm(d[4][2] - d[4][0]))
                    cd = (d[4] - dc) - (bp[4] - bp[4].mean(0))
                    nm = np.linalg.norm(cd, axis=1)
                    jit.extend(nm.tolist())
                    jit_dx.extend(np.abs(cd[:, 0]).tolist())
                    jit_dy.extend(np.abs(cd[:, 1]).tolist())
                    jit_rel.extend((nm / max(diag, 1.0) * 100.0).tolist())
        prev = dets
    cap.release()
    total_dets = sum(col_cnt.values())
    wrong_col = total_dets - col_cnt.get(expected_col, 0)
    ja = np.array(jit) if jit else np.array([0.0])
    jr = np.array(jit_rel) if jit_rel else np.array([0.0])
    return {
        "res": f"{w}x{h}",
        "frames": n_eval,
        "det_frames": det_frames,
        "total_dets": total_dets,
        "tiny_dets_lt20px640": tiny_dets,
        "col_cnt": col_cnt,
        "expected_col": expected_col,
        "col_err_pct": round(100.0 * wrong_col / max(1, total_dets), 2),
        "cls_cnt": dict(sorted(cls_cnt.items())),
        "pairs": pairs,
        "col_flip_pct": round(100.0 * col_flips / max(1, pairs), 2),
        "cls_flip_pct": round(100.0 * cls_flips / max(1, pairs), 2),
        "jitter_mean_px": round(float(ja.mean()), 2) if jit else None,
        "jitter_p90_px": round(float(np.percentile(ja, 90)), 2) if jit else None,
        "jitter_640_px": round(float(ja.mean() * sc_ref), 2) if jit else None,
        "jitter_rel_pct": round(float(jr.mean()), 2) if jit else None,
        "abs_dx_mean": round(float(np.mean(jit_dx)), 2) if jit_dx else None,
        "abs_dy_mean": round(float(np.mean(jit_dy)), 2) if jit_dy else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="OpenVINO XML paths or model dir names under deploy/models")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    core = ov.Core()
    results = {}
    for m in args.models:
        xml = Path(m)
        if not xml.exists():
            xml = Path("deploy/models") / m / f"{m}.xml"
        cm = core.compile_model(str(xml), "CPU")
        req = cm.create_infer_request()
        mname = xml.stem
        results[mname] = {}
        print(f"=== {mname} (conf={args.conf}) ===")
        for tag, vpath, max_f, step, exp_col in DEFAULT_VIDEOS:
            r = eval_video(req, vpath, max_f, step, exp_col, args.conf)
            results[mname][tag] = r
            if "error" in r:
                print(f"  {tag:10s}: {r['error']}")
                continue
            jstr = (
                f"jit={r['jitter_mean_px']:.2f}/p90={r['jitter_p90_px']:.2f}px ({r['jitter_640_px']:.2f}@640, {r['jitter_rel_pct']:.2f}%diag)"
                if r["jitter_mean_px"] is not None
                else "jit=n/a(step>1)"
            )
            print(
                f"  {tag:10s}: det_f={r['det_frames']:3d}/{r['frames']} n={r['total_dets']:4d} (tiny={r['tiny_dets_lt20px640']:2d}) "
                f"col={r['col_cnt']} err={r['col_err_pct']:5.2f}% flip={r['col_flip_pct']:5.2f}% cls_flip={r['cls_flip_pct']:4.2f}% | {jstr}"
            )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(results, indent=2))
        print(f"saved {args.out_json}")


if __name__ == "__main__":
    main()
