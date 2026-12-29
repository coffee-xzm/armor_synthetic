#!/usr/bin/env python3
"""Unified apples-to-apples benchmark for SZU RobotPilots (V5n/V8n OpenVINO)
and HEBUST Actor&Thinker (YOLO26n-Pose ONNX) on:
  1) Clean zero-leakage XJTLU val set: tmp/zs_3d_eval/ds_clean_val_763 (760 imgs)
  2) Empty RMUC Mode B arena val set:  tmp/rmuc_neg_pool/images_val (199 imgs)

Evaluates EXACTLY the same metrics as tools/pure_synth_v2.py:run_diagnostic
and tools/eval_empty_fp.py:
  - B3/R3 (c_veh == 3) P / R / F1 @ conf>=0.25, iou>0.5 (plus >=0.50 check)
  - FP_other (on other GT armors) / FP_bg (background / unlabeled)
  - Canonicalized 4-keypoint error (mean/median px, PCK@2/5/10, NME mean/median %)
  - Recall by yaw (<15, 15-30, 30-45, >45, pnp_fail) & diag (<35, 35-65, 65-110, >110)
  - Color×Size recall (R/B, <35, >110) & color accuracy on TP
  - All-class class-agnostic detection recall (any armor class matched) for context
  - Empty-arena FP / 100 imgs & FP frames % at conf={0.10, 0.25, 0.35, 0.50}
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import synth_3d_backfill as s3d  # noqa: E402

# Mapping to our canonical DualPose vehicle IDs:
#   0=sentry, 1=no1(excluded), 2=no2, 3=no3, 4=no4, 5=outpost, 6=base_small
SZU_TO_OUR_VEH = {
    0: 0,  # sentry
    1: 1,  # hero (big)
    2: 2,  # engineer
    3: 3,  # infantry 3
    4: 4,  # infantry 4
    5: 7,  # infantry 5 (not in our 0..6)
    6: 5,  # outpost
    7: 8,  # base_bottom (big)
    8: 6,  # base_top (small)
}
SZU_TO_OUR_COL = {0: 1, 1: 0, 2: 2}  # SZU: 0=B,1=R,2=W -> ours: 0=R,1=B,2=G

HEBUST_TO_OUR_VEH = {
    0: 0,   # s0_o0 sentry
    1: 2,   # s0_o2 engineer
    2: 3,   # s0_o3 infantry 3
    3: 4,   # s0_o4 infantry 4
    4: 7,   # s0_o5 infantry 5
    5: 5,   # s0_o6 outpost
    6: 10,  # s1_o0
    7: 1,   # s1_o1 hero
    8: 13,  # s1_o3 big
    9: 14,  # s1_o4 big
    10: 15, # s1_o5 big
    11: 8,  # s1_o7 base big
}
HEBUST_TO_OUR_COL = {0: 1, 1: 0, 2: 2, 3: 3}  # HEBUST: 0=B,1=R,2=G,3=P -> ours: 0=R,1=B,2=G


def letterbox(img_bgr: np.ndarray, target_h: int, target_w: int, pad_val: int):
    h, w = img_bgr.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw = min(target_w, int(round(w * scale)))
    nh = min(target_h, int(round(h * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), pad_val, dtype=np.uint8)
    pad_x = max(0, (target_w - nw) // 2)
    pad_y = max(0, (target_h - nh) // 2)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def box_iou(b1, b2) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / max(1e-6, a1 + a2 - inter)


def kpts_to_box(kpts: np.ndarray) -> np.ndarray:
    return np.array([kpts[:, 0].min(), kpts[:, 1].min(), kpts[:, 0].max(), kpts[:, 1].max()], dtype=np.float32)


def nms_dets(dets: list[dict], iou_thr: float = 0.5) -> list[dict]:
    if not dets:
        return []
    boxes = []
    scores = []
    for d in dets:
        b = d["box"]
        boxes.append([float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])])
        scores.append(float(d["conf"]))
    idxs = cv2.dnn.NMSBoxes(boxes, scores, 0.0, iou_thr)
    if len(idxs) == 0:
        return []
    return [dets[int(i)] for i in np.array(idxs).reshape(-1)]


class SZUOpenVINORunner:
    def __init__(self, xml_path: str, kind: str, device: str = "CPU"):
        import openvino as ov

        self.kind = kind  # "v8_21" or "v5"
        core = ov.Core()
        model = core.read_model(xml_path)
        self.in_h = int(model.inputs[0].shape[2])
        self.in_w = int(model.inputs[0].shape[3])
        self.compiled = core.compile_model(model, device)
        self.req = self.compiled.create_infer_request()

    def predict(self, img_bgr: np.ndarray, conf_thr: float = 0.08, iou_thr: float = 0.5) -> list[dict]:
        h, w = img_bgr.shape[:2]
        canvas, scale, px, py = letterbox(img_bgr, self.in_h, self.in_w, 124)
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]
        out = self.req.infer({0: blob})
        arr = next(iter(out.values()))[0]  # (21, 6300) or (25200, 22)

        dets = []
        if self.kind == "v8_21":
            # (21, 6300) -> transpose to (6300, 21)
            preds = arr.T
            cls_scores = preds[:, 4:13]
            cls_ids = np.argmax(cls_scores, axis=1)
            confs = cls_scores[np.arange(len(preds)), cls_ids]
            mask = confs >= conf_thr
            if not np.any(mask):
                return []
            sel = preds[mask]
            sel_cls = cls_ids[mask]
            sel_conf = confs[mask]
            sel_col = np.argmax(sel[:, 0:4], axis=1)
            for i in range(len(sel)):
                cid = int(sel_col[i])
                if cid == 3:
                    continue
                kpts = sel[i, 13:21].reshape(4, 2).copy()
                kpts[:, 0] = (kpts[:, 0] - px) / scale
                kpts[:, 1] = (kpts[:, 1] - py) / scale
                if np.any(kpts[:, 0] < -2) or np.any(kpts[:, 0] > w + 2) or np.any(kpts[:, 1] < -2) or np.any(kpts[:, 1] > h + 2):
                    continue
                kpts[:, 0] = np.clip(kpts[:, 0], 0, w)
                kpts[:, 1] = np.clip(kpts[:, 1], 0, h)
                dets.append({
                    "conf": float(sel_conf[i]),
                    "veh": SZU_TO_OUR_VEH.get(int(sel_cls[i]), -1),
                    "raw_cls": int(sel_cls[i]),
                    "col": SZU_TO_OUR_COL.get(cid, -1),
                    "kpts": kpts.astype(np.float32),
                    "box": kpts_to_box(kpts),
                })
        else:  # v5: (25200, 22)
            raw_obj = arr[:, 8]
            # safe sigmoid
            raw_thr = math.log(max(1e-6, conf_thr) / max(1e-6, 1.0 - conf_thr))
            mask = raw_obj >= raw_thr
            if not np.any(mask):
                return []
            sel = arr[mask]
            obj_s = 1.0 / (1.0 + np.exp(-np.clip(sel[:, 8], -30, 30)))
            sel_cls = np.argmax(sel[:, 13:22], axis=1)
            sel_col = np.argmax(sel[:, 9:13], axis=1)
            for i in range(len(sel)):
                cid = int(sel_col[i])
                if cid == 3:
                    continue
                kpts = sel[i, 0:8].reshape(4, 2).copy()
                kpts[:, 0] = (kpts[:, 0] - px) / scale
                kpts[:, 1] = (kpts[:, 1] - py) / scale
                if np.any(kpts[:, 0] < -2) or np.any(kpts[:, 0] > w + 2) or np.any(kpts[:, 1] < -2) or np.any(kpts[:, 1] > h + 2):
                    continue
                kpts[:, 0] = np.clip(kpts[:, 0], 0, w)
                kpts[:, 1] = np.clip(kpts[:, 1], 0, h)
                dets.append({
                    "conf": float(obj_s[i]),
                    "veh": SZU_TO_OUR_VEH.get(int(sel_cls[i]), -1),
                    "raw_cls": int(sel_cls[i]),
                    "col": SZU_TO_OUR_COL.get(cid, -1),
                    "kpts": kpts.astype(np.float32),
                    "box": kpts_to_box(kpts),
                })
        return nms_dets(dets, iou_thr=iou_thr)


class HEBUSTONNXRunner:
    def __init__(self, onnx_path: str):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        self.in_h = int(inp.shape[2])
        self.in_w = int(inp.shape[3])

    def predict(self, img_bgr: np.ndarray, conf_thr: float = 0.08, iou_thr: float = 0.5) -> list[dict]:
        h, w = img_bgr.shape[:2]
        canvas, scale, px, py = letterbox(img_bgr, self.in_h, self.in_w, 114)
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]
        out = self.sess.run(None, {self.in_name: blob})[0][0]  # (30, 18)
        dets = []
        for d in out:
            conf = float(d[4])
            if conf < conf_thr:
                continue
            raw_cls = int(round(float(d[5])))
            col_raw = int(np.argmax(d[6:10]))
            if col_raw == 3:
                continue
            box = d[0:4].copy()
            box[[0, 2]] = (box[[0, 2]] - px) / scale
            box[[1, 3]] = (box[[1, 3]] - py) / scale
            kpts = d[10:18].reshape(4, 2).copy()
            kpts[:, 0] = (kpts[:, 0] - px) / scale
            kpts[:, 1] = (kpts[:, 1] - py) / scale
            dets.append({
                "conf": conf,
                "veh": HEBUST_TO_OUR_VEH.get(raw_cls, -1),
                "raw_cls": raw_cls,
                "col": HEBUST_TO_OUR_COL.get(col_raw, -1),
                "kpts": kpts.astype(np.float32),
                "box": kpts_to_box(kpts),
                "raw_box": box.astype(np.float32),
            })
        return nms_dets(dets, iou_thr=iou_thr)


def load_val_gt(val_imgs: Path, val_lbls: Path):
    items = []
    for ip in sorted(val_imgs.glob("*.jpg")):
        lp = val_lbls / f"{ip.stem}.txt"
        if not lp.exists():
            continue
        im = cv2.imread(str(ip))
        if im is None:
            continue
        h, w = im.shape[:2]
        objs = []
        for ln in lp.read_text().splitlines():
            ps = ln.strip().split()
            if len(ps) < 17:
                continue
            c_col, c_veh = int(ps[0]), int(ps[1])
            cx, cy, bw, bh = map(float, ps[2:6])
            box = np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], dtype=np.float32)
            kpts = np.array([
                [float(ps[6]) * w, float(ps[7]) * h],
                [float(ps[9]) * w, float(ps[10]) * h],
                [float(ps[12]) * w, float(ps[13]) * h],
                [float(ps[15]) * w, float(ps[16]) * h],
            ], dtype=np.float32)
            kc = s3d.canonicalize_armor_kpts(kpts)
            dg = float(np.linalg.norm(kc[2] - kc[0]))
            pnp = s3d.solve_armor_pnp(kc, w, h)
            if pnp is None:
                yb = "pnp_fail"
            else:
                n = -np.array(pnp["R"])[:, 2]
                ay = abs(math.degrees(math.atan2(n[0], max(1e-6, -n[2]))))
                yb = "<15" if ay < 15 else ("15-30" if ay < 30 else ("30-45" if ay < 45 else ">45"))
            db = "<35" if dg < 35 else ("35-65" if dg < 65 else ("65-110" if dg < 110 else ">110"))
            objs.append({"col": c_col, "veh": c_veh, "box": box, "kpts": kc, "diag": dg, "yaw_b": yb, "diag_b": db})
        items.append((ip, w, h, objs))
    return items


def eval_preds_on_val(gt_items, pred_map, conf_thr: float = 0.25):
    tp_b3 = fn_b3 = fp_other = fp_bg = 0
    tp_col_ok = 0
    errs, nmes = [], []
    yaw_b = {k: [0, 0] for k in ("<15", "15-30", "30-45", ">45", "pnp_fail")}
    diag_b = {k: [0, 0] for k in ("<35", "35-65", "65-110", ">110")}
    cs_stat = {(c, s): [0, 0] for c in (0, 1) for s in ("<35", "35-110", ">110")}
    # Also compute all-class (c_veh in {0,2,3,4,5,6}) exact match & class-agnostic match
    all_tp = all_fn = all_fp_cls = all_fp_bg = 0
    all_errs, all_nmes = [], []
    cls_stat = {}

    for ip, w, h, objs in gt_items:
        preds_all = [p for p in pred_map[ip.name] if p["conf"] >= conf_thr]
        preds_all.sort(key=lambda x: -x["conf"])

        gt_b3 = [o for o in objs if o["veh"] == 3]
        gt_other = [o for o in objs if o["veh"] != 3]

        # --- B3/R3 exact diagnostic (same as pure_synth_v2.run_diagnostic) ---
        preds_c3 = [p for p in preds_all if p["veh"] == 3]
        matched_b3 = set()
        for p in preds_c3:
            best_j, best_i = -1, 0.5
            for j, g in enumerate(gt_b3):
                if j in matched_b3:
                    continue
                iv = box_iou(p["box"], g["box"])
                if iv > best_i:
                    best_i, best_j = iv, j
            if best_j >= 0:
                matched_b3.add(best_j)
                tp_b3 += 1
                g = gt_b3[best_j]
                if p["col"] == g["col"]:
                    tp_col_ok += 1
                pk_c = s3d.canonicalize_armor_kpts(p["kpts"])
                err = float(np.linalg.norm(pk_c - g["kpts"], axis=1).mean())
                errs.append(err)
                nmes.append(err / max(g["diag"], 1e-6))
            else:
                if any(box_iou(p["box"], ob["box"]) > 0.3 for ob in gt_other):
                    fp_other += 1
                else:
                    fp_bg += 1
        for j, g in enumerate(gt_b3):
            is_tp = j in matched_b3
            if not is_tp:
                fn_b3 += 1
            yaw_b[g["yaw_b"]][0] += 1
            diag_b[g["diag_b"]][0] += 1
            if is_tp:
                yaw_b[g["yaw_b"]][1] += 1
                diag_b[g["diag_b"]][1] += 1
            if g["col"] in (0, 1):
                sb = "<35" if g["diag"] < 35 else ("35-110" if g["diag"] <= 110 else ">110")
                cs_stat[(g["col"], sb)][0] += 1
                if is_tp:
                    cs_stat[(g["col"], sb)][1] += 1

        # --- All-class exact vehicle match ---
        matched_all = set()
        for p in preds_all:
            best_j, best_i = -1, 0.5
            for j, g in enumerate(objs):
                if j in matched_all:
                    continue
                iv = box_iou(p["box"], g["box"])
                if iv > best_i:
                    best_i, best_j = iv, j
            if best_j >= 0:
                g = objs[best_j]
                if p["veh"] == g["veh"]:
                    matched_all.add(best_j)
                    all_tp += 1
                    pk_c = s3d.canonicalize_armor_kpts(p["kpts"])
                    err = float(np.linalg.norm(pk_c - g["kpts"], axis=1).mean())
                    all_errs.append(err)
                    all_nmes.append(err / max(g["diag"], 1e-6))
                else:
                    all_fp_cls += 1
            else:
                all_fp_bg += 1
        for j, g in enumerate(objs):
            v = g["veh"]
            cls_stat.setdefault(v, [0, 0])
            cls_stat[v][0] += 1
            if j in matched_all:
                cls_stat[v][1] += 1
            else:
                all_fn += 1

    fp_tot = fp_other + fp_bg
    p = tp_b3 / max(1, tp_b3 + fp_tot)
    r = tp_b3 / max(1, tp_b3 + fn_b3)
    f1 = 2 * p * r / max(1e-6, p + r)
    e = np.array(errs) if errs else np.array([999.0])
    nm = np.array(nmes) if nmes else np.array([999.0])
    ae = np.array(all_errs) if all_errs else np.array([999.0])
    anm = np.array(all_nmes) if all_nmes else np.array([999.0])
    ap = all_tp / max(1, all_tp + all_fp_cls + all_fp_bg)
    ar = all_tp / max(1, all_tp + all_fn)
    af1 = 2 * ap * ar / max(1e-6, ap + ar)

    return {
        "conf": conf_thr,
        "b3r3": {
            "tp": tp_b3, "fn": fn_b3, "fp_total": fp_tot,
            "fp_other": fp_other, "fp_bg": fp_bg,
            "P": round(p, 4), "R": round(r, 4), "F1": round(f1, 4),
            "color_acc": round(tp_col_ok / max(1, tp_b3), 4),
            "kpt_mean": round(float(e.mean()), 2),
            "kpt_med": round(float(np.median(e)), 2),
            "pck2": round(float((e <= 2.0).mean() * 100), 1),
            "pck5": round(float((e <= 5.0).mean() * 100), 1),
            "pck10": round(float((e <= 10.0).mean() * 100), 1),
            "nme_mean_pct": round(float(nm.mean() * 100), 2),
            "nme_med_pct": round(float(np.median(nm) * 100), 2),
            "recall_by_yaw": {k: f"{v[1]}/{v[0]} ({v[1]/max(1,v[0])*100:.1f}%)" for k, v in yaw_b.items()},
            "recall_by_diag": {k: f"{v[1]}/{v[0]} ({v[1]/max(1,v[0])*100:.1f}%)" for k, v in diag_b.items()},
            "recall_color_size": {
                f"{'R' if c==0 else 'B'}_{s}": f"{v[1]}/{v[0]}" for (c, s), v in cs_stat.items()
            },
        },
        "all_small": {
            "tp": all_tp, "fn": all_fn, "fp_cls": all_fp_cls, "fp_bg": all_fp_bg,
            "P": round(ap, 4), "R": round(ar, 4), "F1": round(af1, 4),
            "kpt_mean": round(float(ae.mean()), 2),
            "kpt_med": round(float(np.median(ae)), 2),
            "pck5": round(float((ae <= 5.0).mean() * 100), 1),
            "nme_med_pct": round(float(np.median(anm) * 100), 2),
            "per_class_recall": {
                str(k): f"{v[1]}/{v[0]} ({v[1]/max(1,v[0])*100:.1f}%)" for k, v in sorted(cls_stat.items())
            },
        },
    }


def eval_empty_preds(neg_pred_map, n_imgs: int):
    by_conf = {}
    for thr in (0.10, 0.25, 0.35, 0.50):
        boxes = 0
        frames = 0
        for dets in neg_pred_map.values():
            hits = [d for d in dets if d["conf"] >= thr]
            if hits:
                frames += 1
                boxes += len(hits)
        by_conf[f"{thr:.2f}"] = {
            "fp_boxes": boxes,
            "fp_frames": frames,
            "fp_boxes_per_100": round(boxes * 100.0 / max(1, n_imgs), 2),
            "fp_frames_pct": round(frames * 100.0 / max(1, n_imgs), 2),
        }
    return {"n_imgs": n_imgs, "by_conf": by_conf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-dir", type=str, default="tmp/zs_3d_eval/ds_clean_val_763")
    ap.add_argument("--neg-dir", type=str, default="tmp/rmuc_neg_pool/images_val")
    ap.add_argument("--out", type=str, default="tmp/opensource_bench/summary.json")
    ap.add_argument("--ov-device", type=str, default="CPU")
    args = ap.parse_args()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    val_dir = Path(args.val_dir)
    neg_dir = Path(args.neg_dir)

    print(f"Loading GT from {val_dir} ...")
    gt_items = load_val_gt(val_dir / "images/val", val_dir / "labels/val")
    neg_imgs = sorted(neg_dir.glob("*.jpg"))
    print(f"Val imgs={len(gt_items)}, total GT={sum(len(x[3]) for x in gt_items)}, neg imgs={len(neg_imgs)}")

    models = [
        ("SZU_Infantry_v8n", lambda: SZUOpenVINORunner(
            "thirdparty/26_NNDeployment_Lib_and_Detection_Models/所有模型/openvino/Infantry-v8n-fp16-20260726-D1.8w-B16/Infantry-v8n-fp16-20260726-D1.8w-B16.xml",
            "v8_21", device=args.ov_device)),
        ("SZU_Infantry_v5n", lambda: SZUOpenVINORunner(
            "thirdparty/26_NNDeployment_Lib_and_Detection_Models/所有模型/openvino/Infantry-v5n-fp16-20250725/Infantry-v5n-Release-20260725.xml",
            "v5", device=args.ov_device)),
        ("HEBUST_C2PSA_e2e_640", lambda: HEBUSTONNXRunner(
            "thirdparty/AT_NN_Detector/common/praysky_c2psa_e2e_0228_640x640.onnx")),
        ("HEBUST_CoordAtt_nms_640", lambda: HEBUSTONNXRunner(
            "thirdparty/AT_NN_Detector/common/praysky_coord_noe2e_0331_640x640.onnx")),
    ]

    results = {}
    for name, factory in models:
        t0 = time.time()
        print(f"\n=== Running {name} ===")
        runner = factory()
        val_preds = {}
        for ip, w, h, _ in gt_items:
            im = cv2.imread(str(ip))
            val_preds[ip.name] = runner.predict(im, conf_thr=0.08, iou_thr=0.5)
        t_val = time.time() - t0
        neg_preds = {}
        for ip in neg_imgs:
            im = cv2.imread(str(ip))
            neg_preds[ip.name] = runner.predict(im, conf_thr=0.08, iou_thr=0.5)
        t_all = time.time() - t0

        ev25 = eval_preds_on_val(gt_items, val_preds, conf_thr=0.25)
        ev50 = eval_preds_on_val(gt_items, val_preds, conf_thr=0.50)
        emp = eval_empty_preds(neg_preds, len(neg_imgs))
        results[name] = {
            "runtime_s": round(t_all, 1),
            "val_ms_per_img": round(t_val * 1000.0 / max(1, len(gt_items)), 1),
            "eval_conf_0.25": ev25,
            "eval_conf_0.50": ev50,
            "empty_rmuc_val": emp,
        }
        b = ev25["b3r3"]
        a = ev25["all_small"]
        print(
            f"  [{name}] {t_all:.1f}s | B3/R3@0.25 P={b['P']} R={b['R']} F1={b['F1']} "
            f"FP={b['fp_other']}/{b['fp_bg']} kpt={b['kpt_mean']}/{b['kpt_med']}px "
            f"PCK5={b['pck5']}% NME={b['nme_mean_pct']}/{b['nme_med_pct']}% colAcc={b['color_acc']}"
        )
        print(
            f"    diag={b['recall_by_diag']} | yaw={b['recall_by_yaw']} | cs={b['recall_color_size']}"
        )
        print(
            f"    ALL@0.25 P={a['P']} R={a['R']} F1={a['F1']} kpt={a['kpt_mean']}/{a['kpt_med']}px per_cls={a['per_class_recall']}"
        )
        print(f"    EMPTY RMUC FP/100: { {k: v['fp_boxes_per_100'] for k, v in emp['by_conf'].items()} }")

    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
