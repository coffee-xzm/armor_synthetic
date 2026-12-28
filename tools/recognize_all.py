#!/usr/bin/env python3
"""Unified image inference for the RoboMaster models under thirdparty/.

Runs every available ONNX / OpenVINO model on arbitrary user images and writes:
  <out>/<image_stem>/<model_key>.jpg   annotated full-resolution image per model
  <out>/<image_stem>/grid.jpg          all models side by side
  <out>/summary.json                   raw detections (pixels, original image coords)

Supported model families:
  * armor-ulm          (armor-ulm-640 / armor-ulm-416, ONNX)
  * AT_NN_Detector     (4 ONNX models: c2psa/coord x 640/576x768)
  * 26_NNDeployment    (Infantry-v5n OpenVINO IR, Infantry-v8n ONNX, Rune-v8n ONNX)

Usage:
  python3 tools/recognize_all.py /path/to/image.jpg
  python3 tools/recognize_all.py /path/to/images_dir --out outputs/my_test
  python3 tools/recognize_all.py img1.jpg img2.jpg --conf 0.4
  python3 tools/recognize_all.py img.jpg --models armor-ulm-640,nn-v8n-armor
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None

ROOT = Path(__file__).resolve().parents[1]
TP = ROOT / "thirdparty"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

ARMOR_ULM_VEHICLES = ["sentry", "no1", "no2", "no3", "no4", "outpost", "base"]
ARMOR_ULM_COLORS = ["red", "blue", "gray"]  # 0 red, 1 blue, 2 gray

AT_NAMES = [
    "s0_o0", "s0_o2", "s0_o3", "s0_o4", "s0_o5", "s0_o6",
    "s1_o0", "s1_o1", "s1_o3", "s1_o4", "s1_o5", "s1_o7",
]
AT_COLORS = ["blue", "red", "gray", "purple"]  # B, R, G, P

NN_ARMOR_NAMES = [
    "sentry", "hero", "engineer", "infantry3", "infantry4",
    "infantry5", "outpost", "base_bottom", "base_top",
]
NN_ARMOR_COLORS = ["blue", "red", "white", "purple"]  # 0 blue, 1 red, 2 white, 3 purple
NN_RUNE_NAMES = ["inactive", "small_rune_active", "big_rune_active"]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    title: str
    kind: str  # armor_ulm | at | v5 | v8_armor | rune
    path: Path
    input_hw: tuple[int, int] | None = None  # (H, W); None -> read from model
    conf: float = 0.25


NN_ONNX = TP / "26_NNDeployment_Lib_and_Detection_Models" / "所有模型" / "onnx"
NN_OV = TP / "26_NNDeployment_Lib_and_Detection_Models" / "所有模型" / "openvino"

MODELS: list[ModelSpec] = [
    ModelSpec("armor-ulm-640", "armor-ulm-640 (ONNX)", "armor_ulm",
              TP / "armor-ulm/weights/armor-ulm-640.onnx", (640, 640), 0.25),
    ModelSpec("armor-ulm-416", "armor-ulm-416 (ONNX)", "armor_ulm",
              TP / "armor-ulm/weights/armor-ulm-416.onnx", (416, 416), 0.25),
    ModelSpec("at-c2psa-e2e-640", "AT c2psa e2e 640", "at",
              TP / "AT_NN_Detector/common/praysky_c2psa_e2e_0228_640x640.onnx", (640, 640), 0.25),
    ModelSpec("at-c2psa-e2e-576x768", "AT c2psa e2e 576x768", "at",
              TP / "AT_NN_Detector/common/praysky_c2psa_e2e_0228_576x768.onnx", (576, 768), 0.25),
    ModelSpec("at-coord-nms-640", "AT coord nms 640", "at",
              TP / "AT_NN_Detector/common/praysky_coord_noe2e_0331_640x640.onnx", (640, 640), 0.25),
    ModelSpec("at-coord-nms-576x768", "AT coord nms 576x768", "at",
              TP / "AT_NN_Detector/common/praysky_coord_noe2e_0331_576x768.onnx", (576, 768), 0.25),
    ModelSpec("nn-v5n-armor", "NN v5n armor 640 (OV)", "v5",
              NN_OV / "Infantry-v5n-fp16-20250725/Infantry-v5n-Release-20260725.xml", (640, 640), 0.5),
    ModelSpec("nn-v8n-armor", "NN v8n armor 480x640", "v8_armor",
              NN_ONNX / "Infantry-v8n-fp16-20260726-D1.8w-B16.onnx", (480, 640), 0.5),
    ModelSpec("nn-v8n-rune", "NN v8n rune 480x640", "rune",
              NN_ONNX / "Rune-v8n-fp16-20260624.onnx", (480, 640), 0.5),
]


# ---------------------------------------------------------------------------
# Image IO / drawing helpers
# ---------------------------------------------------------------------------

def imread_unicode(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, img: np.ndarray, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"failed to encode image: {path}")
    buf.tofile(str(path))


def color_bgr(det: dict, kind: str) -> tuple[int, int, int]:
    if kind == "rune":
        return (0, 210, 0)
    name = (det.get("color_name") or "").lower()
    if "red" in name:
        return (40, 40, 255)
    if "blue" in name:
        return (255, 140, 30)
    if "purple" in name:
        return (255, 60, 255)
    if "white" in name or "gray" in name or "grey" in name:
        return (200, 200, 200)
    return (0, 255, 255)


def draw_detections(img: np.ndarray, dets: list[dict], kind: str) -> np.ndarray:
    canvas = img.copy()
    for det in dets:
        c = color_bgr(det, kind)
        pts = det.get("keypoints") or []
        if kind == "rune" and len(pts) == 5:
            p = np.asarray(pts, dtype=np.float64)
            poly = p[[0, 1, 4, 3]].astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [poly], True, c, 2, cv2.LINE_AA)
            for i, (x, y) in enumerate(p):
                if i == 2:  # R point
                    cv2.circle(canvas, (int(x), int(y)), 5, (0, 0, 255), -1, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, (int(x), int(y)), 4, c, -1, cv2.LINE_AA)
            x1, y1 = p[:, 0].min(), p[:, 1].min()
            label = f"{det['class_name']} {det['score']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            x1, y1 = int(max(0, x1)), int(max(0, y1))
            cv2.rectangle(canvas, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), c, -1)
            cv2.putText(canvas, label, (x1 + 2, max(th + 1, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            continue

        box = det.get("box")
        if box is None and len(pts) >= 4:
            p = np.asarray(pts, dtype=np.float64)
            box = [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]
        if box is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), c, 2, cv2.LINE_AA)
        if len(pts) >= 4:
            p = np.asarray(pts[:4], dtype=np.float64)
            cv2.polylines(canvas, [p.astype(np.int32).reshape(-1, 1, 2)], True, c, 2, cv2.LINE_AA)
            for x, y in p:
                cv2.circle(canvas, (int(round(x)), int(round(y))), 4, (0, 255, 0), -1, cv2.LINE_AA)
                cv2.circle(canvas, (int(round(x)), int(round(y))), 4, c, 1, cv2.LINE_AA)

        if box is not None:
            x1, y1 = int(round(box[0])), int(round(box[1]))
            parts = [det["class_name"]]
            if det.get("color_name"):
                parts.append(det["color_name"])
            parts.append(f"{det['score']:.2f}")
            label = " ".join(parts)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            tx = int(np.clip(x1, 0, max(0, canvas.shape[1] - tw - 4)))
            ty = int(np.clip(y1, th + 6, canvas.shape[0] - 2))
            cv2.rectangle(canvas, (tx, ty - th - 6), (tx + tw + 4, ty), c, -1)
            cv2.putText(canvas, label, (tx + 2, ty - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def make_panel(img: np.ndarray, title: str, cell_w: int = 640, cell_h: int = 480, bar_h: int = 30) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(cell_w / w, cell_h / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((cell_h, cell_w, 3), 24, dtype=np.uint8)
    ox, oy = (cell_w - nw) // 2, (cell_h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    bar = np.full((bar_h, cell_w, 3), 40, dtype=np.uint8)
    cv2.putText(bar, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, canvas])


def make_grid(panels: list[np.ndarray], ncols: int = 3) -> np.ndarray:
    rows = []
    for i in range(0, len(panels), ncols):
        chunk = panels[i:i + ncols]
        while len(chunk) < ncols:
            chunk.append(np.zeros_like(panels[0]))
        rows.append(np.hstack(chunk))
    return np.vstack(rows)


# ---------------------------------------------------------------------------
# Preprocessing (each family follows its own repo exactly)
# ---------------------------------------------------------------------------

@dataclass
class BoxParams:
    scale: float
    pad_x: float
    pad_y: float


def _to_blob(canvas_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)


def preprocess_armor_ulm(img: np.ndarray, th: int, tw: int) -> tuple[np.ndarray, BoxParams]:
    """ultralytics LetterBox: gray 114, float dw/dh, round new shape."""
    h, w = img.shape[:2]
    r = min(tw / w, th / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (tw - nw) / 2.0, (th - nh) / 2.0
    left, top = int(round(dw - 0.1)), int(round(dh - 0.1))
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return _to_blob(canvas), BoxParams(r, dw, dh)


def preprocess_at(img: np.ndarray, th: int, tw: int) -> tuple[np.ndarray, BoxParams]:
    """Matches thirdparty/AT_NN_Detector/preview.py letterbox (fill 114, int pads)."""
    h, w = img.shape[:2]
    r = min(tw / w, th / h)
    nw, nh = int(w * r), int(h * r)
    left, top = (tw - nw) // 2, (th - nh) // 2
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return _to_blob(canvas), BoxParams(r, float(left), float(top))


def preprocess_nn(img: np.ndarray, th: int, tw: int) -> tuple[np.ndarray, BoxParams]:
    """Matches NNdeployment preProcessImage: fill 124, round new shape, int pads."""
    h, w = img.shape[:2]
    r = min(th / h, tw / w)
    nw = min(tw, int(round(w * r)))
    nh = min(th, int(round(h * r)))
    px, py = (tw - nw) // 2, (th - nh) // 2
    canvas = np.full((th, tw, 3), 124, dtype=np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return _to_blob(canvas), BoxParams(r, float(px), float(py))


# ---------------------------------------------------------------------------
# Decoding / NMS helpers
# ---------------------------------------------------------------------------

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _round_det(det: dict) -> dict:
    out = dict(det)
    if out.get("box") is not None:
        out["box"] = [round(float(v), 2) for v in out["box"]]
    out["score"] = round(float(out["score"]), 4)
    out["keypoints"] = [[round(float(x), 2), round(float(y), 2)] for x, y in out["keypoints"]]
    return out


def _rect_xywh_from_points(pts: np.ndarray) -> list[float]:
    r = cv2.boundingRect(np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2))
    return [float(r[0]), float(r[1]), float(r[0] + r[2]), float(r[1] + r[3])]


def _cv_nms(boxes_xyxy: list[list[float]], scores: list[float], conf: float, nms: float) -> list[int]:
    if not boxes_xyxy:
        return []
    boxes = []
    for x1, y1, x2, y2 in boxes_xyxy:
        boxes.append([float(x1), float(y1), max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))])
    idx = cv2.dnn.NMSBoxes(np.asarray(boxes, dtype=np.float32),
                           np.asarray(scores, dtype=np.float32),
                           float(conf), float(nms))
    if idx is None or len(idx) == 0:
        return []
    return [int(i) for i in np.asarray(idx).reshape(-1)]


def _nms_xyxy_iter(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou <= iou_thres]
    return keep


def decode_armor_ulm(out: np.ndarray, img_w: int, img_h: int, bp: BoxParams, conf: float) -> list[dict]:
    pred = np.asarray(out[0]).T  # (A, 26)
    cls_prob = pred[:, 4:11]
    scores = cls_prob.max(axis=1)
    cls_ids = cls_prob.argmax(axis=1)
    mask = scores >= conf
    pred, scores, cls_ids = pred[mask], scores[mask], cls_ids[mask]
    if scores.size == 0:
        return []

    box = pred[:, :4]
    cx, cy, bw, bh = box[:, 0], box[:, 1], box[:, 2], box[:, 3]
    x1 = (cx - bw / 2 - bp.pad_x) / bp.scale
    y1 = (cy - bh / 2 - bp.pad_y) / bp.scale
    x2 = (cx + bw / 2 - bp.pad_x) / bp.scale
    y2 = (cy + bh / 2 - bp.pad_y) / bp.scale
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    kpts = pred[:, 11:23].reshape(-1, 4, 3).copy()
    kpts[..., 0] = (kpts[..., 0] - bp.pad_x) / bp.scale
    kpts[..., 1] = (kpts[..., 1] - bp.pad_y) / bp.scale
    kpts[..., 2] = np.clip(_sigmoid(kpts[..., 2]), 0.0, 1.0)

    color_ids = _sigmoid(pred[:, 23:26]).argmax(axis=1)  # ONNX stores raw logits

    # per-class NMS, IoU 0.5
    keep = []
    for c in np.unique(cls_ids):
        idx = np.where(cls_ids == c)[0]
        sel = _nms_xyxy_iter(boxes[idx], scores[idx], 0.5)
        keep.extend(idx[sel].tolist())
    keep = sorted(keep, key=lambda i: float(scores[i]), reverse=True)

    # containment suppression: IoMin = inter / min(area) >= 0.6 -> drop lower score
    areas = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
    final = []
    for i in keep:
        suppressed = False
        for j in final:
            xx1 = max(boxes[i, 0], boxes[j, 0])
            yy1 = max(boxes[i, 1], boxes[j, 1])
            xx2 = min(boxes[i, 2], boxes[j, 2])
            yy2 = min(boxes[i, 3], boxes[j, 3])
            inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
            if inter / max(min(areas[i], areas[j]), 1e-9) >= 0.6:
                suppressed = True
                break
        if not suppressed:
            final.append(i)

    dets = []
    for i in final:
        cid = int(cls_ids[i])
        col = int(color_ids[i])
        dets.append(_round_det(dict(
            kind="armor",
            box=boxes[i].tolist(),
            score=float(scores[i]),
            class_id=cid,
            class_name=ARMOR_ULM_VEHICLES[cid] if cid < len(ARMOR_ULM_VEHICLES) else f"cls{cid}",
            color_id=col,
            color_name=ARMOR_ULM_COLORS[col] if col < len(ARMOR_ULM_COLORS) else f"c{col}",
            keypoints=kpts[i, :, :2].tolist(),
            keypoint_conf=[round(float(v), 4) for v in kpts[i, :, 2]],
        )))
    return dets


def decode_at(out: np.ndarray, img_w: int, img_h: int, bp: BoxParams, conf: float) -> list[dict]:
    arr = np.asarray(out[0])  # (30, 18)
    dets = []
    for d in arr:
        if np.all(d == 0):
            break
        score = float(d[4])
        if score < conf:
            continue
        x1 = (float(d[0]) - bp.pad_x) / bp.scale
        y1 = (float(d[1]) - bp.pad_y) / bp.scale
        x2 = (float(d[2]) - bp.pad_x) / bp.scale
        y2 = (float(d[3]) - bp.pad_y) / bp.scale
        cid = int(round(float(d[5])))
        color_scores = np.asarray(d[6:10], dtype=np.float64)
        col = int(np.argmax(color_scores))
        kpts = np.asarray(d[10:18], dtype=np.float64).reshape(4, 2)
        kpts[:, 0] = (kpts[:, 0] - bp.pad_x) / bp.scale
        kpts[:, 1] = (kpts[:, 1] - bp.pad_y) / bp.scale
        dets.append(_round_det(dict(
            kind="armor",
            box=[x1, y1, x2, y2],
            score=score,
            class_id=cid,
            class_name=AT_NAMES[cid] if 0 <= cid < len(AT_NAMES) else f"cls{cid}",
            color_id=col,
            color_name=AT_COLORS[col],
            keypoints=kpts.tolist(),
            color_scores=[round(float(v), 4) for v in color_scores],
        )))
    return dets


def decode_v5(out: np.ndarray, img_w: int, img_h: int, bp: BoxParams, conf: float) -> list[dict]:
    arr = np.asarray(out[0], dtype=np.float64)  # (25200, 22)
    raw_conf = arr[:, 8]
    raw_thr = np.log(conf / (1.0 - conf)) if 0.0 < conf < 1.0 else -1e9
    mask = raw_conf >= raw_thr
    if not np.any(mask):
        return []
    arr = arr[mask]
    probs = _sigmoid(arr[:, 8])
    cls_ids = arr[:, 13:22].argmax(axis=1)
    color_ids = arr[:, 9:13].argmax(axis=1)
    keep_color = color_ids != 3  # ignore purple, same as NNdeployment

    pts_all = arr[:, 0:8].reshape(-1, 4, 2).copy()
    pts_all[:, :, 0] = (pts_all[:, :, 0] - bp.pad_x) / bp.scale
    pts_all[:, :, 1] = (pts_all[:, :, 1] - bp.pad_y) / bp.scale

    cand = []
    for i in range(len(arr)):
        if not keep_color[i]:
            continue
        pts = pts_all[i]
        if np.any(pts[:, 0] < 0) or np.any(pts[:, 0] > img_w) or np.any(pts[:, 1] < 0) or np.any(pts[:, 1] > img_h):
            continue
        cand.append((i, _rect_xywh_from_points(pts), float(probs[i])))

    sel = _cv_nms([c[1] for c in cand], [c[2] for c in cand], conf, 0.2)
    dets = []
    for k in sel:
        i, box, score = cand[k]
        cid = int(cls_ids[i])
        col = int(color_ids[i])
        dets.append(_round_det(dict(
            kind="armor",
            box=box,
            score=score,
            class_id=cid,
            class_name=NN_ARMOR_NAMES[cid],
            color_id=col,
            color_name=NN_ARMOR_COLORS[col],
            keypoints=pts_all[i].tolist(),
        )))
    return dets


def decode_v8_armor(out: np.ndarray, img_w: int, img_h: int, bp: BoxParams, conf: float) -> list[dict]:
    arr = np.asarray(out[0], dtype=np.float64).T  # (6300, 21)
    cls_scores = arr[:, 4:13]
    scores = cls_scores.max(axis=1)
    cls_ids = cls_scores.argmax(axis=1)
    color_ids = arr[:, 0:4].argmax(axis=1)
    mask = (scores >= conf) & (color_ids != 3)  # ignore purple
    if not np.any(mask):
        return []
    arr, scores, cls_ids, color_ids = arr[mask], scores[mask], cls_ids[mask], color_ids[mask]

    kpts = arr[:, 13:21].reshape(-1, 4, 2).copy()
    kpts[:, :, 0] = (kpts[:, :, 0] - bp.pad_x) / bp.scale
    kpts[:, :, 1] = (kpts[:, :, 1] - bp.pad_y) / bp.scale

    cand = []
    for i in range(len(arr)):
        pts = kpts[i]
        if np.any(pts[:, 0] < 0) or np.any(pts[:, 0] > img_w) or np.any(pts[:, 1] < 0) or np.any(pts[:, 1] > img_h):
            continue
        cand.append((i, _rect_xywh_from_points(pts), float(scores[i])))

    sel = _cv_nms([c[1] for c in cand], [c[2] for c in cand], conf, 0.2)
    dets = []
    for k in sel:
        i, box, score = cand[k]
        cid = int(cls_ids[i])
        col = int(color_ids[i])
        dets.append(_round_det(dict(
            kind="armor",
            box=box,
            score=score,
            class_id=cid,
            class_name=NN_ARMOR_NAMES[cid],
            color_id=col,
            color_name=NN_ARMOR_COLORS[col],
            keypoints=kpts[i].tolist(),
        )))
    return dets


def decode_rune(out: np.ndarray, img_w: int, img_h: int, bp: BoxParams, conf: float) -> list[dict]:
    arr = np.asarray(out[0], dtype=np.float64).T  # (6300, 18)
    cls_scores = arr[:, 0:3]
    scores = cls_scores.max(axis=1)
    cls_ids = cls_scores.argmax(axis=1)
    kpt_confs = arr[:, 5:18:3]  # columns 5,8,11,14,17
    mask = (scores >= conf) & ((kpt_confs > 0.8).sum(axis=1) >= 3)
    if not np.any(mask):
        return []

    arr, scores, cls_ids = arr[mask], scores[mask], cls_ids[mask]
    kpts = arr[:, 3:18].reshape(-1, 5, 3).copy()
    kpts[:, :, 0] = (kpts[:, :, 0] - bp.pad_x) / bp.scale
    kpts[:, :, 1] = (kpts[:, :, 1] - bp.pad_y) / bp.scale

    # bounds check + center distance NMS (100 px, /3 for big rune; groups: class<2 together, class==2 separate)
    cand = []
    for i in range(len(arr)):
        pts = kpts[i, :, :2]
        if np.any(pts[:, 0] < 0) or np.any(pts[:, 0] > img_w) or np.any(pts[:, 1] < 0) or np.any(pts[:, 1] > img_h):
            continue
        center = (pts[0] + pts[1] + pts[3] + pts[4]) / 4.0
        cand.append((i, center, float(scores[i]), int(cls_ids[i]), pts))

    order = sorted(range(len(cand)), key=lambda k: cand[k][2], reverse=True)
    suppressed = [False] * len(cand)
    kept = []
    for a_pos, ia in enumerate(order):
        if suppressed[ia]:
            continue
        kept.append(ia)
        ci = cand[ia]
        for ib in order[a_pos + 1:]:
            if suppressed[ib]:
                continue
            cb = cand[ib]
            same_group = (ci[3] < 2 and cb[3] < 2) or (ci[3] == 2 and cb[3] == 2)
            if not same_group:
                continue
            dist_thr = 100.0 / 3.0 if ci[3] == 2 else 100.0
            if float(np.sum((ci[1] - cb[1]) ** 2)) < dist_thr * dist_thr:
                suppressed[ib] = True

    dets = []
    for k in kept:
        i, center, score, cid, pts = cand[k]
        dets.append(_round_det(dict(
            kind="rune",
            box=_rect_xywh_from_points(pts),
            score=score,
            class_id=cid,
            class_name=NN_RUNE_NAMES[cid],
            color_id=None,
            color_name=None,
            keypoints=pts.tolist(),
        )))
    return dets


# ---------------------------------------------------------------------------
# Model runners
# ---------------------------------------------------------------------------

class Runner:
    def __init__(self, spec: ModelSpec, conf: float, threads: int = 4):
        self.spec = spec
        self.conf = conf
        self.kind = spec.kind
        self.ort_sess = None
        self.ov_compiled = None
        self.ov_output = None
        self.input_name = None
        self.hw = spec.input_hw

        if spec.kind == "v5":
            import openvino as ov
            core = ov.Core()
            model = core.read_model(str(spec.path))
            shape = list(model.inputs[0].get_shape())
            self.hw = (int(shape[2]), int(shape[3]))
            self.ov_compiled = core.compile_model(model, "CPU")
            self.ov_output = self.ov_compiled.output(0)
        else:
            if ort is None:
                raise RuntimeError("onnxruntime is not installed. Run: pip install onnxruntime 'numpy<2'")
            # All 9 sessions are kept alive at once. With default settings every
            # session spawns a full-width spinning thread pool, which makes the
            # sessions fight over CPU cores (100-400 ms per tiny model). Limit
            # threads and disable busy spinning so each model stays at ~15-40 ms.
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, int(threads))
            so.inter_op_num_threads = 1
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            so.add_session_config_entry("session.inter_op.allow_spinning", "0")
            self.ort_sess = ort.InferenceSession(str(spec.path), sess_options=so,
                                                 providers=["CPUExecutionProvider"])
            inp = self.ort_sess.get_inputs()[0]
            self.input_name = inp.name
            if self.hw is None:
                self.hw = (int(inp.shape[2]), int(inp.shape[3]))

    def infer(self, img: np.ndarray) -> tuple[list[dict], float]:
        th, tw = self.hw
        t0 = time.perf_counter()
        if self.kind == "armor_ulm":
            blob, bp = preprocess_armor_ulm(img, th, tw)
            out = self.ort_sess.run(None, {self.input_name: blob})[0]
            dets = decode_armor_ulm(out, img.shape[1], img.shape[0], bp, self.conf)
        elif self.kind == "at":
            blob, bp = preprocess_at(img, th, tw)
            out = self.ort_sess.run(None, {self.input_name: blob})[0]
            dets = decode_at(out, img.shape[1], img.shape[0], bp, self.conf)
        elif self.kind == "v5":
            blob, bp = preprocess_nn(img, th, tw)
            res = self.ov_compiled(blob)
            out = np.asarray(res[self.ov_output])
            dets = decode_v5(out, img.shape[1], img.shape[0], bp, self.conf)
        elif self.kind == "v8_armor":
            blob, bp = preprocess_nn(img, th, tw)
            out = self.ort_sess.run(None, {self.input_name: blob})[0]
            dets = decode_v8_armor(out, img.shape[1], img.shape[0], bp, self.conf)
        elif self.kind == "rune":
            blob, bp = preprocess_nn(img, th, tw)
            out = self.ort_sess.run(None, {self.input_name: blob})[0]
            dets = decode_rune(out, img.shape[1], img.shape[0], bp, self.conf)
        else:
            raise ValueError(f"unknown kind: {self.kind}")
        return dets, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def collect_images(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    seen = set()
    for raw in inputs:
        p = Path(raw).expanduser()
        if p.is_dir():
            cands = sorted(q for q in p.rglob("*") if q.is_file() and q.suffix.lower() in IMG_EXTS)
        elif p.is_file():
            cands = [p]
        else:
            print(f"[warn] input not found: {p}", file=sys.stderr)
            continue
        for q in cands:
            rp = q.resolve()
            if rp not in seen:
                seen.add(rp)
                files.append(q)
    return files


def select_models(patterns: str | None) -> list[ModelSpec]:
    if not patterns:
        return list(MODELS)
    keys = [k.strip() for k in patterns.split(",") if k.strip()]
    selected = []
    for spec in MODELS:
        if any(k == spec.key or k in spec.key or k in spec.title for k in keys):
            selected.append(spec)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run all thirdparty armor/rune models on your own images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("inputs", nargs="+", help="image files or directories")
    parser.add_argument("--out", default=str(ROOT / "outputs" / "recognize"),
                        help="output directory")
    parser.add_argument("--conf", type=float, default=None,
                        help="override confidence threshold for every model "
                             "(defaults: armor-ulm/AT 0.25, NN models 0.5)")
    parser.add_argument("--models", default=None,
                        help="comma separated keys/titles to run (default: all). "
                             "Keys: " + ", ".join(m.key for m in MODELS))
    parser.add_argument("--ncols", type=int, default=3, help="grid columns")
    parser.add_argument("--no-grid", action="store_true", help="do not write grid.jpg")
    parser.add_argument("--cell-width", type=int, default=640, help="grid cell width")
    parser.add_argument("--cell-height", type=int, default=480, help="grid cell height")
    parser.add_argument("--threads", type=int, default=4,
                        help="ONNX Runtime intra-op threads per model (all models share the CPU)")
    args = parser.parse_args()

    images = collect_images(args.inputs)
    if not images:
        print("[error] no input images found", file=sys.stderr)
        return 1

    specs = select_models(args.models)
    if not specs:
        print("[error] no models matched --models; available: " + ", ".join(m.key for m in MODELS), file=sys.stderr)
        return 1

    missing = [s for s in specs if not s.path.exists()]
    for s in missing:
        print(f"[warn] model file not found, skipping: {s.key} -> {s.path}", file=sys.stderr)
    specs = [s for s in specs if s.path.exists()]
    if not specs:
        return 1

    runners: list[Runner] = []
    for spec in specs:
        conf = args.conf if args.conf is not None else spec.conf
        try:
            runner = Runner(spec, conf, threads=args.threads)
            # Warm up once so the first reported image is not paying lazy-init cost.
            th, tw = runner.hw
            runner.infer(np.full((th, tw, 3), 114, dtype=np.uint8))
            runners.append(runner)
            print(f"[load] {spec.key:<24} conf={conf} input={runner.hw[0]}x{runner.hw[1]}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] failed to load {spec.key}: {exc}", file=sys.stderr)

    if not runners:
        print("[error] no model could be loaded", file=sys.stderr)
        return 1

    out_root = Path(args.out).expanduser()
    summary = {"run": {"images": [], "models": [r.spec.key for r in runners]}}
    used_dirs: dict[str, int] = {}

    for img_path in images:
        img = imread_unicode(img_path)
        if img is None:
            print(f"[warn] cannot read image, skipping: {img_path}", file=sys.stderr)
            continue
        h, w = img.shape[:2]
        stem = img_path.stem
        n = used_dirs.get(stem, 0)
        used_dirs[stem] = n + 1
        dir_name = stem if n == 0 else f"{stem}_{n}"
        save_dir = out_root / dir_name
        save_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== {img_path}  ({w}x{h}) -> {save_dir}")
        img_entry = {"path": str(img_path), "width": w, "height": h, "models": {}}
        panels = []
        for runner in runners:
            dets, ms = runner.infer(img)
            vis = draw_detections(img, dets, runner.kind)
            imwrite_unicode(save_dir / f"{runner.spec.key}.jpg", vis)
            img_entry["models"][runner.spec.key] = {
                "title": runner.spec.title,
                "conf": runner.conf,
                "elapsed_ms": round(ms, 2),
                "count": len(dets),
                "detections": dets,
            }
            title = f"{runner.spec.title} | {len(dets)} dets | {ms:.0f} ms"
            panels.append(make_panel(vis, title, args.cell_width, args.cell_height))
            brief = ", ".join(
                f"{d['class_name']}{'/' + d['color_name'] if d.get('color_name') else ''}:{d['score']:.2f}"
                for d in dets[:4]
            )
            if len(dets) > 4:
                brief += f", ... (+{len(dets) - 4})"
            print(f"  {runner.spec.key:<24} {len(dets):>3} dets  {ms:7.1f} ms  {brief}")

        if not args.no_grid:
            grid = make_grid(panels, max(1, args.ncols))
            imwrite_unicode(save_dir / "grid.jpg", grid)
        summary["run"]["images"].append(img_entry)

    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "summary.json"
    summary_path.write_text(__import__("json").dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[done] {len(summary['run']['images'])} image(s) processed with {len(runners)} model(s)")
    print(f"[done] results: {out_root}")
    print(f"[done] detections json: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
