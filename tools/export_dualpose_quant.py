#!/usr/bin/env python3
"""Export DualPose checkpoints with quantization-friendly raw multi-scale heads.

Why this exists (Jetson TensorRT, Intel CPU/iGPU OpenVINO, NPU / RKNN):
  The stock DualPoseHead._inference() concatenates 5 incompatible scales into a
  single tensor (1, 26, 8400):
    [0:4]   decoded box pixels      ~ [1, 640]
    [4:11]  vehicle class probs     ~ [0, 1]      (sigmoid)
    [11:23] decoded kpt xy + vis    ~ [-67, 671] & [0, 1] interleaved
    [23:26] color logits            ~ [-8, 11]    (raw logit)
  Under per-tensor INT8, cls & kpt_vis collapse to 1 unique level and kpt_xy loses
  ~1.3 px precision.

This wrapper stays strictly outside thirdparty/ and requires NO retraining.
It exports 12 separate 4D NCHW raw head tensors (P3/P4/P5 x {box, cls, kpt, col}),
moving DFL, anchor/stride decode, and concat into C++/host post-processing:
  box_p{3,4,5}: (1, 64, H, W)  raw DFL logits (4 sides x 16 bins)
  cls_p{3,4,5}: (1,  7, H, W)  raw vehicle logits (or cls_prob_p{3,4,5} w/ --cls-sigmoid)
  kpt_p{3,4,5}: (1, 12, H, W)  raw keypoint (dx, dy, vis_logit) x 4
  col_p{3,4,5}: (1,  3, H, W)  raw color logits (0=R, 1=B, 2=G)

Usage:
  python3 tools/export_dualpose_quant.py \
    --pt assets/PlanA3f_8000_MuSGD_best.pt \
    --out-dir deploy/models/PlanA3f_8000_raw12 \
    --verify-video thirdparty/26_NNDeployment_Lib_and_Detection_Models/测试视频/装甲板.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

import zero_shot_3d_eval as zse  # noqa: E402
from eval_gray_video_bench import letterbox  # noqa: E402

STRIDES = (8, 16, 32)


class RawDualPoseWrapper(nn.Module):
    """Wraps a fused/eval DualPoseModel to emit 12 separate raw 4D NCHW head tensors."""

    def __init__(self, model: nn.Module, cls_sigmoid: bool = False):
        super().__init__()
        self.model = model
        self.cls_sigmoid = cls_sigmoid
        head = model.model[-1]
        if not hasattr(head, "cv5"):
            raise ValueError(f"Expected DualPoseHead with cv5, got {type(head).__name__}")
        self.nl = int(head.nl)
        self.reg_max = int(head.reg_max)
        self.nc = int(head.nc)
        self.nc_color = int(head.nc_color)
        self.kpt_shape = tuple(int(v) for v in head.kpt_shape)
        self.head_f = head.f

    def output_names(self) -> list[str]:
        cls_key = "cls_prob" if self.cls_sigmoid else "cls"
        names: list[str] = []
        for i in range(self.nl):
            lvl = i + 3
            names.extend([f"box_p{lvl}", f"{cls_key}_p{lvl}", f"kpt_p{lvl}", f"col_p{lvl}"])
        return names

    def forward(self, x: torch.Tensor):
        saved: list[torch.Tensor | None] = []
        save_set = set(self.model.save)
        for layer in self.model.model[:-1]:
            if layer.f != -1:
                if isinstance(layer.f, int):
                    li = saved[layer.f]
                else:
                    li = [x if j == -1 else saved[j] for j in layer.f]
            else:
                li = x
            x = layer(li)
            saved.append(x if layer.i in save_set else None)

        head = self.model.model[-1]
        feats = [x if j == -1 else saved[j] for j in self.head_f]
        outs: list[torch.Tensor] = []
        for i, feat in enumerate(feats):
            box = head.cv2[i](feat)
            cls = head.cv3[i](feat)
            if self.cls_sigmoid:
                cls = torch.sigmoid(cls)
            kpt = head.cv4[i](feat)
            col = head.cv5[i](feat)
            outs.extend([box, cls, kpt, col])
        return tuple(outs)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax_np(x: np.ndarray, axis: int) -> np.ndarray:
    xm = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(xm)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def decode_raw12_to_concat(
    raw_outs: list[np.ndarray],
    reg_max: int = 16,
    strides: tuple[int, ...] = STRIDES,
    cls_is_sigmoid: bool = False,
) -> np.ndarray:
    """Reference NumPy decoder: 12 raw NCHW tensors -> legacy (26, 8400) layout."""
    assert len(raw_outs) == 4 * len(strides), f"Expected {4 * len(strides)} outputs, got {len(raw_outs)}"
    bins = np.arange(reg_max, dtype=np.float32)
    parts = []
    for i, stride in enumerate(strides):
        box_r, cls_r, kpt_r, col_r = (np.asarray(raw_outs[4 * i + k], dtype=np.float32)[0] for k in range(4))
        _, gh, gw = box_r.shape
        gy, gx = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
        ax = (gx + 0.5).reshape(-1)
        ay = (gy + 0.5).reshape(-1)

        # DFL: (4, reg_max, A)
        b = box_r.reshape(4, reg_max, -1)
        b_prob = _softmax_np(b, axis=1)
        dist = np.tensordot(bins, b_prob, axes=([0], [1]))  # (4, A)
        x1 = (ax - dist[0]) * stride
        y1 = (ay - dist[1]) * stride
        x2 = (ax + dist[2]) * stride
        y2 = (ay + dist[3]) * stride
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = x2 - x1
        bh = y2 - y1
        box_dec = np.stack([cx, cy, bw, bh], axis=0)

        cls_f = cls_r.reshape(cls_r.shape[0], -1)
        cls_p = cls_f if cls_is_sigmoid else _sigmoid_np(cls_f)

        kpt_f = kpt_r.reshape(4, 3, -1)
        kpt_out = np.empty_like(kpt_f)
        kpt_out[:, 0, :] = (kpt_f[:, 0, :] * 2.0 + gx.reshape(-1)) * stride
        kpt_out[:, 1, :] = (kpt_f[:, 1, :] * 2.0 + gy.reshape(-1)) * stride
        kpt_out[:, 2, :] = _sigmoid_np(kpt_f[:, 2, :])
        kpt_dec = kpt_out.reshape(12, -1)

        col_p = _sigmoid_np(col_r.reshape(col_r.shape[0], -1))
        parts.append(np.concatenate([box_dec, cls_p, kpt_dec, col_p], axis=0))
    return np.concatenate(parts, axis=1)


def _sim_int8(arr: np.ndarray, pct_clip: float | None = None) -> tuple[np.ndarray, float]:
    if pct_clip is None:
        lo, hi = float(arr.min()), float(arr.max())
    else:
        lo = float(np.percentile(arr, 100.0 - pct_clip))
        hi = float(np.percentile(arr, pct_clip))
    scale = max(hi - lo, 1e-8) / 255.0
    q = np.clip(np.round((np.clip(arr, lo, hi) - lo) / scale), 0.0, 255.0) * scale + lo
    return q.astype(np.float32), scale


def run_int8_comparison(
    ref_concat: np.ndarray,
    raw_outs_list: list[list[np.ndarray]],
    cls_is_sigmoid: bool,
    score_thresh: float = 0.25,
) -> None:
    """Compare simulated INT8 output degradation: legacy concat vs raw12 (minmax & p99.9)."""
    raw_cat = [np.concatenate([f[k] for f in raw_outs_list], axis=0) for k in range(len(raw_outs_list[0]))]
    q_mm_params = [(_sim_int8(a, None)[1], float(a.min()), float(a.max())) for a in raw_cat]
    q_p_params = [
        (
            _sim_int8(a, 99.9)[1],
            float(np.percentile(a, 0.1)),
            float(np.percentile(a, 99.9)),
        )
        for a in raw_cat
    ]

    # Pick frame 0 for concrete detection delta
    r0 = raw_outs_list[0]
    ref_cls_max = ref_concat[4:11].max(axis=0)
    mask = ref_cls_max >= score_thresh
    n_pos = int(mask.sum())
    print(f"\n=== Simulated Output INT8 Impact (frame 0, {n_pos} anchors >= {score_thresh}) ===")

    # 1. Legacy single concat [0:26]
    leg_q, leg_step = _sim_int8(ref_concat, None)
    _print_delta("legacy concat (minmax)", ref_concat, leg_q, mask, leg_step)

    # 2. Raw12 minmax
    r0_mm = []
    for a, (sc, lo, hi) in zip(r0, q_mm_params):
        r0_mm.append(np.clip(np.round((np.clip(a, lo, hi) - lo) / sc), 0.0, 255.0) * sc + lo)
    dec_mm = decode_raw12_to_concat(r0_mm, cls_is_sigmoid=cls_is_sigmoid)
    _print_delta(f"raw12{'+sig' if cls_is_sigmoid else ''} (minmax)", ref_concat, dec_mm, mask)

    # 3. Raw12 p99.9 percentile calibration
    r0_p = []
    for a, (sc, lo, hi) in zip(r0, q_p_params):
        r0_p.append(np.clip(np.round((np.clip(a, lo, hi) - lo) / sc), 0.0, 255.0) * sc + lo)
    dec_p = decode_raw12_to_concat(r0_p, cls_is_sigmoid=cls_is_sigmoid)
    _print_delta(f"raw12{'+sig' if cls_is_sigmoid else ''} (p99.9 calib)", ref_concat, dec_p, mask)


def _print_delta(label: str, ref: np.ndarray, q: np.ndarray, mask: np.ndarray, step: float | None = None) -> None:
    if mask.sum() == 0:
        print(f"  {label:28s}: no anchors above thresh")
        return
    box_err = np.max(np.abs(ref[:4, mask] - q[:4, mask]))
    kxy_idx = [11, 12, 14, 15, 17, 18, 20, 21]
    kvis_idx = [13, 16, 19, 22]
    kxy_err = np.max(np.abs(ref[kxy_idx][:, mask] - q[kxy_idx][:, mask]))
    kvis_err = np.max(np.abs(ref[kvis_idx][:, mask] - q[kvis_idx][:, mask]))
    cls_err = np.max(np.abs(ref[4:11][:, mask] - q[4:11][:, mask]))
    col_flip = int(np.sum(np.argmax(ref[23:26, mask], axis=0) != np.argmax(q[23:26, mask], axis=0)))
    cls_flip = int(np.sum(np.argmax(ref[4:11, mask], axis=0) != np.argmax(q[4:11, mask], axis=0)))
    extra = f" step={step:.3f}" if step is not None else ""
    print(
        f"  {label:28s}:{extra} box_max={box_err:.3f}px kpt_max={kxy_err:.3f}px "
        f"vis_max={kvis_err:.4f} cls_max={cls_err:.4f} cls_flip={cls_flip} col_flip={col_flip}"
    )


def load_frames(video_path: Path, imgsz: int, max_frames: int = 8) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 100)
    step = max(1, total // max(max_frames, 1))
    out = []
    for fi in range(0, min(total, step * max_frames), step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        im, _, _, _ = letterbox(frame, imgsz, 114)
        out.append(im[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        if len(out) >= max_frames:
            break
    cap.release()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Export quantization-friendly raw12 DualPose OpenVINO/ONNX models.")
    ap.add_argument("--pt", required=True, help="Path to DualPose .pt checkpoint")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--name", default="", help="Base filename (defaults to out-dir name)")
    ap.add_argument("--imgsz", type=int, default=640, help="Static square input size")
    ap.add_argument("--cls-sigmoid", action="store_true", help="Apply sigmoid to cls_p{3,4,5} at graph exit")
    ap.add_argument("--onnx", action="store_true", help="Also export static ONNX (requires onnx package)")
    ap.add_argument("--no-fp16", action="store_true", help="Save OpenVINO IR in FP32 instead of FP16")
    ap.add_argument("--verify-video", default="", help="Optional video path for parity + INT8 checks")
    ap.add_argument("--verify-frames", type=int, default=10, help="Frames to sample for INT8 range calibration")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name or out_dir.name

    YOLO, _, _ = zse.load_ultralytics_ulm()
    base_model = YOLO(args.pt).model.cpu().float().eval()
    try:
        base_model.fuse(verbose=False)
    except Exception:
        pass

    # Reference model using stock _inference path
    ref_model = YOLO(args.pt).model.cpu().float().eval()
    wrapper = RawDualPoseWrapper(base_model, cls_sigmoid=args.cls_sigmoid).eval()
    out_names = wrapper.output_names()
    example = torch.zeros(1, 3, args.imgsz, args.imgsz, dtype=torch.float32)

    with torch.no_grad():
        sample_raw = wrapper(example)
    print(f"Exporting {args.pt} -> {out_dir}/{stem}.xml (cls_sigmoid={args.cls_sigmoid})")
    for n, t in zip(out_names, sample_raw):
        print(f"  {n:12s}: {list(t.shape)}")

    # 1. OpenVINO IR export
    ov_model = ov.convert_model(wrapper, example_input=example, input=[1, 3, args.imgsz, args.imgsz])
    for i, n in enumerate(out_names):
        ov_model.outputs[i].get_tensor().set_names({n})
    ov_model.inputs[0].get_tensor().set_names({"images"})
    xml_path = out_dir / f"{stem}.xml"
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=not args.no_fp16)
    bin_mb = (out_dir / f"{stem}.bin").stat().st_size / (1024 * 1024)
    print(f"Saved OpenVINO IR: {xml_path} ({bin_mb:.2f} MB, fp16={not args.no_fp16})")

    # 2. Optional ONNX export (for TensorRT on Jetson, RKNN, etc.)
    if args.onnx:
        try:
            import onnx  # noqa: F401
        except ImportError:
            print("WARN: 'onnx' package not installed; skipping ONNX export (pip install onnx).")
        else:
            onnx_path = out_dir / f"{stem}.onnx"
            torch.onnx.export(
                wrapper,
                example,
                str(onnx_path),
                input_names=["images"],
                output_names=out_names,
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
            print(f"Saved ONNX: {onnx_path} ({onnx_path.stat().st_size / (1024 * 1024):.2f} MB)")

    # 3. Verify FP32/FP16 parity and simulate INT8 impact
    if args.verify_video:
        frames = load_frames(Path(args.verify_video), args.imgsz, max_frames=args.verify_frames)
        # Ensure we pick a frame with actual detections for parity
        ref_concats = []
        with torch.no_grad():
            for fr in frames:
                y = ref_model(torch.from_numpy(fr))
                ref_concats.append((y[0] if isinstance(y, (tuple, list)) else y)[0].numpy())
        best_i = int(np.argmax([c[4:11].max() for c in ref_concats]))
        frames.insert(0, frames.pop(best_i))
        ref_concats.insert(0, ref_concats.pop(best_i))

        cm = ov.Core().compile_model(str(xml_path), "CPU")
        ov_raw_all: list[list[np.ndarray]] = []
        for fr in frames:
            res = cm([fr])
            ov_raw_all.append([np.array(res[i]) for i in range(len(out_names))])

        dec0 = decode_raw12_to_concat(ov_raw_all[0], cls_is_sigmoid=args.cls_sigmoid)
        ref0 = ref_concats[0]
        pos = ref0[4:11].max(axis=0) >= 0.25
        top_idx = int(ref0[4:11].max(axis=0).argmax())
        print(f"\n=== OpenVINO vs PyTorch Parity (best frame, {int(pos.sum())} anchors >= 0.25, top_cls={ref0[4:11, top_idx].max():.4f}) ===")
        if pos.sum() > 0:
            box_diff = float(np.max(np.abs(ref0[:4, pos] - dec0[:4, pos])))
            kxy_idx = [11, 12, 14, 15, 17, 18, 20, 21]
            kxy_diff = float(np.max(np.abs(ref0[kxy_idx][:, pos] - dec0[kxy_idx][:, pos])))
            cls_diff = float(np.max(np.abs(ref0[4:11][:, pos] - dec0[4:11][:, pos])))
            col_diff = float(np.max(np.abs(ref0[23:26][:, pos] - dec0[23:26][:, pos])))
            print(f"  pos anchors max diff: box={box_diff:.4f}px kpt_xy={kxy_diff:.4f}px cls={cls_diff:.5f} col={col_diff:.5f}")
        print(
            f"  all anchors max diff: cls={float(np.max(np.abs(ref0[4:11] - dec0[4:11]))):.5f} "
            f"col={float(np.max(np.abs(ref0[23:26] - dec0[23:26]))):.5f}"
        )

        run_int8_comparison(ref0, ov_raw_all, cls_is_sigmoid=args.cls_sigmoid)

    print(
        "\n=== Cross-platform INT8 recipe ===\n"
        "  1. Jetson (TensorRT): trtexec --onnx=<stem>.onnx --int8 --calib=<cache> --saveEngine=<stem>_int8.engine\n"
        "     (optional: --layerPrecisions=/model.23/*:fp16 for max PnP accuracy; C++ decodes raw12)\n"
        "  2. Intel CPU/iGPU (OpenVINO NNCF): nncf.quantize(ov_model, calib_ds, preset=MIXED/PERFORMANCE)\n"
        "     (raw12 keeps separate scales per branch/stride; optionally ignore C2PSA Attention softmax if needed)\n"
        "  3. NPU (OpenVINO NPU / RKNN): static 640x640 raw12 with --cls-sigmoid if compiler uses min-max PTQ;\n"
        "     keep C2PSA Attention MatMul/Softmax in FP16 if your NPU drops accuracy on attention."
    )


if __name__ == "__main__":
    main()
