#!/usr/bin/env python3
"""Decoupled DualPose architecture (external module — leaves thirdparty/ untouched).

Architectural decoupling:
  1. Explicit `obj` branch (`cv_obj`, 1 channel BCE):
     ALL background negative supervision (fg_mask == False) lands strictly on `cv_obj`.
     Bias initialized to log(5 / (640 / stride)^2) so epoch 0 doesn't explode.
  2. Split `lit 7 classes vs off 7 classes` (`cv3_state`, 14-way CrossEntropy):
     - indices 0..6:  lit (red/blue) vehicle IDs 0..6
     - indices 7..13: off (gray_off) vehicle IDs 0..6
     Trained STRICTLY on positive anchors (fg_mask == True) — zero background gradient,
     zero neuron clash between bright LED plates and dark/specular unlit plates.
  3. Lit-only `color` branch (`cv5_lit_color`, 2-way CrossEntropy: 0=red, 1=blue):
     Trained STRICTLY on lit positive anchors (fg_mask == True & color < 2) — zero
     gray_off interference on the Red/Blue decision boundary.

Inference output contract (EXACT match to stock DualPoseHead, shape (B, 26, A)):
  [box(4), p_veh7(7), kpts(12), p_R(1), p_B(1), p_G(1)]
  where:
    p_obj      = sigmoid(obj)                                  (B, 1, A)
    p_state14  = softmax(state14, dim=1)                       (B, 14, A)
    p_lit      = p_state14[:, :7, :]                           (B, 7, A)
    p_off      = p_state14[:, 7:, :]                           (B, 7, A)
    p_veh7     = p_obj * (p_lit + p_off)                       (sum_v p_veh7 == p_obj)
    p_lit_mass = p_lit.sum(dim=1, keepdim=True)                (B, 1, A)
    p_off_mass = p_off.sum(dim=1, keepdim=True)                (B, 1, A)
    p_rb       = softmax(lit_color, dim=1)                     (B, 2, A)
    p_col3     = [p_lit_mass * p_rb[:, 0:1], p_lit_mass * p_rb[:, 1:2], p_off_mass]

Because the inference tensor contract matches DualPoseHead identically,
DualPoseValidator, eval_dualpose_full.py, and deploy/ C++ decoders work without edits.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from copy import copy
from pathlib import Path
from typing import Any

import hydra
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import zero_shot_3d_eval as zse  # noqa: E402

if "ultralytics" not in sys.modules:
    zse.load_ultralytics_ulm()

from ultralytics.models.yolo.pose.train import DualPoseTrainer  # noqa: E402
from ultralytics.models.yolo.pose.val import DualPoseValidator  # noqa: E402
from ultralytics.nn.modules.conv import Conv, DWConv  # noqa: E402
from ultralytics.nn.modules.head import DualPoseHead  # noqa: E402
from ultralytics.nn.tasks import DualPoseModel  # noqa: E402
from ultralytics.utils import RANK  # noqa: E402
from ultralytics.utils.loss import v8PoseLoss  # noqa: E402
from ultralytics.utils.tal import make_anchors  # noqa: E402


class DecoupledDualPoseHead(nn.Module):
    """Wrap a built DualPoseHead to decouple obj / state14(lit7+off7) / lit_color2."""

    def __init__(self, base: DualPoseHead, nc_vehicle: int = 7):
        super().__init__()
        self.nc = nc_vehicle              # external vehicle class contract (7)
        self.nc_state = nc_vehicle * 2    # 0..6 lit, 7..13 off
        self.nc_color = 3                 # external color contract (R, B, G)
        self.nc_lit_color = 2             # internal lit color head (R, B)
        self.nl = base.nl
        self.reg_max = base.reg_max
        self.no = base.no
        self.kpt_shape = base.kpt_shape
        self.nk = base.nk
        self.stride = base.stride
        self.f = base.f
        self.i = base.i
        self.type = base.type
        self.end2end = False
        self.dynamic = False
        self.export = False
        self.shape = None
        self.anchors = torch.empty(0)
        self.strides = torch.empty(0)

        # Reuse box, pose, and DFL branches verbatim from base DualPoseHead
        self.cv2 = base.cv2
        self.cv4 = base.cv4
        self.dfl = base.dfl
        self.decode_bboxes = base.decode_bboxes
        self.kpts_decode = base.kpts_decode

        # Infer input channel widths per FPN scale directly from cv2[i][0].conv.in_channels
        ch = [int(m[0].conv.in_channels) for m in self.cv2]
        c_obj = max(ch[0] // 4, 16)
        c_state = max(ch[0], self.nc_state)
        c_col = max(ch[0] // 4, 16)

        self.cv_obj = nn.ModuleList(
            nn.Sequential(Conv(x, c_obj, 3), Conv(c_obj, c_obj, 3), nn.Conv2d(c_obj, 1, 1)) for x in ch
        )
        # Mirror YOLO26n cv3 structure (DWConv+1x1 Conv, full 64ch width) so lit7/off7 has full digit capacity
        self.cv3_state = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConv(x, x, 3), Conv(x, c_state, 1)),
                nn.Sequential(DWConv(c_state, c_state, 3), Conv(c_state, c_state, 1)),
                nn.Conv2d(c_state, self.nc_state, 1),
            )
            for x in ch
        )
        self.cv5_lit_color = nn.ModuleList(
            nn.Sequential(Conv(x, c_col, 3), Conv(c_col, c_col, 3), nn.Conv2d(c_col, self.nc_lit_color, 1)) for x in ch
        )

        self.bias_init()

    def bias_init(self) -> None:
        """Initialize obj head bias low to match sparse objectness prior (~5 obj / img)."""
        for i in range(self.nl):
            s = float(self.stride[i].item()) if torch.is_tensor(self.stride[i]) else float(self.stride[i])
            self.cv2[i][-1].bias.data[:] = 2.0
            self.cv_obj[i][-1].bias.data[:] = math.log(5.0 / (640.0 / s) ** 2)
            self.cv3_state[i][-1].bias.data[:] = 0.0
            self.cv5_lit_color[i][-1].bias.data[:] = 0.0

    def _get_decode_boxes(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        shape = x["feats"][0].shape
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (a.transpose(0, 1) for a in make_anchors(x["feats"], self.stride, 0.5))
            self.shape = shape
        return self.decode_bboxes(self.dfl(x["boxes"]), self.anchors.unsqueeze(0)) * self.strides

    def _decode_kpts(self, kpts: torch.Tensor) -> torch.Tensor:
        ndim = self.kpt_shape[1]
        bs = kpts.shape[0]
        if self.export:
            y = kpts.view(bs, *self.kpt_shape, -1)
            a = (y[:, :, :2] * 2.0 + (self.anchors - 0.5)) * self.strides
            if ndim == 3:
                a = torch.cat((a, y[:, :, 2:3].sigmoid()), 2)
            return a.view(bs, self.nk, -1)
        y = kpts.clone()
        if ndim == 3:
            y[:, 2::ndim] = y[:, 2::ndim].sigmoid()
        y[:, 0::ndim] = (y[:, 0::ndim] * 2.0 + (self.anchors[0] - 0.5)) * self.strides
        y[:, 1::ndim] = (y[:, 1::ndim] * 2.0 + (self.anchors[1] - 0.5)) * self.strides
        return y

    def forward(self, x: list[torch.Tensor]):
        bs = x[0].shape[0]
        boxes = torch.cat([self.cv2[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], 2)
        obj = torch.cat([self.cv_obj[i](x[i]).view(bs, 1, -1) for i in range(self.nl)], 2)
        state14 = torch.cat([self.cv3_state[i](x[i]).view(bs, self.nc_state, -1) for i in range(self.nl)], 2)
        kpts = torch.cat([self.cv4[i](x[i]).view(bs, self.nk, -1) for i in range(self.nl)], 2)
        lit_color = torch.cat([self.cv5_lit_color[i](x[i]).view(bs, self.nc_lit_color, -1) for i in range(self.nl)], 2)
        preds = {
            "boxes": boxes,
            "obj": obj,
            "state14": state14,
            "kpts": kpts,
            "lit_color": lit_color,
            "feats": x,
        }
        if self.training:
            return preds
        y = self._inference(preds)
        return y if self.export else (y, preds)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        dbox = self._get_decode_boxes(x)
        dkpt = self._decode_kpts(x["kpts"])
        p_obj = x["obj"].sigmoid()                                # (B, 1, A)
        p_state14 = x["state14"].softmax(dim=1)                   # (B, 14, A)
        p_lit = p_state14[:, : self.nc, :]                        # (B, 7, A)
        p_off = p_state14[:, self.nc :, :]                        # (B, 7, A)
        p_veh7 = p_obj * (p_lit + p_off)                          # (B, 7, A), sum_v == p_obj
        p_lit_mass = p_lit.sum(dim=1, keepdim=True)               # (B, 1, A)
        p_off_mass = p_off.sum(dim=1, keepdim=True)               # (B, 1, A)
        p_rb = x["lit_color"].softmax(dim=1)                      # (B, 2, A)
        p_col3 = torch.cat([p_lit_mass * p_rb[:, :1, :], p_lit_mass * p_rb[:, 1:2, :], p_off_mass], dim=1)
        return torch.cat([dbox, p_veh7, dkpt, p_col3], dim=1)


class DecoupledDualPoseLoss(v8PoseLoss):
    """Strict decoupled loss:
      - Background anchors (fg_mask == False): ONLY obj_loss (1-ch BCE) fires!
      - Positive anchors   (fg_mask == True):  box, dfl, pose, kobj, obj, state14 CE
      - Lit positives      (color < 2):        lit_color2 CE (R vs B)
    """

    def __init__(self, model: torch.nn.Module, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk, tal_topk2)
        head = model.model[-1]
        self.nc_state = getattr(head, "nc_state", self.nc * 2)
        self.nc_color = getattr(head, "nc_color", 3)
        # Keep loss length = 7: (box, pose, kobj, obj, dfl, state, color)
        self.loss_names = ("box_loss", "pose_loss", "kobj_loss", "obj_loss", "dfl_loss", "state_loss", "color_loss")

    def loss(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> tuple:
        combined = batch["cls"].view(-1).float()
        color_gt = torch.div(combined, self.nc, rounding_mode="floor").view(-1, 1)
        veh_gt = torch.remainder(combined, self.nc).view(-1, 1)

        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
        pred_obj = preds["obj"].permute(0, 2, 1).contiguous()           # (B, A, 1)
        pred_state14 = preds["state14"].permute(0, 2, 1).contiguous()   # (B, A, 14)
        pred_lit_col = preds["lit_color"].permute(0, 2, 1).contiguous() # (B, A, 2)
        pred_kpts = preds["kpts"].permute(0, 2, 1).contiguous()

        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)
        dtype = pred_obj.dtype
        batch_size = pred_obj.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), veh_gt, batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        # TAL assignment uses detached joint marginal vehicle probability: p_obj * (p_lit + p_off)
        with torch.no_grad():
            p_state_det = pred_state14.detach().softmax(dim=-1)
            p_veh_det = (pred_obj.detach().sigmoid() * (p_state_det[..., : self.nc] + p_state_det[..., self.nc :])).clamp(0.0, 1.0)
        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            p_veh_det,
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = target_scores.sum().clamp_(min=1.0)
        # Single objectness target: 0 on ALL background anchors, IoU-aligned (0, 1] on positives
        target_obj = target_scores.sum(dim=-1, keepdim=True).clamp(0.0, 1.0).to(dtype)
        target_obj_sum = target_obj.sum().clamp_(min=1.0)

        loss = torch.zeros(7, device=self.device)  # box, pose, kobj, obj, dfl, state, color

        # 1. Objectness loss — ONLY term active on background anchors!
        loss[3] = F.binary_cross_entropy_with_logits(pred_obj, target_obj, reduction="sum") / target_obj_sum * self.hyp.cls

        # 2. Box & DFL loss (foreground only)
        b_loss, d_loss = self.bbox_loss(
            pred_distri,
            pred_bboxes,
            anchor_points,
            target_bboxes / stride_tensor,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride_tensor,
        )
        loss[0] = b_loss * self.hyp.box
        loss[4] = d_loss * self.hyp.dfl

        # 3. Pose & kobj loss (foreground only)
        pred_kpts_dec = self.kpts_decode(anchor_points, pred_kpts.view(batch_size, -1, *self.kpt_shape))
        if fg_mask.sum():
            keypoints = batch["keypoints"].to(self.device).float().clone()
            keypoints[..., 0] *= imgsz[1]
            keypoints[..., 1] *= imgsz[0]
            loss[1], loss[2] = self.calculate_keypoints_loss(
                fg_mask,
                target_gt_idx,
                keypoints,
                batch["batch_idx"].view(-1, 1),
                stride_tensor,
                target_bboxes,
                pred_kpts_dec,
            )
        else:
            loss[1] += pred_kpts_dec[..., :0].sum()
        loss[1] *= self.hyp.pose
        loss[2] *= self.hyp.kobj

        # 4. State14 CE (lit 0..6 vs off 7..13) & lit-only Color CE (R vs B) — ZERO background gradient!
        if fg_mask.sum():
            batch_idx = batch["batch_idx"].to(self.device).view(-1).long()
            color_flat = color_gt.to(self.device).view(-1).long()
            veh_flat = veh_gt.to(self.device).view(-1).long()
            num_gt = torch.bincount(batch_idx, minlength=batch_size)
            max_gt = int(num_gt.max().item())
            offsets = torch.cat(
                [torch.zeros(1, dtype=torch.long, device=self.device), torch.cumsum(num_gt, 0)[:-1]]
            )
            within = torch.arange(len(batch_idx), device=self.device) - offsets[batch_idx]

            color_mat = torch.zeros(batch_size, max_gt, dtype=torch.long, device=self.device)
            veh_mat = torch.zeros(batch_size, max_gt, dtype=torch.long, device=self.device)
            color_mat[batch_idx, within] = color_flat
            veh_mat[batch_idx, within] = veh_flat

            idx_clamped = target_gt_idx.long().clamp(0, max_gt - 1)
            target_color = color_mat.gather(1, idx_clamped)[fg_mask].view(-1)
            target_veh = veh_mat.gather(1, idx_clamped)[fg_mask].view(-1)
            is_off = (target_color == 2).long()
            target_state14 = is_off * self.nc + target_veh

            loss[5] = F.cross_entropy(pred_state14[fg_mask], target_state14) * self.hyp.cls

            lit_mask = target_color < 2
            if lit_mask.any():
                loss[6] = F.cross_entropy(pred_lit_col[fg_mask][lit_mask], target_color[lit_mask]) * self.hyp.cls
            else:
                loss[6] += pred_lit_col[..., :0].sum()
        else:
            loss[5] += pred_state14[..., :0].sum()
            loss[6] += pred_lit_col[..., :0].sum()

        return loss * batch_size, dict(zip(self.loss_names, loss.detach()))


class DecoupledDualPoseModel(DualPoseModel):
    """DualPoseModel subclass swapping DualPoseHead -> DecoupledDualPoseHead."""

    def __init__(
        self,
        cfg: str = "armor-dual-pose.yaml",
        ch: int = 3,
        nc: int | None = None,
        data_kpt_shape: tuple | None = (None, None),
        verbose: bool = True,
    ):
        super().__init__(cfg=cfg, ch=ch, nc=nc, data_kpt_shape=data_kpt_shape, verbose=verbose)
        old_head = self.model[-1]
        nc_veh = int(old_head.nc if nc is None else nc)
        self.model[-1] = DecoupledDualPoseHead(old_head, nc_vehicle=nc_veh)
        self.model[-1].stride = old_head.stride
        self.stride = self.model[-1].stride
        if verbose:
            n_p = sum(p.numel() for p in self.parameters())
            print(f"[DecoupledDualPoseModel] Swapped head -> DecoupledDualPoseHead (obj=1, state14=14, lit_color=2), total params={n_p:,}")

    def init_criterion(self):
        return DecoupledDualPoseLoss(self)


class DecoupledDualPoseTrainer(DualPoseTrainer):
    """Trainer using DecoupledDualPoseModel with stock DualYOLODataset & DualPoseValidator."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            DecoupledDualPoseModel(
                cfg,
                nc=self.data.get("nc_vehicle", 7),
                ch=self.data.get("channels"),
                data_kpt_shape=self.data["kpt_shape"],
                verbose=verbose and RANK == -1,
            )
        )
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        return DualPoseValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )


def _eval_pytorch_model(model: nn.Module, ds_dir: Path, neg_dirs: dict[str, Path], imgsz: int = 640, out_json: Path | None = None) -> dict:
    """Evaluate a DecoupledDualPoseModel checkpoint with exact same metrics as eval_dualpose_full.py."""
    import cv2
    import numpy as np
    import eval_dualpose_full as edf
    import zero_shot_3d_eval as zse

    class _Wrap:
        """Minimal wrapper matching YOLO.predict interface used in zero_shot_3d_eval."""
        def __init__(self, m: nn.Module):
            self.m = m.eval()
            self.device = next(m.parameters()).device

        @torch.no_grad()
        def __call__(self, img_path_or_arr, imgsz: int = 640, conf: float = 0.05, iou: float = 0.45, verbose: bool = False):
            # Reuse ultralytics NMS on the 26-ch output
            import ultralytics.utils.nms as nms_mod
            if isinstance(img_path_or_arr, (str, Path)):
                im = cv2.imread(str(img_path_or_arr))
            else:
                im = img_path_or_arr
            h0, w0 = im.shape[:2]
            sc = min(imgsz / w0, imgsz / h0)
            nw, nh = int(round(w0 * sc)), int(round(h0 * sc))
            pad_x, pad_y = (imgsz - nw) // 2, (imgsz - nh) // 2
            canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
            canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
            x = torch.from_numpy(canvas[:, :, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).to(self.device).float() / 255.0
            preds = self.m(x)
            y = preds[0] if isinstance(preds, tuple) else preds  # (1, 26, A)
            outs = nms_mod.non_max_suppression(y, conf_thres=conf, iou_thres=iou, nc=7, multi_label=False, max_det=100)
            rows = outs[0].cpu().numpy() if len(outs) else np.zeros((0, 21), dtype=np.float32)
            # Undo letterbox
            dets = []
            for r in rows:
                x1, y1, x2, y2, s, cls_id = r[:6]
                kpts = r[6:18].reshape(4, 3).copy()
                col = r[18:21]
                kpts[:, 0] = (kpts[:, 0] - pad_x) / sc
                kpts[:, 1] = (kpts[:, 1] - pad_y) / sc
                dets.append((float(s), int(cls_id), int(col.argmax()), [float((x1 - pad_x) / sc), float((y1 - pad_y) / sc), float((x2 - pad_x) / sc), float((y2 - pad_y) / sc)], kpts[:, :2], col.tolist()))
            return dets

    wrap = _Wrap(model)
    val_img_dir = ds_dir / "images/val"
    val_lbl_dir = ds_dir / "labels/val"
    img_files = sorted(p for p in val_img_dir.glob("*.*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    stats: dict[str, Any] = {"val_images": len(img_files)}
    for thr in (0.25, 0.50):
        tp = fp_bg = fp_other = fn = col_ok = col_tot = 0
        for ip in img_files:
            lp = val_lbl_dir / f"{ip.stem}.txt"
            gts = []
            if lp.exists() and lp.read_text().strip():
                im = cv2.imread(str(ip))
                ih, iw = im.shape[:2]
                for ln in lp.read_text().splitlines():
                    ps = ln.split()
                    c, v = int(ps[0]), int(ps[1])
                    cx, cy, bw, bh = map(float, ps[2:6])
                    gts.append((c, v, [(cx - bw / 2) * iw, (cy - bh / 2) * ih, (cx + bw / 2) * iw, (cy + bh / 2) * ih]))
            dets = [d for d in wrap(ip, imgsz=imgsz, conf=thr) if d[0] >= thr]
            matched_gt = set()
            for d in dets:
                s, v_p, c_p, box_p, _, _ = d
                best_iou, best_j = 0.0, -1
                for j, (c_g, v_g, box_g) in enumerate(gts):
                    if j in matched_gt:
                        continue
                    ix1, iy1 = max(box_p[0], box_g[0]), max(box_p[1], box_g[1])
                    ix2, iy2 = min(box_p[2], box_g[2]), min(box_p[3], box_g[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    area_p = max(0.0, box_p[2] - box_p[0]) * max(0.0, box_p[3] - box_p[1])
                    area_g = max(0.0, box_g[2] - box_g[0]) * max(0.0, box_g[3] - box_g[1])
                    iou = inter / max(area_p + area_g - inter, 1e-6)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= 0.5 and best_j >= 0:
                    c_g, v_g, _ = gts[best_j]
                    if v_p == v_g:
                        matched_gt.add(best_j)
                        tp += 1
                        col_tot += 1
                        if c_p == c_g:
                            col_ok += 1
                    else:
                        fp_other += 1
                else:
                    fp_bg += 1
            fn += len(gts) - len(matched_gt)
        prec = tp / max(tp + fp_bg + fp_other, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        stats[f"ALL@{thr:.2f}"] = {
            "P": round(prec, 4), "R": round(rec, 4), "F1": round(f1, 4),
            "TP": tp, "FP_other": fp_other, "FP_bg": fp_bg, "FN": fn,
            "colAcc": round(col_ok / max(col_tot, 1), 4),
        }

    neg_res = {}
    for nm, nd in neg_dirs.items():
        if not nd.exists():
            continue
        files = sorted(p for p in nd.glob("*.*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        c25 = c50 = 0
        col_g25 = 0
        for p in files:
            dets = wrap(p, imgsz=imgsz, conf=0.25)
            for d in dets:
                if d[0] >= 0.25:
                    c25 += 1
                    if d[2] == 2:
                        col_g25 += 1
                if d[0] >= 0.50:
                    c50 += 1
        neg_res[nm] = {"n": len(files), "fp_025": c25, "fp_025_G": col_g25, "fp_050": c50, "fp100_050": round(100.0 * c50 / max(len(files), 1), 2)}
    stats["EMPTY"] = neg_res
    if out_json is not None:
        out_json.write_text(json.dumps(stats, indent=2))
    return stats


@hydra.main(version_base=None, config_path=str(ROOT / "configs"), config_name="train/plan_a3f_decoupled")
def main(cfg: DictConfig) -> None:
    tc = cfg.train
    exp_root = Path(tc.exp_root)
    if not exp_root.is_absolute():
        exp_root = ROOT / exp_root
    ds = exp_root / tc.ds_name
    model_cfg = Path(tc.model_cfg)
    if not model_cfg.is_absolute():
        model_cfg = ROOT / model_cfg
    run_name = str(tc.run_name)

    exp_root.mkdir(parents=True, exist_ok=True)
    (exp_root / "effective_train_config.yaml").write_text(OmegaConf.to_yaml(cfg))

    overrides = {
        "model": str(model_cfg),
        "data": str(ds / "data.yaml"),
        "epochs": int(tc.epochs),
        "imgsz": int(tc.imgsz),
        "batch": int(tc.batch),
        "device": int(tc.device),
        "workers": int(tc.workers),
        "project": str(exp_root / "runs"),
        "name": run_name,
        "exist_ok": True,
        "seed": int(tc.seed),
        "optimizer": str(tc.optimizer),
        "lr0": float(tc.lr0),
        "lrf": float(tc.lrf),
        "cos_lr": bool(tc.cos_lr),
        "fliplr": float(tc.fliplr),
        "flipud": float(tc.flipud),
        "close_mosaic": int(tc.close_mosaic),
        "amp": bool(tc.amp),
        "val": bool(tc.val),
        "plots": False,
        "verbose": False,
        "cache": str(tc.cache),
        "hsv_h": float(tc.hsv_h),
        "hsv_s": float(tc.hsv_s),
        "hsv_v": float(tc.hsv_v),
    }

    print(
        f"\n================ TRAINING DECOUPLED {run_name} "
        f"(obj=1 + state14(lit7/off7) + lit_color2, opt={tc.optimizer}, epochs={tc.epochs}, batch={tc.batch}) ================",
        flush=True,
    )
    t0 = time.time()
    trainer = DecoupledDualPoseTrainer(overrides=overrides)
    trainer.train()
    elapsed_min = round((time.time() - t0) / 60.0, 2)

    best_pt = exp_root / "runs" / run_name / "weights/best.pt"
    ckpt = torch.load(str(best_pt), map_location=f"cuda:{tc.device}" if torch.cuda.is_available() else "cpu", weights_only=False)
    eval_m = ckpt["ema"] or ckpt["model"]
    eval_m = eval_m.float().to(f"cuda:{tc.device}" if torch.cuda.is_available() else "cpu").eval()

    neg_dirs = {
        "rmuc_val": ROOT / "tmp/rmuc_neg_pool/images_val",
        "neg_ext_val": ROOT / "tmp/neg_ext_coco/images_val",
    }
    eval_763 = _eval_pytorch_model(eval_m, ROOT / "tmp/zs_3d_eval/ds_clean_val_763", neg_dirs, imgsz=int(tc.imgsz), out_json=exp_root / f"{run_name}_763.json")
    eval_full = _eval_pytorch_model(eval_m, ROOT / "tmp/zs_3d_eval/ds_clean_val_full", neg_dirs, imgsz=int(tc.imgsz), out_json=exp_root / f"{run_name}_full.json")

    summary_out = Path(tc.save_summary)
    if not summary_out.is_absolute():
        summary_out = ROOT / summary_out
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "run_name": run_name,
        "arch": "DecoupledDualPoseHead(obj=1, state14=lit7+off7, lit_color=2)",
        "elapsed_min": elapsed_min,
        "eval_763": eval_763,
        "eval_full": eval_full,
    }
    summary_out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[decoupled_dual_pose] Done in {elapsed_min:.2f} min -> {summary_out}", flush=True)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)

    if bool(tc.notify):
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools/notify_email.py"),
                    "--subject",
                    f"[armor_learning] {run_name} done ({elapsed_min:.1f}m)",
                    "--body",
                    json.dumps(result, indent=2, ensure_ascii=False),
                ],
                check=False,
            )
        except Exception as e:
            print(f"[decoupled_dual_pose] WARN: notify failed: {e}", flush=True)


if __name__ == "__main__":
    # Import via package module name so pickled DecoupledDualPoseHead/Model reference
    # training.decoupled_dual_pose.* instead of __main__.* (safe to torch.load anywhere).
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from training.decoupled_dual_pose import main as _main

    _main()
