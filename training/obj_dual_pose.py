#!/usr/bin/env python3
"""Orthogonal Obj-decoupled DualPose architecture (leaves thirdparty/ untouched).

Clean single-variable decoupling informed by PlanA3f A/B diagnostics and
SZU / HEBUST head comparisons:
  1. Explicit `obj` branch (`cv_obj`, 1-ch BCE):
     ALL background negative supervision (fg_mask == False) lands strictly on `cv_obj`.
     Bias initialized to log(5 / (640 / stride)^2) for sparse objectness prior.
  2. Standard 7-class vehicle head (`cv3`, 7-way CrossEntropy, pos-only):
     Reuses base DualPoseHead.cv3 verbatim (no lit7/off7 split, full digit capacity).
     Trained strictly on positive anchors (fg_mask == True) — ZERO background gradient.
  3. Standard 3-class color head (`cv5`, 3-way CrossEntropy: R/B/G, pos-only):
     Reuses base DualPoseHead.cv5 verbatim (keeps gray_off neutral class; no purple yet).
     Trained strictly on positive anchors (fg_mask == True) — ZERO background gradient.

Inference output contract (exact match to stock DualPoseHead, shape (B, 26, A)):
  [dbox(4), p_veh7(7), dkpt(12), p_col3(3)]
  where:
    p_obj  = sigmoid(obj)                  (B, 1, A)
    p_veh  = softmax(veh7, dim=1)          (B, 7, A)
    p_veh7 = p_obj * p_veh                 (sum_v p_veh7 == p_obj)
    p_col3 = softmax(color3, dim=1)        (B, 3, A, sum == 1)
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import zero_shot_3d_eval as zse  # noqa: E402

if "ultralytics" not in sys.modules:
    zse.load_ultralytics_ulm()

from training.decoupled_dual_pose import _eval_pytorch_model  # noqa: E402
from ultralytics.models.yolo.pose.train import DualPoseTrainer  # noqa: E402
from ultralytics.models.yolo.pose.val import DualPoseValidator  # noqa: E402
from ultralytics.nn.modules.conv import Conv  # noqa: E402
from ultralytics.nn.modules.head import DualPoseHead  # noqa: E402
from ultralytics.nn.tasks import DualPoseModel  # noqa: E402
from ultralytics.utils import RANK  # noqa: E402
from ultralytics.utils.loss import v8PoseLoss  # noqa: E402
from ultralytics.utils.tal import make_anchors  # noqa: E402


class ObjDualPoseHead(nn.Module):
    """Wrap a built DualPoseHead to add explicit obj=1 while keeping veh=7 & color=3 orthogonal."""

    def __init__(self, base: DualPoseHead, nc_vehicle: int = 7, nc_color: int = 3):
        super().__init__()
        self.nc = nc_vehicle
        self.nc_color = nc_color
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

        # Reuse box, vehicle cls (7ch), pose, color (3ch), and DFL branches verbatim
        self.cv2 = base.cv2
        self.cv3 = base.cv3
        self.cv4 = base.cv4
        self.cv5 = base.cv5
        self.dfl = base.dfl
        self.decode_bboxes = base.decode_bboxes
        self.kpts_decode = base.kpts_decode

        # Add minimal explicit objectness branch (same width/depth as DecoupledDualPoseHead.cv_obj)
        ch = [int(m[0].conv.in_channels) for m in self.cv2]
        c_obj = max(ch[0] // 4, 16)
        self.cv_obj = nn.ModuleList(
            nn.Sequential(Conv(x, c_obj, 3), Conv(c_obj, c_obj, 3), nn.Conv2d(c_obj, 1, 1)) for x in ch
        )

        self.bias_init()

    def bias_init(self) -> None:
        """Initialize obj head bias low for sparse objectness prior; zero cls/color CE biases."""
        for i in range(self.nl):
            s = float(self.stride[i].item()) if torch.is_tensor(self.stride[i]) else float(self.stride[i])
            self.cv2[i][-1].bias.data[:] = 2.0
            self.cv_obj[i][-1].bias.data[:] = math.log(5.0 / (640.0 / s) ** 2)
            self.cv3[i][-1].bias.data[:] = 0.0
            self.cv5[i][-1].bias.data[:] = 0.0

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
        scores = torch.cat([self.cv3[i](x[i]).view(bs, self.nc, -1) for i in range(self.nl)], 2)
        kpts = torch.cat([self.cv4[i](x[i]).view(bs, self.nk, -1) for i in range(self.nl)], 2)
        color = torch.cat([self.cv5[i](x[i]).view(bs, self.nc_color, -1) for i in range(self.nl)], 2)
        preds = {
            "boxes": boxes,
            "obj": obj,
            "scores": scores,
            "kpts": kpts,
            "color": color,
            "feats": x,
        }
        if self.training:
            return preds
        y = self._inference(preds)
        return y if self.export else (y, preds)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        dbox = self._get_decode_boxes(x)
        dkpt = self._decode_kpts(x["kpts"])
        p_obj = x["obj"].sigmoid()                    # (B, 1, A)
        p_veh = x["scores"].softmax(dim=1)            # (B, 7, A)
        p_veh7 = p_obj * p_veh                        # (B, 7, A), sum_v == p_obj
        p_col3 = x["color"].softmax(dim=1)            # (B, 3, A), R/B/G
        return torch.cat([dbox, p_veh7, dkpt, p_col3], dim=1)


class ObjDualPoseLoss(v8PoseLoss):
    """Orthogonal obj-decoupled loss:
      - Background anchors (fg_mask == False): ONLY obj_loss (1-ch BCE) fires!
      - Positive anchors   (fg_mask == True):  box, dfl, pose, kobj, obj, veh7 CE, color3 CE
    """

    def __init__(self, model: torch.nn.Module, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk, tal_topk2)
        head = model.model[-1]
        self.nc_color = getattr(head, "nc_color", 3)
        # Keep loss length = 7: (box, pose, kobj, obj, dfl, veh, color)
        self.loss_names = ("box_loss", "pose_loss", "kobj_loss", "obj_loss", "dfl_loss", "veh_loss", "color_loss")

    def loss(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> tuple:
        combined = batch["cls"].view(-1).float()
        color_gt = torch.div(combined, self.nc, rounding_mode="floor").view(-1, 1)
        veh_gt = torch.remainder(combined, self.nc).view(-1, 1)

        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
        pred_obj = preds["obj"].permute(0, 2, 1).contiguous()         # (B, A, 1)
        pred_veh = preds["scores"].permute(0, 2, 1).contiguous()      # (B, A, 7)
        pred_col = preds["color"].permute(0, 2, 1).contiguous()       # (B, A, 3)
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

        # TAL assignment uses detached joint marginal vehicle probability: p_obj * softmax(veh7)
        with torch.no_grad():
            p_veh_det = (pred_obj.detach().sigmoid() * pred_veh.detach().softmax(dim=-1)).clamp(0.0, 1.0)
        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            p_veh_det,
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = target_scores.sum().clamp_(min=1.0)
        target_obj = target_scores.sum(dim=-1, keepdim=True).clamp(0.0, 1.0).to(dtype)
        target_obj_sum = target_obj.sum().clamp_(min=1.0)

        loss = torch.zeros(7, device=self.device)  # box, pose, kobj, obj, dfl, veh, color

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

        # 4. Orthogonal veh7 CE & color3 CE (R/B/G) — strictly positive anchors, ZERO background gradient!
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

            loss[5] = F.cross_entropy(pred_veh[fg_mask], target_veh) * self.hyp.cls
            loss[6] = F.cross_entropy(pred_col[fg_mask], target_color) * self.hyp.cls
        else:
            loss[5] += pred_veh[..., :0].sum()
            loss[6] += pred_col[..., :0].sum()

        return loss * batch_size, dict(zip(self.loss_names, loss.detach()))


class ObjDualPoseModel(DualPoseModel):
    """DualPoseModel subclass swapping DualPoseHead -> ObjDualPoseHead."""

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
        nc_col = int(getattr(old_head, "nc_color", 3))
        self.model[-1] = ObjDualPoseHead(old_head, nc_vehicle=nc_veh, nc_color=nc_col)
        self.model[-1].stride = old_head.stride
        self.stride = self.model[-1].stride
        if verbose:
            n_p = sum(p.numel() for p in self.parameters())
            print(
                f"[ObjDualPoseModel] Swapped head -> ObjDualPoseHead (obj=1, veh={nc_veh}, color={nc_col}), total params={n_p:,}"
            )

    def init_criterion(self):
        return ObjDualPoseLoss(self)


class ObjDualPoseTrainer(DualPoseTrainer):
    """Trainer using ObjDualPoseModel with stock DualYOLODataset & DualPoseValidator."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            ObjDualPoseModel(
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


@hydra.main(version_base=None, config_path=str(ROOT / "configs"), config_name="train/plan_a3f_obj")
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
    (exp_root / f"effective_{run_name}_config.yaml").write_text(OmegaConf.to_yaml(cfg))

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
        f"\n================ TRAINING OBJ-DECOUPLED {run_name} "
        f"(obj=1 + veh=7 + color=3(R/B/G), opt={tc.optimizer}, epochs={tc.epochs}, batch={tc.batch}) ================",
        flush=True,
    )
    t0 = time.time()
    trainer = ObjDualPoseTrainer(overrides=overrides)
    trainer.train()
    elapsed_min = round((time.time() - t0) / 60.0, 2)

    best_pt = exp_root / "runs" / run_name / "weights/best.pt"
    ckpt = torch.load(
        str(best_pt),
        map_location=f"cuda:{tc.device}" if torch.cuda.is_available() else "cpu",
        weights_only=False,
    )
    eval_m = ckpt["ema"] or ckpt["model"]
    eval_m = eval_m.float().to(f"cuda:{tc.device}" if torch.cuda.is_available() else "cpu").eval()

    neg_dirs = {
        "rmuc_val": ROOT / "tmp/rmuc_neg_pool/images_val",
        "neg_ext_val": ROOT / "tmp/neg_ext_coco/images_val",
    }
    eval_763 = _eval_pytorch_model(
        eval_m,
        ROOT / "tmp/zs_3d_eval/ds_clean_val_763",
        neg_dirs,
        imgsz=int(tc.imgsz),
        out_json=exp_root / f"{run_name}_763.json",
    )
    eval_full = _eval_pytorch_model(
        eval_m,
        ROOT / "tmp/zs_3d_eval/ds_clean_val_full",
        neg_dirs,
        imgsz=int(tc.imgsz),
        out_json=exp_root / f"{run_name}_full.json",
    )

    summary_out = Path(tc.save_summary)
    if not summary_out.is_absolute():
        summary_out = ROOT / summary_out
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "run_name": run_name,
        "arch": "ObjDualPoseHead(obj=1, veh=7, color=3)",
        "elapsed_min": elapsed_min,
        "eval_763": eval_763,
        "eval_full": eval_full,
    }
    summary_out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[obj_dual_pose] Done in {elapsed_min:.2f} min -> {summary_out}", flush=True)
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
            print(f"[obj_dual_pose] WARN: notify failed: {e}", flush=True)


if __name__ == "__main__":
    # Import via package module name so pickled ObjDualPoseHead/Model reference
    # training.obj_dual_pose.* instead of __main__.* (safe to torch.load anywhere).
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from training.obj_dual_pose import main as _main

    _main()
