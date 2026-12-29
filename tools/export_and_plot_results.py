#!/usr/bin/env python3
"""Aggregate all armor_learning experiment & open-source benchmark JSONs into a
unified schema (JSON + CSV) and generate summary figures.

Usage:
  python3 tools/export_and_plot_results.py
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
FIG_DIR = OUT_DIR / "figures"


def _pct_from_str(s: str) -> float | None:
    """Parse '123/456 (27.0%)' -> 27.0, or '48/48' -> 100.0."""
    if not isinstance(s, str):
        return None
    m = re.search(r"\(([\d.]+)%\)", s)
    if m:
        return float(m.group(1))
    m2 = re.match(r"^\s*(\d+)\s*/\s*(\d+)\s*$", s)
    if m2 and int(m2.group(2)) > 0:
        return round(int(m2.group(1)) / int(m2.group(2)) * 100.0, 2)
    return None


def _read_json(rel: str) -> dict[str, Any]:
    p = ROOT / rel
    return json.loads(p.read_text()) if p.exists() else {}


def _read_csv_curves(rel: str) -> dict[str, Any] | None:
    p = ROOT / rel
    if not p.exists():
        return None
    rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(p.open())]
    if not rows:
        return None
    def _fit(r: dict[str, str]) -> float:
        return (
            0.1 * (float(r.get("metrics/mAP50(B)", 0)) + float(r.get("metrics/mAP50(P)", 0)))
            + 0.9 * (float(r.get("metrics/mAP50-95(B)", 0)) + float(r.get("metrics/mAP50-95(P)", 0)))
        )
    best = max(rows, key=_fit)
    return {
        "epochs": len(rows),
        "best_ep": int(best["epoch"]),
        "series": {
            "epoch": [int(r["epoch"]) for r in rows],
            "box_mAP50": [float(r.get("metrics/mAP50(B)", 0)) for r in rows],
            "box_mAP50_95": [float(r.get("metrics/mAP50-95(B)", 0)) for r in rows],
            "pose_mAP50": [float(r.get("metrics/mAP50(P)", 0)) for r in rows],
            "pose_mAP50_95": [float(r.get("metrics/mAP50-95(P)", 0)) for r in rows],
            "val_cls_loss": [float(r.get("val/cls_loss", 0)) for r in rows],
            "train_cls_loss": [float(r.get("train/cls_loss", 0)) for r in rows],
        },
    }


def _norm_eval_block(rec: dict[str, Any]) -> dict[str, Any]:
    """Normalize either DualPose eval_conf_0.25/0.50 or opensource flat dict."""
    out: dict[str, Any] = {}
    for ck in ("eval_conf_0.25", "eval_conf_0.50"):
        e = rec.get(ck)
        if not e and ck == "eval_conf_0.25" and "b3r3" in rec:
            e = rec
        if not e:
            continue
        b = e.get("b3r3", {})
        al = e.get("all_small", {})
        tag = ck[-4:]
        out[tag] = {
            "b3r3": {
                "P": b.get("P"),
                "R": b.get("R"),
                "F1": b.get("F1"),
                "tp": b.get("tp"),
                "fn": b.get("fn"),
                "fp_other": b.get("fp_other"),
                "fp_bg": b.get("fp_bg"),
                "color_acc": b.get("color_acc"),
                "kpt_mean": b.get("kpt_mean"),
                "kpt_med": b.get("kpt_med"),
                "pck5": b.get("pck5"),
                "nme_med_pct": b.get("nme_med_pct"),
                "recall_by_diag": b.get("recall_by_diag", {}),
                "recall_by_yaw": b.get("recall_by_yaw", {}),
                "recall_color_size": b.get("recall_color_size", {}),
            },
            "all_small": {
                "P": al.get("P"),
                "R": al.get("R"),
                "F1": al.get("F1"),
                "tp": al.get("tp"),
                "fn": al.get("fn"),
                "fp_cls": al.get("fp_cls"),
                "fp_bg": al.get("fp_bg"),
                "kpt_mean": al.get("kpt_mean"),
                "kpt_med": al.get("kpt_med"),
                "pck5": al.get("pck5"),
                "per_class_recall": al.get("per_class_recall", {}),
            },
        }
    return out


def _norm_empty(rec: dict[str, Any], neg_ext_rec: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    emp = rec.get("empty", {})
    if "rmuc_val" in emp:
        out["rmuc_val"] = {k: v["fp_boxes_per_100"] for k, v in emp["rmuc_val"]["by_conf"].items()}
    elif "empty_rmuc_val" in rec:
        out["rmuc_val"] = {k: v["fp_boxes_per_100"] for k, v in rec["empty_rmuc_val"]["by_conf"].items()}
    elif "empty_fp_per_100" in rec:
        out["rmuc_val"] = rec["empty_fp_per_100"]
    if "neg_ext_val" in emp:
        out["neg_ext_val"] = {k: v["fp_boxes_per_100"] for k, v in emp["neg_ext_val"]["by_conf"].items()}
    elif neg_ext_rec:
        if "empty_rmuc_val" in neg_ext_rec:
            out["neg_ext_val"] = {k: v["fp_boxes_per_100"] for k, v in neg_ext_rec["empty_rmuc_val"]["by_conf"].items()}
        elif "neg_ext_fp_per_100" in neg_ext_rec:
            out["neg_ext_val"] = neg_ext_rec["neg_ext_fp_per_100"]
        elif "by_conf" in neg_ext_rec:
            out["neg_ext_val"] = {k: v["fp_boxes_per_100"] for k, v in neg_ext_rec["by_conf"].items()}
        elif "empty_fp_per_100" in neg_ext_rec:
            out["neg_ext_val"] = neg_ext_rec["empty_fp_per_100"]
    return out


def build_unified() -> dict[str, Any]:
    os_763 = _read_json("tmp/opensource_bench/summary.json")
    os_neg = _read_json("tmp/opensource_bench/summary_neg_ext.json")
    os_3022 = _read_json("tmp/opensource_bench/summary_full_3022.json")
    dp_base = _read_json("tmp/plan_a_eval/baselines_full.json")
    dp_pa = _read_json("tmp/plan_a_eval/plan_a_8000_full.json")
    dp_pa2_8 = _read_json("tmp/plan_a_eval/plan_a2_8000/plan_a2_8000_full.json")
    dp_pa2_16 = _read_json("tmp/plan_a_eval/plan_a2_16000/plan_a2_16000_full.json")
    dp_3022 = _read_json("tmp/plan_a_eval/ds_clean_val_full_dualpose.json")
    dp_pa2_16_3022 = _read_json("tmp/plan_a_eval/plan_a2_16000_val_full_3022.json")

    ts_pa2_8 = _read_json("tmp/plan_a_eval/plan_a2_8000/train_summary.json")
    ts_pa2_16 = _read_json("tmp/plan_a_eval/plan_a2_16000/train_summary.json")
    cm_pa2_8 = _read_json("tmp/plan_a_eval/plan_a2_8000_cm_full.json")
    cm_pa2_16 = _read_json("tmp/plan_a_eval/plan_a2_16000_cm_full.json")

    csv_pa = _read_csv_curves("tmp/plan_a_eval/plan_a_8000/results.csv")
    csv_pa2_8 = _read_csv_curves("tmp/plan_a_eval/plan_a2_8000/runs/PlanA2_8000_MuSGD/results.csv")
    csv_pa2_16 = _read_csv_curves("tmp/plan_a_eval/plan_a2_16000/runs/PlanA2_16000_MuSGD/results.csv")

    models: dict[str, Any] = {}
    order = [
        ("SZU_Infantry_v8n", "opensource", "18k real"),
        ("SZU_Infantry_v5n", "opensource", "18k real"),
        ("HEBUST_C2PSA_e2e_640", "opensource", "large real"),
        ("HEBUST_CoordAtt_nms_640", "opensource", "large real"),
        ("v3b_8000", "synthetic", "0 real (8k pos)"),
        ("v3c_4000", "synthetic", "0 real (4k pos)"),
        ("FT_rmucNeg", "synthetic", "0 real (FT neg)"),
        ("PlanA_8000", "synthetic", "0 real (8k+2.7k neg)"),
        ("PlanA2_8000", "synthetic", "0 real (8k+1.2k neg)"),
        ("PlanA2_16000", "synthetic", "0 real (16k+2k neg)"),
    ]

    dp_763_map = {
        "v3b_8000": dp_base.get("v3b_8000", {}),
        "v3c_4000": dp_base.get("v3c_4000", {}),
        "FT_rmucNeg": dp_base.get("FT_rmucNeg", {}),
        "PlanA_8000": dp_pa.get("PlanA_8000", {}),
        "PlanA2_8000": dp_pa2_8.get("PlanA2_8000", {}),
        "PlanA2_16000": dp_pa2_16.get("PlanA2_16000", {}),
    }
    dp_3022_map = {
        "PlanA_8000": dp_3022.get("PlanA_8000", {}),
        "PlanA2_8000": dp_3022.get("PlanA2_8000", {}),
        "PlanA2_16000": dp_pa2_16_3022.get("PlanA2_16000", {}),
    }
    ts_map = {
        "PlanA_8000": {
            "box_mAP50": 0.6350, "box_mAP50_95": 0.3722,
            "pose_mAP50": 0.6490, "pose_mAP50_95": 0.6048,
            "elapsed_min": 48.8,
        },
        "PlanA2_8000": ts_pa2_8,
        "PlanA2_16000": ts_pa2_16,
    }
    csv_map = {
        "PlanA_8000": csv_pa,
        "PlanA2_8000": csv_pa2_8,
        "PlanA2_16000": csv_pa2_16,
    }
    cm_map = {
        "PlanA2_8000": cm_pa2_8,
        "PlanA2_16000": cm_pa2_16,
    }

    for name, family, data_desc in order:
        rec763 = os_763.get(name, {}) if family == "opensource" else dp_763_map.get(name, {})
        rec3022 = os_3022.get(name, {}) if family == "opensource" else dp_3022_map.get(name, {})
        neg_ext = os_neg.get(name) if family == "opensource" else None
        ts = ts_map.get(name, {})
        cv_info = csv_map.get(name)
        meta: dict[str, Any] = {"family": family, "data": data_desc}
        for k in ("box_mAP50", "box_mAP50_95", "pose_mAP50", "pose_mAP50_95", "elapsed_min"):
            if k in ts:
                meta[k] = ts[k]
        if cv_info:
            meta["epochs"] = cv_info["epochs"]
            meta["best_ep"] = cv_info["best_ep"]

        models[name] = {
            "meta": meta,
            "val_763": _norm_eval_block(rec763) if rec763 else {},
            "val_full_3022": _norm_eval_block(rec3022) if rec3022 else {},
            "empty": _norm_empty(rec763, neg_ext),
        }
        if name in cm_map and cm_map[name]:
            models[name]["confusion_matrix_full_3022"] = cm_map[name]

    return {
        "schema_version": "1.0",
        "datasets": {
            "val_763": "ds_clean_val_763 (760 imgs / 1,217 small-armor objs)",
            "val_full_3022": "ds_clean_val_full (3,022 imgs / 4,742 pure small-armor objs)",
            "rmuc_val": "tmp/rmuc_neg_pool/images_val (199 empty imgs)",
            "neg_ext_val": "tmp/neg_ext_coco/images_val (200 empty imgs)",
        },
        "models": models,
        "training_curves": {k: v["series"] for k, v in csv_map.items() if v},
    }


def write_csv(unified: dict[str, Any], path: Path) -> None:
    fields = [
        "model", "family", "data", "best_ep", "epochs", "elapsed_min",
        "box_mAP50", "box_mAP50_95", "pose_mAP50", "pose_mAP50_95",
        "full_B3R3_P@0.25", "full_B3R3_R@0.25", "full_B3R3_F1@0.25",
        "full_ALL_P@0.25", "full_ALL_R@0.25", "full_ALL_F1@0.25",
        "full_no2%", "full_no3%", "full_no4%", "full_outpost%",
        "full_>110%", "full_kpt_med", "full_PCK5",
        "rmuc_FP100@0.25", "neg_ext_FP100@0.25",
        "v763_B3R3_F1@0.25", "v763_ALL_F1@0.25",
    ]
    rows = []
    for name, m in unified["models"].items():
        meta = m["meta"]
        f25 = m["val_full_3022"].get("0.25", {})
        fb, fa = f25.get("b3r3", {}), f25.get("all_small", {})
        pc = fa.get("per_class_recall", {})
        v25 = m["val_763"].get("0.25", {})
        vb, va = v25.get("b3r3", {}), v25.get("all_small", {})
        emp = m["empty"]
        rows.append({
            "model": name,
            "family": meta.get("family"),
            "data": meta.get("data"),
            "best_ep": meta.get("best_ep"),
            "epochs": meta.get("epochs"),
            "elapsed_min": meta.get("elapsed_min"),
            "box_mAP50": meta.get("box_mAP50"),
            "box_mAP50_95": meta.get("box_mAP50_95"),
            "pose_mAP50": meta.get("pose_mAP50"),
            "pose_mAP50_95": meta.get("pose_mAP50_95"),
            "full_B3R3_P@0.25": fb.get("P"),
            "full_B3R3_R@0.25": fb.get("R"),
            "full_B3R3_F1@0.25": fb.get("F1"),
            "full_ALL_P@0.25": fa.get("P"),
            "full_ALL_R@0.25": fa.get("R"),
            "full_ALL_F1@0.25": fa.get("F1"),
            "full_no2%": _pct_from_str(pc.get("2")),
            "full_no3%": _pct_from_str(pc.get("3")),
            "full_no4%": _pct_from_str(pc.get("4")),
            "full_outpost%": _pct_from_str(pc.get("5")),
            "full_>110%": _pct_from_str(fb.get("recall_by_diag", {}).get(">110")),
            "full_kpt_med": fb.get("kpt_med"),
            "full_PCK5": fb.get("pck5"),
            "rmuc_FP100@0.25": emp.get("rmuc_val", {}).get("0.25"),
            "neg_ext_FP100@0.25": emp.get("neg_ext_val", {}).get("0.25"),
            "v763_B3R3_F1@0.25": vb.get("F1"),
            "v763_ALL_F1@0.25": va.get("F1"),
        })
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _short(name: str) -> str:
    return (
        name.replace("SZU_Infantry_", "SZU_")
        .replace("HEBUST_", "HEB_")
        .replace("_640", "")
        .replace("_e2e", "")
        .replace("_nms", "")
    )


def plot_overview(unified: dict[str, Any]) -> None:
    models = unified["models"]
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)

    # Panel 1: ds_clean_val_full B3/R3 F1 vs ALL F1 (@0.25)
    names_f = [n for n, m in models.items() if "0.25" in m["val_full_3022"]]
    x = np.arange(len(names_f))
    w = 0.36
    b3_f1 = [models[n]["val_full_3022"]["0.25"]["b3r3"]["F1"] for n in names_f]
    all_f1 = [models[n]["val_full_3022"]["0.25"]["all_small"]["F1"] for n in names_f]
    colors_b = ["#4c78a8" if models[n]["meta"]["family"] == "opensource" else "#e45756" for n in names_f]
    bars1 = axes[0].bar(x - w / 2, b3_f1, w, label="B3/R3 F1 @0.25", color=colors_b, alpha=0.88)
    bars2 = axes[0].bar(x + w / 2, all_f1, w, label="ALL F1 @0.25", color=colors_b, alpha=0.45, edgecolor=colors_b, linewidth=1.2)
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([_short(n) for n in names_f], rotation=28, ha="right")
    axes[0].set_ylim(0.55, 0.88)
    axes[0].set_title("ds_clean_val_full (3,022 imgs) F1\nBlue=Open-Source, Red=Pure Synth (0 real)")
    axes[0].legend(loc="lower right", fontsize=8)

    # Panel 2: mAP progression for PlanA / PlanA2
    m_names = ["PlanA_8000", "PlanA2_8000", "PlanA2_16000"]
    xm = np.arange(len(m_names))
    wm = 0.2
    for idx, (key, lbl, col) in enumerate([
        ("box_mAP50", "Box mAP50", "#4c78a8"),
        ("box_mAP50_95", "Box mAP50-95", "#9ecae9"),
        ("pose_mAP50", "Pose mAP50", "#f58518"),
        ("pose_mAP50_95", "Pose mAP50-95", "#ffbb78"),
    ]):
        vals = [models[n]["meta"][key] for n in m_names]
        bs = axes[1].bar(xm + (idx - 1.5) * wm, vals, wm, label=lbl, color=col)
        for b in bs:
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(m_names, rotation=15)
    axes[1].set_ylim(0.30, 0.78)
    axes[1].set_title("Pure-Synth mAP Progression\n(ds_clean_val_763, 0 real train imgs)")
    axes[1].legend(loc="lower right", fontsize=8, ncol=2)

    # Panel 3: Empty-field FP/100 @0.25
    names_e = [n for n, m in models.items() if m["empty"].get("rmuc_val") and m["empty"].get("neg_ext_val")]
    xe = np.arange(len(names_e))
    we = 0.36
    rmuc = [models[n]["empty"]["rmuc_val"].get("0.25", 0.0) for n in names_e]
    neg = [models[n]["empty"]["neg_ext_val"].get("0.25", 0.0) for n in names_e]
    b_r = axes[2].bar(xe - we / 2, rmuc, we, label="rmuc_val (199)", color="#54a24b")
    b_n = axes[2].bar(xe + we / 2, neg, we, label="neg_ext_val (200)", color="#b279a2")
    for b in list(b_r) + list(b_n):
        h = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    axes[2].set_xticks(xe)
    axes[2].set_xticklabels([_short(n) for n in names_e], rotation=32, ha="right")
    axes[2].set_ylim(0, max(max(rmuc), max(neg)) + 5.0)
    axes[2].set_title("Empty-Field False Positives (FP/100 @0.25)\nLower is Better")
    axes[2].legend(loc="upper right", fontsize=8)

    fig.savefig(FIG_DIR / "01_overview_f1_map_empty.png", dpi=160)
    plt.close(fig)


def plot_recall_breakdown(unified: dict[str, Any]) -> None:
    models = unified["models"]
    sel = [
        "SZU_Infantry_v8n", "SZU_Infantry_v5n", "HEBUST_C2PSA_e2e_640", "HEBUST_CoordAtt_nms_640",
        "PlanA_8000", "PlanA2_8000", "PlanA2_16000",
    ]
    sel = [s for s in sel if "0.25" in models[s]["val_full_3022"]]
    palette = ["#4c78a8", "#72b7b2", "#54a24b", "#8cd17d", "#b07aa1", "#e45756", "#f58518"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), constrained_layout=True)

    # Panel 1: Per-class recall (ALL)
    cls_keys = ["2", "3", "4", "5"]
    cls_lbls = ["no2 (1,785)", "no3 (705)", "no4 (1,662)", "outpost (590)"]
    x = np.arange(len(cls_keys))
    w = 0.82 / len(sel)
    for i, name in enumerate(sel):
        pc = models[name]["val_full_3022"]["0.25"]["all_small"]["per_class_recall"]
        vals = [_pct_from_str(pc.get(k)) or 0.0 for k in cls_keys]
        axes[0].bar(x + (i - (len(sel) - 1) / 2) * w, vals, w, label=_short(name), color=palette[i])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cls_lbls)
    axes[0].set_ylim(45, 102)
    axes[0].set_ylabel("Recall (%)")
    axes[0].set_title("Per-Class Recall (ALL 4,742, @0.25)")
    axes[0].legend(fontsize=7.2, ncol=2, loc="lower left")

    # Panel 2: Recall by diag (B3/R3)
    d_keys = ["<35", "35-65", "65-110", ">110"]
    xd = np.arange(len(d_keys))
    for i, name in enumerate(sel):
        rd = models[name]["val_full_3022"]["0.25"]["b3r3"]["recall_by_diag"]
        vals = [_pct_from_str(rd.get(k)) or 0.0 for k in d_keys]
        axes[1].bar(xd + (i - (len(sel) - 1) / 2) * w, vals, w, label=_short(name), color=palette[i])
    axes[1].set_xticks(xd)
    axes[1].set_xticklabels([f"{k} px" for k in d_keys])
    axes[1].set_ylim(40, 104)
    axes[1].set_title("B3/R3 Recall by Diagonal Size (@0.25)")

    # Panel 3: Recall by yaw (B3/R3)
    y_keys = ["<15", "15-30", "30-45", ">45", "pnp_fail"]
    xy = np.arange(len(y_keys))
    for i, name in enumerate(sel):
        ry = models[name]["val_full_3022"]["0.25"]["b3r3"]["recall_by_yaw"]
        vals = [_pct_from_str(ry.get(k)) or 0.0 for k in y_keys]
        axes[2].bar(xy + (i - (len(sel) - 1) / 2) * w, vals, w, label=_short(name), color=palette[i])
    axes[2].set_xticks(xy)
    axes[2].set_xticklabels(["<15°", "15-30°", "30-45°", ">45°", "pnp_fail"])
    axes[2].set_ylim(25, 104)
    axes[2].set_title("B3/R3 Recall by Yaw Angle (@0.25)")

    fig.savefig(FIG_DIR / "02_recall_breakdown_3022.png", dpi=160)
    plt.close(fig)


def plot_color_asymmetry_and_cm(unified: dict[str, Any]) -> None:
    models = unified["models"]
    targets = [n for n in ("PlanA2_8000", "PlanA2_16000") if "confusion_matrix_full_3022" in models[n]]
    if not targets:
        return

    fig, axes = plt.subplots(1, len(targets) + 1, figsize=(6.2 * (len(targets) + 1), 5.0), constrained_layout=True)
    gt_rows = ["2", "3", "4", "5"]
    gt_lbls = ["no2", "no3", "no4", "outpost"]
    pred_cols = ["0", "2", "3", "4", "5", "6", "MISS"]
    pred_lbls = ["sen", "no2", "no3", "no4", "outpost", "base", "MISS"]

    for idx, name in enumerate(targets):
        cm = models[name]["confusion_matrix_full_3022"]["veh_cm"]
        mat = np.zeros((len(gt_rows), len(pred_cols)), dtype=float)
        raw = np.zeros_like(mat, dtype=int)
        for i, gr in enumerate(gt_rows):
            row = cm.get(gr, {})
            tot = max(1, sum(row.values()))
            for j, pc in enumerate(pred_cols):
                v = int(row.get(pc, 0))
                raw[i, j] = v
                mat[i, j] = v / tot * 100.0
        ax = axes[idx]
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=95, aspect="auto")
        for i in range(len(gt_rows)):
            for j in range(len(pred_cols)):
                txt = f"{mat[i,j]:.1f}%\n({raw[i,j]})" if raw[i, j] > 0 else "0"
                col = "white" if mat[i, j] > 50 else "black"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=col)
        ax.set_xticks(range(len(pred_cols)))
        ax.set_xticklabels(pred_lbls)
        ax.set_yticks(range(len(gt_rows)))
        ax.set_yticklabels(gt_lbls)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Ground Truth")
        ax.set_title(f"{name} Confusion Matrix\n(ds_clean_val_full @0.25, row-normalized)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # Panel 3: R vs B exact recall per vehicle
    ax_c = axes[-1]
    vehs = ["2", "3", "4", "5"]
    xc = np.arange(len(vehs))
    w = 0.2
    specs = [
        ("PlanA2_8000", "R", "#e45756", -1.5 * w, "8k Red"),
        ("PlanA2_8000", "B", "#4c78a8", -0.5 * w, "8k Blue"),
        ("PlanA2_16000", "R", "#ff9d9a", 0.5 * w, "16k Red"),
        ("PlanA2_16000", "B", "#9ecae9", 1.5 * w, "16k Blue"),
    ]
    for name, cchar, col, off, lbl in specs:
        if "confusion_matrix_full_3022" not in models[name]:
            continue
        pcv = models[name]["confusion_matrix_full_3022"].get("per_color_veh", {})
        vals = [pcv[f"{cchar}{v}"]["tp"] / max(1, pcv[f"{cchar}{v}"]["total"]) * 100.0 for v in vehs]
        bs = ax_c.bar(xc + off, vals, w, color=col, label=lbl, edgecolor="black", linewidth=0.4)
        for b in bs:
            h = b.get_height()
            ax_c.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.0f}", ha="center", va="bottom", fontsize=7)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["no2", "no3", "no4", "outpost"])
    ax_c.set_ylim(40, 102)
    ax_c.set_ylabel("Exact Recall (%)")
    ax_c.set_title("Red vs Blue Asymmetry (@0.25)\nBlue lags Red on no2 / no4 / outpost")
    ax_c.legend(fontsize=8, ncol=2)

    fig.savefig(FIG_DIR / "03_color_asymmetry_and_cm.png", dpi=160)
    plt.close(fig)


def plot_training_curves(unified: dict[str, Any]) -> None:
    curves = unified.get("training_curves", {})
    if not curves:
        return
    palette = {"PlanA_8000": "#b07aa1", "PlanA2_8000": "#e45756", "PlanA2_16000": "#f58518"}
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), constrained_layout=True)
    for name, ser in curves.items():
        ep = ser["epoch"]
        col = palette.get(name, "#333333")
        best_ep = unified["models"][name]["meta"].get("best_ep")
        for ax, key, title in [
            (axes[0], "pose_mAP50_95", "Pose mAP50-95 (ds_clean_val_763)"),
            (axes[1], "box_mAP50_95", "Box mAP50-95 (ds_clean_val_763)"),
            (axes[2], "val_cls_loss", "Validation Cls Loss"),
        ]:
            y = ser[key]
            ax.plot(ep, y, label=f"{name} (best@{best_ep})", color=col, linewidth=1.8)
            if best_ep and best_ep in ep:
                bi = ep.index(best_ep)
                ax.scatter([best_ep], [y[bi]], color=col, s=36, zorder=5, edgecolor="black", linewidth=0.6)
            ax.set_xlabel("Epoch")
            ax.set_title(title)
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].set_ylim(0.20, 0.44)
    axes[0].set_ylim(0.35, 0.67)
    axes[2].set_ylim(0.70, 1.35)
    fig.savefig(FIG_DIR / "04_training_curves.png", dpi=160)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    unified = build_unified()
    (OUT_DIR / "unified_metrics.json").write_text(json.dumps(unified, indent=2, ensure_ascii=False))
    write_csv(unified, OUT_DIR / "unified_metrics.csv")
    plot_overview(unified)
    plot_recall_breakdown(unified)
    plot_color_asymmetry_and_cm(unified)
    plot_training_curves(unified)
    print(f"Exported unified_metrics.json + unified_metrics.csv ({len(unified['models'])} models)")
    print("Generated figures:")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  {p.relative_to(ROOT)} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
