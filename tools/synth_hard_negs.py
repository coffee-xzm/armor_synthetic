#!/usr/bin/env python3
"""Prepare non-armor decal textures and post-process/collage pure-synthetic hard negatives.

Subcommands:
  prep-decals --out-dir <dir>
  postprocess --raw-dir <dir> --out-dir <dir> [--grid-path <jpg>] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np


NON_ARMOR_TEXTS = ["7", "8", "9", "A", "E", "H", "K", "M", "R", "S", "X", "RM", "00", "24"]


def _base_dark_card(rng: random.Random, w: int = 256, h: int = 256) -> np.ndarray:
    v = rng.randint(10, 32)
    img = np.full((h, w, 3), (v, v, v + rng.randint(0, 5)), dtype=np.uint8)
    noise = rng.integers if hasattr(rng, "integers") else None
    n = np.random.default_rng(rng.randint(0, 10**9)).normal(0, 3.0, img.shape)
    img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    return img


def make_decal_textures(out_dir: Path, seed: int = 42) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    paths: list[str] = []

    # 1. Text/non-armor digit decals (avoid 1/2/3/4/5 to not punish unlit armor digits)
    for i, txt in enumerate(NON_ARMOR_TEXTS):
        img = _base_dark_card(rng)
        shade = rng.randint(185, 240)
        color = (shade, shade, shade)
        font = rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX])
        scale = 4.6 if len(txt) == 1 else 2.8
        thick = rng.randint(10, 18) if len(txt) == 1 else rng.randint(7, 12)
        (tw, th), baseline = cv2.getTextSize(txt, font, scale, thick)
        x = (img.shape[1] - tw) // 2 + rng.randint(-10, 10)
        y = (img.shape[0] + th) // 2 + rng.randint(-8, 8)
        cv2.putText(img, txt, (x, y), font, scale, color, thick, cv2.LINE_AA)
        p = out_dir / f"decal_txt_{i:02d}.png"
        cv2.imwrite(str(p), img)
        paths.append(str(p))

    # 2. Geometric decals: diagonal hazard stripes, cross, arrow, checkerboard, bars
    for kind in ("stripes", "cross", "bars", "diamond", "frame", "checker"):
        img = _base_dark_card(rng)
        shade = rng.randint(175, 235)
        col = (shade, shade, shade)
        if kind == "stripes":
            for x in range(-256, 512, 48):
                pts = np.array([[x, 0], [x + 22, 0], [x + 22 + 256, 256], [x + 256, 256]], np.int32)
                cv2.fillPoly(img, [pts], col)
        elif kind == "cross":
            cv2.line(img, (40, 40), (216, 216), col, 22, cv2.LINE_AA)
            cv2.line(img, (216, 40), (40, 216), col, 22, cv2.LINE_AA)
        elif kind == "bars":
            for y in (48, 104, 160, 208):
                cv2.rectangle(img, (32, y), (224, y + 18), col, -1)
        elif kind == "diamond":
            pts = np.array([[128, 28], [228, 128], [128, 228], [28, 128]], np.int32)
            cv2.polylines(img, [pts], True, col, 18, cv2.LINE_AA)
            cv2.circle(img, (128, 128), 24, col, -1, cv2.LINE_AA)
        elif kind == "frame":
            cv2.rectangle(img, (28, 28), (228, 228), col, 16)
            cv2.line(img, (28, 128), (228, 128), col, 10)
        elif kind == "checker":
            step = 32
            for gy in range(0, 256, step):
                for gx in range(0, 256, step):
                    if ((gx // step) + (gy // step)) % 2 == 0:
                        cv2.rectangle(img, (gx, gy), (gx + step, gy + step), (shade - 20, shade - 20, shade - 20), -1)
        p = out_dir / f"decal_geo_{kind}.png"
        cv2.imwrite(str(p), img)
        paths.append(str(p))

    manifest = {"decals": paths}
    (out_dir / "decals.json").write_text(json.dumps(manifest, indent=2))
    print(f"[prep-decals] generated {len(paths)} non-armor decals -> {out_dir}")
    return paths


def apply_camera_optics(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply mild v3b-style optical realism: soft highlight bloom, slight lens blur, sensor noise, JPEG."""
    out = img_bgr.astype(np.float32)

    # Subtle bloom around bright LEDs / highlights (mimics real arena camera halation)
    lum = out.max(axis=2)
    mask = np.clip((lum - 165.0) / 90.0, 0.0, 1.0)[..., None]
    bright = out * mask
    sigma = float(rng.uniform(3.0, 9.0))
    glow = cv2.GaussianBlur(bright, (0, 0), sigmaX=sigma, sigmaY=sigma)
    bloom_strength = float(rng.uniform(0.20, 0.58))
    out = out + glow * bloom_strength

    # Optional mild global defocus / motion blur (clear/moderate only, matching v3b)
    u = float(rng.random())
    if u < 0.30:
        ks = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (ks, ks), float(rng.uniform(0.6, 1.3)))
    elif u < 0.45:
        ks = int(rng.choice([3, 5, 7]))
        kernel = np.zeros((ks, ks), dtype=np.float32)
        if rng.random() < 0.7:
            kernel[ks // 2, :] = 1.0 / ks
        else:
            kernel[:, ks // 2] = 1.0 / ks
        angle = float(rng.uniform(-25, 25))
        M = cv2.getRotationMatrix2D((ks / 2.0 - 0.5, ks / 2.0 - 0.5), angle, 1.0)
        kernel = cv2.warpAffine(kernel, M, (ks, ks))
        s = kernel.sum()
        if s > 1e-6:
            kernel /= s
        out = cv2.filter2D(out, -1, kernel)

    # Exposure / white-balance slight jitter + sensor shot/read noise
    gain = float(rng.uniform(0.88, 1.12))
    out *= gain
    noise_sigma = float(rng.uniform(1.5, 5.0))
    out += rng.normal(0.0, noise_sigma, size=out.shape).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)

    # Mild JPEG compression like real video capture
    q = int(rng.integers(78, 96))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok:
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


CATEGORY_LABELS = {
    "empty_arena": "Empty Arena",
    "single_led_bars": "Single LED Bars",
    "mismatched_bars": "Mismatched Bars",
    "robot_chassis_clutter": "Robot Chassis & Pellets",
    "one_sided_armor_half": "One-Sided Half Block",
    "non_armor_signage": "Non-Armor Signage/Decal",
}


def build_grid(items: list[dict], out_path: Path, cols: int = 4, tile_w: int = 420, tile_h: int = 264) -> None:
    # Sort by category order so each row corresponds to one category
    cat_order = list(CATEGORY_LABELS.keys())
    items_sorted = sorted(items, key=lambda x: (cat_order.index(x["category"]) if x["category"] in cat_order else 99, x["filename"]))
    n = len(items_sorted)
    rows = math.ceil(n / cols)
    pad = 10
    header_h = 26
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = rows * (tile_h + header_h) + (rows + 1) * pad + 44
    canvas = np.full((canvas_h, canvas_w, 3), (24, 24, 28), dtype=np.uint8)

    title = f"Pure-Synthetic Hard Negatives (Zero Real Images, {n} Samples, Empty Labels)"
    cv2.putText(canvas, title, (pad, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (240, 240, 245), 2, cv2.LINE_AA)

    for idx, it in enumerate(items_sorted):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile_w + pad)
        y0 = 44 + pad + r * (tile_h + header_h + pad)
        img = cv2.imread(it["final_path"])
        if img is None:
            continue
        tile = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        canvas[y0 + header_h : y0 + header_h + tile_h, x0 : x0 + tile_w] = tile
        cat = it["category"]
        cat_label = CATEGORY_LABELS.get(cat, cat)
        mood = it.get("lighting_mood", "")
        label = f"#{idx+1:02d} {cat_label} [{mood}]"
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w, y0 + header_h), (42, 46, 56), -1)
        cv2.putText(canvas, label, (x0 + 6, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 238, 245), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w, y0 + header_h + tile_h), (78, 84, 98), 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[grid] saved {n} tiles -> {out_path}")


def postprocess(raw_dir: Path, out_dir: Path, grid_path: Path | None, seed: int = 42) -> None:
    meta_path = raw_dir / "metadata.json"
    meta = json.loads(meta_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir = out_dir / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    final_items = []
    for it in meta["items"]:
        raw_p = raw_dir / it["filename"]
        img = cv2.imread(str(raw_p))
        if img is None:
            raise FileNotFoundError(f"Missing raw render: {raw_p}")
        proc = apply_camera_optics(img, rng)
        stem = Path(it["filename"]).stem
        out_img = out_dir / f"{stem}.jpg"
        cv2.imwrite(str(out_img), proc, [cv2.IMWRITE_JPEG_QUALITY, 94])
        # Empty YOLO label file (pure negative!)
        (lbl_dir / f"{stem}.txt").write_text("")
        it_out = dict(it)
        it_out["final_path"] = str(out_img)
        it_out["final_filename"] = out_img.name
        final_items.append(it_out)

    (out_dir / "metadata.json").write_text(json.dumps({"items": final_items}, indent=2))
    print(f"[postprocess] saved {len(final_items)} pure-synth hard negs -> {out_dir}")
    if grid_path is not None:
        build_grid(final_items, grid_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prep-decals")
    p1.add_argument("--out-dir", type=str, required=True)
    p1.add_argument("--seed", type=int, default=42)

    p2 = sub.add_parser("postprocess")
    p2.add_argument("--raw-dir", type=str, required=True)
    p2.add_argument("--out-dir", type=str, required=True)
    p2.add_argument("--grid-path", type=str, default="")
    p2.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    if args.cmd == "prep-decals":
        make_decal_textures(Path(args.out_dir), seed=args.seed)
    elif args.cmd == "postprocess":
        gp = Path(args.grid_path) if args.grid_path else None
        postprocess(Path(args.raw_dir), Path(args.out_dir), gp, seed=args.seed)


if __name__ == "__main__":
    main()
