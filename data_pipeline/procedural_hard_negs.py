#!/usr/bin/env python3
"""Pure procedural structured hard-negative generator (zero real-scene FP mining).

Generates armor-like non-target structures (dark/gray cards with non-armor letters/icons,
white arrows, single bars, non-parallel double bars, screw-hole dots, frames, clocks,
diagonal stripes, crosses) and composites 1-4 decals with perspective warp and random
rotation onto clean background images (or synthetic dark arena gradients).

Callers pass the resulting BGR image through the EXACT same Layer 3 camera ISP
as positive frames so negatives and positives share identical distortion/AWB/BL/noise/Bayer.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np

# Strictly exclude armor plate digits (0..6) on standalone dark twin-bar cards
# so we never accidentally penalize real unlit armor plates.
NON_ARMOR_TEXTS = [
    "7", "8", "9", "A", "B", "E", "H", "K", "M", "R", "S", "T", "X", "Z",
    "RM", "HP", "OK", "NO", "UP", "GO", "00", "24", "88", "99", "DJ", "IC",
]


def _make_card_base(rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    """Create a dark/mid-gray/light-neutral rectangular decal base with subtle texture."""
    mode = float(rng.random())
    if mode < 0.60:
        v = int(rng.integers(8, 52))
    elif mode < 0.85:
        v = int(rng.integers(52, 130))
    else:
        v = int(rng.integers(130, 210))
    tint = rng.integers(-6, 7, size=3)
    bgr = np.clip(np.array([v, v, v], dtype=np.int32) + tint, 0, 255).astype(np.uint8)
    card = np.broadcast_to(bgr[None, None, :], (h, w, 3)).copy()
    noise = rng.normal(0.0, float(rng.uniform(1.0, 5.5)), card.shape)
    return np.clip(card.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _fg_shade(card_mean: float, rng: np.random.Generator) -> tuple[int, int, int]:
    """Choose a contrasting neutral (occasionally mild colored) stroke color."""
    if rng.random() < 0.82:
        if card_mean < 110:
            s = int(rng.integers(150, 248))
        else:
            s = int(rng.integers(10, 65))
        jitter = rng.integers(-8, 9, size=3)
        c = np.clip(np.array([s, s, s], dtype=np.int32) + jitter, 0, 255)
        return (int(c[0]), int(c[1]), int(c[2]))
    # Mild non-LED industrial accent (yellow/cyan/orange/muted red/blue)
    palette = [
        (40, 200, 220),
        (210, 200, 60),
        (60, 140, 230),
        (90, 90, 190),
        (195, 110, 80),
        (80, 185, 110),
    ]
    base = np.array(palette[int(rng.integers(0, len(palette)))], dtype=np.float32)
    base *= float(rng.uniform(0.65, 1.05))
    return (int(np.clip(base[0], 0, 255)), int(np.clip(base[1], 0, 255)), int(np.clip(base[2], 0, 255)))


def _make_decal(rng: np.random.Generator) -> np.ndarray:
    """Return a single BGR procedural lookalike patch."""
    kind = str(
        rng.choice(
            [
                "text_card",
                "text_logo",
                "arrow",
                "single_bar",
                "nonpar_bars",
                "screw_dots",
                "clock",
                "cross",
                "frame",
                "stripes",
                "lines",
                "ramp_edge",
            ],
            p=[0.18, 0.12, 0.10, 0.10, 0.10, 0.08, 0.06, 0.06, 0.06, 0.05, 0.05, 0.04],
        )
    )
    aspect = float(rng.uniform(1.15, 3.8))
    h = int(rng.integers(72, 140))
    w = int(round(h * aspect))
    card = _make_card_base(rng, w, h)
    mean_v = float(card.mean())
    col = _fg_shade(mean_v, rng)

    if kind == "text_card":
        txt = NON_ARMOR_TEXTS[int(rng.integers(0, len(NON_ARMOR_TEXTS)))]
        font = int(rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX]))
        scale = float(h / (42.0 if len(txt) == 1 else 54.0) * rng.uniform(0.75, 1.15))
        thick = max(2, int(round(h * rng.uniform(0.06, 0.13))))
        (tw, th), _ = cv2.getTextSize(txt, font, scale, thick)
        x = (w - tw) // 2 + int(rng.integers(-w // 8, w // 8 + 1))
        y = (h + th) // 2 + int(rng.integers(-h // 10, h // 10 + 1))
        cv2.putText(card, txt, (x, y), font, scale, col, thick, cv2.LINE_AA)
        if rng.random() < 0.35:
            cv2.rectangle(card, (3, 3), (w - 4, h - 4), col, max(2, int(h * 0.03)))

    elif kind == "text_logo":
        # Circle/shield/rounded badge + letters/bars (targets clothing/wall logos)
        cx, cy = w // 2, h // 2
        r = min(w, h) // 2 - int(rng.integers(4, 14))
        cv2.circle(card, (cx, cy), max(8, r), col, max(2, int(h * rng.uniform(0.05, 0.10))), cv2.LINE_AA)
        if rng.random() < 0.5:
            txt = NON_ARMOR_TEXTS[int(rng.integers(0, len(NON_ARMOR_TEXTS)))]
            font = cv2.FONT_HERSHEY_SIMPLEX
            sc = float(h / 78.0)
            tk = max(2, int(h * 0.05))
            (tw, th), _ = cv2.getTextSize(txt, font, sc, tk)
            cv2.putText(card, txt, (cx - tw // 2, cy + th // 2), font, sc, col, tk, cv2.LINE_AA)
        else:
            cv2.line(card, (cx - r // 2, cy), (cx + r // 2, cy), col, max(2, int(h * 0.08)), cv2.LINE_AA)
            cv2.line(card, (cx, cy - r // 2), (cx, cy + r // 2), col, max(2, int(h * 0.08)), cv2.LINE_AA)

    elif kind == "arrow":
        thk = max(3, int(round(h * rng.uniform(0.09, 0.16))))
        tip = (int(w * rng.uniform(0.72, 0.90)), h // 2)
        tail = (int(w * rng.uniform(0.10, 0.28)), h // 2)
        if rng.random() < 0.5:
            cv2.arrowedLine(card, tail, tip, col, thk, cv2.LINE_AA, tipLength=0.35)
        else:
            # Chevron pair
            for off in (-int(w * 0.15), int(w * 0.12)):
                px = w // 2 + off
                pts = np.array([[px - h // 4, int(h * 0.18)], [px + h // 6, h // 2], [px - h // 4, int(h * 0.82)]], np.int32)
                cv2.polylines(card, [pts], False, col, thk, cv2.LINE_AA)

    elif kind == "single_bar":
        # One bright vertical or horizontal bar on dark card (never a parallel twin pair)
        bar_w = max(4, int(round(min(w, h) * rng.uniform(0.08, 0.18))))
        if rng.random() < 0.65:
            x0 = int(rng.integers(w // 6, 5 * w // 6))
            cv2.rectangle(card, (x0 - bar_w // 2, int(h * 0.08)), (x0 + bar_w // 2, int(h * 0.92)), col, -1)
        else:
            y0 = int(rng.integers(h // 6, 5 * h // 6))
            cv2.rectangle(card, (int(w * 0.08), y0 - bar_w // 2), (int(w * 0.92), y0 + bar_w // 2), col, -1)

    elif kind == "nonpar_bars":
        # Deliberately skewed / V-shaped / L-shaped bars (breaks parallel-bar shortcut)
        thk = max(3, int(round(h * rng.uniform(0.06, 0.13))))
        x1_top = int(w * rng.uniform(0.10, 0.30))
        x1_bot = int(w * rng.uniform(0.28, 0.52))
        x2_top = int(w * rng.uniform(0.70, 0.90))
        x2_bot = int(w * rng.uniform(0.48, 0.72))
        if rng.random() < 0.5:
            cv2.line(card, (x1_top, int(h * 0.1)), (x1_bot, int(h * 0.9)), col, thk, cv2.LINE_AA)
            cv2.line(card, (x2_top, int(h * 0.1)), (x2_bot, int(h * 0.9)), col, thk, cv2.LINE_AA)
        else:
            # L-shape + stray segment
            cv2.line(card, (int(w * 0.15), int(h * 0.15)), (int(w * 0.15), int(h * 0.85)), col, thk, cv2.LINE_AA)
            cv2.line(card, (int(w * 0.15), int(h * 0.85)), (int(w * 0.85), int(h * 0.85)), col, thk, cv2.LINE_AA)

    elif kind == "screw_dots":
        # Metallic screw holes / rivets in a dark bracket rectangle
        n_dots = int(rng.integers(2, 7))
        for _ in range(n_dots):
            px = int(rng.integers(int(w * 0.1), int(w * 0.9)))
            py = int(rng.integers(int(h * 0.15), int(h * 0.85)))
            rad = int(rng.integers(max(3, h // 18), max(5, h // 8)))
            cv2.circle(card, (px, py), rad, col, -1 if rng.random() < 0.6 else 2, cv2.LINE_AA)

    elif kind == "clock":
        cx, cy = w // 2, h // 2
        rad = min(w, h) // 2 - 6
        cv2.circle(card, (cx, cy), rad, col, max(2, h // 22), cv2.LINE_AA)
        for ang_deg in range(0, 360, 30):
            a = math.radians(ang_deg)
            p0 = (int(cx + math.cos(a) * rad * 0.78), int(cy + math.sin(a) * rad * 0.78))
            p1 = (int(cx + math.cos(a) * rad * 0.96), int(cy + math.sin(a) * rad * 0.96))
            cv2.line(card, p0, p1, col, 2, cv2.LINE_AA)
        for length in (0.50, 0.70):
            a = float(rng.uniform(0, 2 * math.pi))
            cv2.line(card, (cx, cy), (int(cx + math.cos(a) * rad * length), int(cy + math.sin(a) * rad * length)), col, max(2, h // 26), cv2.LINE_AA)

    elif kind == "cross":
        thk = max(3, int(round(h * rng.uniform(0.08, 0.15))))
        cv2.line(card, (int(w * 0.12), int(h * 0.12)), (int(w * 0.88), int(h * 0.88)), col, thk, cv2.LINE_AA)
        cv2.line(card, (int(w * 0.88), int(h * 0.12)), (int(w * 0.12), int(h * 0.88)), col, thk, cv2.LINE_AA)

    elif kind == "frame":
        thk = max(2, int(round(h * rng.uniform(0.05, 0.11))))
        cv2.rectangle(card, (int(w * 0.08), int(h * 0.10)), (int(w * 0.92), int(h * 0.90)), col, thk)
        if rng.random() < 0.6:
            cv2.line(card, (int(w * 0.08), h // 2), (int(w * 0.92), h // 2), col, max(2, thk // 2))

    elif kind == "stripes":
        step = max(16, int(w / rng.integers(5, 10)))
        bar = max(4, step // 2)
        for x in range(-h, w + h, step):
            pts = np.array([[x, 0], [x + bar, 0], [x + bar + h // 2, h], [x + h // 2, h]], np.int32)
            cv2.fillPoly(card, [pts], col)

    elif kind == "lines":
        # Umbrella / fence / louver parallel thin lines
        n_ln = int(rng.integers(3, 8))
        thk = max(2, int(round(h * rng.uniform(0.025, 0.055))))
        for i in range(n_ln):
            y = int((i + 1) * h / (n_ln + 1))
            cv2.line(card, (int(w * 0.05), y), (int(w * 0.95), y), col, thk, cv2.LINE_AA)

    else:  # ramp_edge
        # Diagonal light/dark split mimicking ramp edges & floor tape
        pts = np.array([[0, h], [int(w * rng.uniform(0.3, 0.7)), 0], [w, 0], [w, h]], np.int32)
        cv2.fillPoly(card, [pts], col)
        cv2.line(card, (int(w * 0.1), int(h * 0.85)), (int(w * 0.85), int(h * 0.12)), (250, 250, 250), max(2, h // 20), cv2.LINE_AA)

    return card


def _paste_perspective(
    canvas: np.ndarray,
    decal: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Warp decal with random perspective, scale, and rotation onto canvas."""
    ch, cw = canvas.shape[:2]
    dh, dw = decal.shape[:2]
    target_diag = float(np.exp(rng.uniform(math.log(28.0), math.log(min(cw, ch) * 0.42))))
    cur_diag = math.hypot(dw, dh)
    scale = target_diag / max(cur_diag, 1.0)
    nw = max(12.0, dw * scale)
    nh = max(8.0, dh * scale)

    # Random rotation across full [-90, 90] + slight perspective keystone
    ang = math.radians(float(rng.uniform(-90.0, 90.0)))
    ca, sa = math.cos(ang), math.sin(ang)
    cx = float(rng.uniform(nw * 0.35, max(nw * 0.36, cw - nw * 0.35)))
    cy = float(rng.uniform(nh * 0.35, max(nh * 0.36, ch - nh * 0.35)))

    corners = np.array(
        [[-nw / 2, -nh / 2], [nw / 2, -nh / 2], [nw / 2, nh / 2], [-nw / 2, nh / 2]],
        dtype=np.float32,
    )
    rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
    dst = corners @ rot.T
    jitter_scale = float(min(nw, nh) * rng.uniform(0.0, 0.24))
    dst += rng.uniform(-jitter_scale, jitter_scale, size=(4, 2)).astype(np.float32)
    dst[:, 0] += cx
    dst[:, 1] += cy

    src = np.array([[0, 0], [dw - 1, 0], [dw - 1, dh - 1], [0, dh - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(decal, H, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask_src = np.full((dh, dw), 255, dtype=np.uint8)
    mask = cv2.warpPerspective(mask_src, H, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=0)

    # Soft feathered paste + slight lighting/contrast blend
    alpha = (cv2.GaussianBlur(mask, (0, 0), sigmaX=max(0.6, min(nw, nh) * 0.02)).astype(np.float32) / 255.0)[..., None]
    opacity = float(rng.uniform(0.72, 1.0))
    gain = float(rng.uniform(0.62, 1.20))
    out = canvas.astype(np.float32) * (1.0 - alpha * opacity) + np.clip(warped.astype(np.float32) * gain, 0.0, 255.0) * (alpha * opacity)
    return np.clip(out, 0, 255).astype(np.uint8)


def _synthetic_arena_bg(rng: np.random.Generator, w: int = 1280, h: int = 720) -> np.ndarray:
    """Create a dark/mid-tone linear gradient synthetic background when no base photo is used."""
    c0 = rng.integers(12, 110, size=3).astype(np.float32)
    c1 = np.clip(c0 + rng.integers(-40, 60, size=3), 5, 190).astype(np.float32)
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    bg = c0[None, None, :] * (1.0 - t) + c1[None, None, :] * t
    bg = np.broadcast_to(bg, (h, w, 3)).copy()
    # Occasional bright overhead strip / pillar edge
    if rng.random() < 0.55:
        x0 = int(rng.integers(0, w - 40))
        bw = int(rng.integers(16, 120))
        s = float(rng.uniform(140, 235))
        bg[:, x0 : x0 + bw] = np.clip(bg[:, x0 : x0 + bw] * 0.3 + s * 0.7, 0, 255)
    noise = rng.normal(0.0, float(rng.uniform(1.5, 4.5)), bg.shape)
    return np.clip(bg + noise, 0, 255).astype(np.uint8)


def generate_procedural_hard_neg(
    rng: np.random.Generator,
    base_bg: np.ndarray | None = None,
    w: int = 1280,
    h: int = 720,
) -> np.ndarray:
    """Composite 1-4 procedural armor-lookalike decals onto base_bg (or synthetic bg)."""
    if base_bg is not None:
        canvas = base_bg.copy()
    else:
        canvas = _synthetic_arena_bg(rng, w=w, h=h)
    n_decals = int(rng.integers(1, 5))
    for _ in range(n_decals):
        decal = _make_decal(rng)
        canvas = _paste_perspective(canvas, decal, rng)
    return canvas


if __name__ == "__main__":
    out_dir = Path("tmp/proc_hard_negs_preview")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    tiles = []
    for i in range(12):
        im = generate_procedural_hard_neg(rng, None, w=640, h=480)
        tiles.append(cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA))
    grid = np.vstack([np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(3)])
    out_p = out_dir / "proc_grid.jpg"
    cv2.imwrite(str(out_p), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Saved preview -> {out_p}")
