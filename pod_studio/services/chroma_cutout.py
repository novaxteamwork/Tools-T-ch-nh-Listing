"""Chroma-key background removal for ChatGPT designs drawn on #00FF00 / #FF00FF.

ChatGPT is asked (see design_jobs.chroma_instruction) to draw the design on a
flat pure green or magenta background, picked per photo so that it contrasts
with the artwork. White, cream and black are then very far from the key
colour, so no white detail of the design (fur, a unicorn, white letters,
eyes) can ever be mistaken for background.

1. The key colour is sampled from the 4 corners (the colour ChatGPT really
   drew, e.g. (3, 252, 6)). If the corners are white / not a saturated key
   (ChatGPT ignored the instruction), the white-background algorithm of
   design_cutout is used instead (``chroma_fallback``).
2. Distance to the key in CIELAB (ΔE). Every pixel within ``tolerance`` ΔE
   becomes fully transparent, wherever it is: enclosed gaps between leaves,
   letter counters, no connection to the border needed.
3. Edge pixels between ``tolerance`` and the "surely design" distance get
   their alpha by un-mixing: C = a*F + (1-a)*K with F the colour of the
   nearest surely-design pixel, then their colour is un-mixed too.
4. Spill suppression: near the transparent area the key's dominant channels
   are lowered to the level of the others (classic despill), so no green /
   pink rim stays on leaves or fur while red, yellow, white keep their colour.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pod_studio.services.design_cutout import (
    DEFAULT_TOLERANCE,
    MAX_TOLERANCE,
    MIN_TOLERANCE,
    MODEL_NAME,
    DesignCutoutResult,
    _load_rgb,
    remove_flat_background,
    sample_background,
)

CHROMA_GREEN = "#00FF00"
CHROMA_MAGENTA = "#FF00FF"
CHROMA_KEYS = (CHROMA_GREEN, CHROMA_MAGENTA)

KEY_MIN_SATURATION = 0.5   # sampled corners must be this saturated (HSV, 0–1)...
KEY_MIN_VALUE = 120        # ...and bright, to be a chroma key
EDGE_SEARCH_PX = 4         # un-mix edge pixels this close to deep design pixels
EDGE_BAND_PX = 2           # design pixels this close to the background are edge pixels too
MIX_RESIDUAL = 45.0        # max RGB distance from the design/key mix line to un-mix
SPILL_PX = 3               # despill this close to the transparent area
CONFLICT_DELTA_E = 100.0   # artwork colours closer than this (CIELAB) to a key conflict with it
SATURATION_BOOST = 1.4     # photo of a print → colours of ChatGPT's clean redraw
MAGENTA_MARGIN = 0.01      # magenta is kept unless it conflicts clearly more than green


def _hex(rgb) -> str:
    return "#%02X%02X%02X" % tuple(int(round(v)) for v in rgb)


def pick_chroma_key(photo: Path) -> str:
    """The key colour fewer of the artwork's colours are close to.

    For #FF00FF and #00FF00, the share of the photo's pixels within
    ``CONFLICT_DELTA_E`` (CIELAB) of the key is measured on the central part
    of the photo (where the print is), after boosting the saturation (a print
    photographed on fabric looks duller than ChatGPT's clean redraw). Magenta
    wins ties: it is far from white, cream, black and every green / olive /
    teal (leaves, frogs, grass); green is chosen for pink, purple, blue-violet
    or strong blue artwork."""
    with Image.open(photo) as im:
        im = im.convert("RGB")
        im.thumbnail((300, 300))
        rgb = np.asarray(im)
    h, w, _ = rgb.shape
    centre = np.ascontiguousarray(rgb[int(h * 0.15): int(h * 0.85), int(w * 0.15): int(w * 0.85)])
    hsv = cv2.cvtColor(centre, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * SATURATION_BOOST, 0, 255)
    vivid = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    lab = _lab(vivid).reshape(-1, 3)
    share = {}
    for key in CHROMA_KEYS:
        key_lab = _lab(np.array([[[int(key[i:i + 2], 16) for i in (1, 3, 5)]]], dtype=np.float32))[0, 0]
        share[key] = float((np.linalg.norm(lab - key_lab, axis=1) < CONFLICT_DELTA_E).mean())
    if share[CHROMA_MAGENTA] > share[CHROMA_GREEN] + MAGENTA_MARGIN:
        return CHROMA_GREEN
    return CHROMA_MAGENTA


def is_chroma_colour(rgb) -> bool:
    rgb = np.asarray(rgb, dtype=np.float32)
    top, low = float(rgb.max()), float(rgb.min())
    return top >= KEY_MIN_VALUE and (top - low) / max(top, 1e-6) >= KEY_MIN_SATURATION


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(rgb / 255.0, dtype=np.float32), cv2.COLOR_RGB2Lab)


def remove_chroma_background(
    input_path: Path,
    output_path: Path,
    *,
    tolerance: int = DEFAULT_TOLERANCE,
    fallback_holes: str = "auto",
) -> DesignCutoutResult:
    started = time.perf_counter()
    tolerance = int(min(MAX_TOLERANCE, max(MIN_TOLERANCE, tolerance)))
    rgb, fmt = _load_rgb(input_path)
    h, w, _ = rgb.shape
    key, uniform = sample_background(rgb)
    if not is_chroma_colour(key):
        # ChatGPT drew on white (or something else): the white-background method.
        result = remove_flat_background(input_path, output_path, tolerance=tolerance, holes=fallback_holes)
        result.method = "chroma"
        result.chroma_fallback = True
        return result

    # 1. ΔE (CIELAB) to the key colour.
    lab = _lab(rgb)
    key_lab = _lab(key.reshape(1, 1, 3))[0, 0]
    delta = np.linalg.norm(lab - key_lab, axis=2)
    inner = float(tolerance)              # ≤ inner: background, wherever it is
    outer = float(2 * tolerance + 24)     # ≥ outer: surely design
    background = delta <= inner
    surely = delta >= outer
    # Edge band: everything between, plus "surely design" pixels touching the
    # background (a 60 % brown / 40 % magenta mix is already far from the key).
    by_bg = cv2.distanceTransform((~background).astype(np.uint8), cv2.DIST_L2, 3) <= EDGE_BAND_PX
    mid = ~background & (~surely | by_bg)
    deep = surely & ~by_bg  # reference colours for un-mixing

    alpha = np.where(background, 0.0, 1.0).astype(np.float32)
    out = rgb.copy()

    # 2. Edge pixels: C = a*F + (1-a)*K with F the nearest deep design colour.
    #    Accepted only when C really lies on that mix (small residual): a white
    #    stroke next to a brown branch is not a brown/key mix and keeps the
    #    ΔE-based alpha (1 for white, which is far from the key).
    if mid.any():
        linear = np.clip((delta[mid] - inner) / (outer - inner), 0, 1)
        pixels = rgb[mid]
        if deep.any():
            dist, labels = cv2.distanceTransformWithLabels(
                (~deep).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
            )
            colours = np.zeros((int(labels.max()) + 1, 3), dtype=np.float32)
            colours[labels[deep]] = rgb[deep]
            fg = colours[labels[mid]]
            near = dist[mid] <= EDGE_SEARCH_PX
        else:
            fg = pixels.copy()
            near = np.zeros(int(mid.sum()), dtype=bool)
        span = fg - key
        span2 = (span ** 2).sum(axis=1)
        projected = np.clip(((pixels - key) * span).sum(axis=1) / np.maximum(span2, 1e-6), 0, 1)
        residual = np.linalg.norm(pixels - (key + projected[:, None] * span), axis=1)
        usable = near & (span2 >= 60.0 ** 2) & (residual <= MIX_RESIDUAL)
        a = np.where(usable, projected, linear).astype(np.float32)
        safe = np.maximum(a, 1e-3)[:, None]
        unmixed = np.clip((pixels - (1 - safe) * key) / safe, 0, 255)
        colour = np.where(((a >= 0.3) | ~usable)[:, None], unmixed, fg)
        alpha[mid] = a
        out[mid] = np.where((a >= 0.999)[:, None], pixels, colour)

    alpha[alpha < 1 / 255] = 0
    see_through = alpha < 1

    # 3. Spill suppression near the transparent area: the key's dominant
    #    channels are lowered to the level of the others (green key:
    #    g = min(g, max(r, b)); magenta: r, b ≤ g + what is not spill), so a
    #    red flower or a yellow mane keeps its colour.
    spill_pixels = 0
    high = key >= key.max() * 0.6
    if see_through.any() and high.any() and (~high).any():
        near_bg = cv2.distanceTransform((~see_through).astype(np.uint8), cv2.DIST_L2, 3) <= SPILL_PX
        zone = near_bg & (alpha > 0)
        if zone.any():
            px = out[zone]
            spill = np.maximum(0, px[:, high].min(axis=1) - px[:, ~high].max(axis=1))
            px[:, high] -= spill[:, None]
            out[zone] = np.clip(px, 0, 255)
            spill_pixels = int((spill > 2).sum())

    # Informational: enclosed key-coloured areas (not touching the border).
    count, labels = cv2.connectedComponents(background.astype(np.uint8), connectivity=4)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    enclosed = int(len(np.setdiff1d(np.arange(1, count), edge)))

    alpha8 = np.round(alpha * 255).astype(np.uint8)
    rgba = np.dstack([np.round(out).astype(np.uint8), alpha8])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(output_path, "PNG", optimize=False)
    return DesignCutoutResult(
        output_path=output_path,
        model=MODEL_NAME.replace("colorkey", "chroma"),
        device="cpu",
        providers=[],
        model_cached=True,
        model_load_ms=0,
        processing_time_ms=int((time.perf_counter() - started) * 1000),
        input_format=fmt,
        input_width=w,
        input_height=h,
        output_width=w,
        output_height=h,
        alpha_min=int(alpha8.min()),
        alpha_max=int(alpha8.max()),
        transparent_ratio=round(float((alpha8 == 0).mean()), 4),
        method="chroma",
        tolerance=tolerance,
        holes="all",
        background_color=_hex(key),
        background_uniform=uniform,
        holes_removed=enclosed,
        holes_kept=0,
        chroma_key=_hex(key),
        spill_pixels_cleaned=spill_pixels,
    )
