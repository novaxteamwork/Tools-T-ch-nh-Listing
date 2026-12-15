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
   A pixel with no trace of the key (its key channels do not stand above the
   others: thin strokes, pale lavender / grey outlines) is design, always
   fully opaque: thin lines no longer fade or break into dashes.
   Every pixel holding some key, at the edge or inside (a gap where the
   shirt showed through), gets the share of design colour in it as alpha:
   gaps stay gaps, never turned into dark strokes. Pixels that are not an
   exact mix take their alpha from how much key they hold compared with the
   nearest clean design colour, and that clean colour: no pink / salmon specks.
   A darkened key in a thin enclosed channel (the hollow inside a double
   line, magenta key) is background: the line stays hollow.
4. Spill suppression: near the transparent area the key's dominant channels
   are lowered to the level of the others (classic despill), so no green /
   pink rim stays on leaves or fur while red, yellow, white keep their colour.
5. Pin-holes: transparent specks of at most ``PINHOLE_MAX_PX`` pixels fully
   enclosed by opaque design (key-coloured noise inside a stroke) are filled
   with the colour around them; real gaps, counters and distress texture
   larger than that stay transparent.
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
EDGE_BAND_PX = 2           # "surely design" pixels this close to the background are checked for key too
MIX_RESIDUAL = 45.0        # max RGB distance from the design/key mix line to un-mix
SPILL_PX = 3               # despill this close to the transparent area
CONFLICT_DELTA_E = 100.0   # artwork colours closer than this (CIELAB) to a key conflict with it
SATURATION_BOOST = 1.4     # photo of a print → colours of ChatGPT's clean redraw
MAGENTA_MARGIN = 0.01      # magenta is kept unless it conflicts clearly more than green
CLEAN_KEYNESS = 0.12       # keyness ≤ this share of the key's own: no key in the pixel → opaque design
SHADED_KEY_HUE = 0.7       # key channels ≥ 70 % above the rest, relative to brightness: the key's own hue
SHADED_KEY_MAX_PX = 2      # ...in a channel at most ~2*this px wide: shaded background, not design
PINHOLE_MAX_PX = 3         # enclosed transparent specks up to this size are filled (noise, not design)
PINHOLE_SOLID = 200        # ...when every pixel around them is at least this opaque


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


KEY_HUE_TINT = 12           # photo pixels this far into the key's hue (magenta: min(R, B) - G) ...
KEY_HUE_BALANCE = 40       # ... with balanced key channels (pink / orchid, not red / violet)
KEY_HUE_MAX_SHARE = 0.005  # below 0.5 % of the print: the artwork has no colour of the key's hue


def key_hue_share(photo: Path, key: str) -> float:
    """Share of the shirt photo's central pixels whose colour is of the key's
    own hue (magenta key: pinks with R ≈ B > G; green key: greens). Below
    ``KEY_HUE_MAX_SHARE`` every key-tinted area of ChatGPT's result is spill:
    the print has nothing of that hue (measured on 80 jobs: magenta-key
    photos 0 - 0.34 %, photos of pink designs 3.6 - 27.6 %)."""
    rgb_key = np.array([int(key[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)
    with Image.open(photo) as im:
        im = im.convert("RGB")
        im.thumbnail((300, 300))
        rgb = np.asarray(im).astype(np.float32)
    h, w, _ = rgb.shape
    centre = rgb[int(h * 0.15): int(h * 0.85), int(w * 0.15): int(w * 0.85)]
    high = rgb_key >= rgb_key.max() * 0.6
    tint = _keyness(centre, high)
    hue = tint >= KEY_HUE_TINT
    if high.sum() > 1:
        hi = centre[..., high]
        hue &= (hi.max(axis=-1) - hi.min(axis=-1)) <= tint + KEY_HUE_BALANCE
    return float(hue.mean()) if hue.size else 1.0


def _keyness(rgb: np.ndarray, high: np.ndarray) -> np.ndarray:
    """How far the key's dominant channels stand above the others (0 or less:
    no key colour in the pixel)."""
    rgb = rgb.astype(np.float32)
    return rgb[..., high].min(axis=-1) - rgb[..., ~high].max(axis=-1)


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
    # Key dominance of every pixel: how much of the key's own channels stand
    # above the others (magenta: min(R, B) - G; green: G - max(R, B)).
    high = key >= key.max() * 0.6
    keyness = _keyness(rgb, high)
    key_keyness = float(_keyness(key.reshape(1, 1, 3), high)[0, 0])
    # Shaded key in a thin channel: ChatGPT often paints the narrow gap inside
    # a double line (a hollow frame, an outlined swirl) as a darkened key
    # (e.g. 80, 10, 70 on magenta). Same hue as the key, no other pigment, in
    # a channel a few px wide, not touching the real background (the
    # anti-aliased key/outline mix along an edge does, and keeps its soft
    # alpha): it is background, so the line stays hollow. Magenta key only:
    # nothing in a design drawn on magenta has that hue, while dark green
    # shading is common artwork on a green key.
    if high.sum() == 2:
        peak = np.maximum(rgb.max(axis=2).astype(np.float32), 1.0)
        shaded = (~background & (keyness >= SHADED_KEY_HUE * peak)
                  & (rgb[..., high].min(axis=2) >= 40))
        if shaded.any():
            disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SHADED_KEY_MAX_PX + 1,) * 2)
            wide = cv2.morphologyEx(shaded.astype(np.uint8), cv2.MORPH_OPEN, disc).astype(bool)
            touching = cv2.dilate(background.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            channel = shaded & ~wide
            # whole channel pieces that never touch the real background
            count, labels = cv2.connectedComponents(channel.astype(np.uint8), connectivity=8)
            bad = np.unique(labels[channel & touching])
            enclosed = channel & ~np.isin(labels, bad)
            background |= enclosed
        del peak, shaded
    surely = delta >= outer
    # Edge band: everything between, plus "surely design" pixels touching the
    # background (a 60 % brown / 40 % magenta mix is already far from the key).
    by_bg = cv2.distanceTransform((~background).astype(np.uint8), cv2.DIST_L2, 3) <= EDGE_BAND_PX
    # Clean design: no trace of the key at all (thin strokes, pale lavender
    # outlines...) or surely design away from the edge. Always fully opaque.
    clean = ~background & ((keyness <= CLEAN_KEYNESS * key_keyness) | (surely & ~by_bg))
    # Everything else holds some key: an anti-aliased edge, or a gap where
    # the shirt showed through the print (light line art on a dark shirt:
    # the slits between fur strokes). Its alpha is the share of design colour
    # in it, wherever it is: a gap stays a gap (never turned into a dark
    # stroke that was not in the design), a stroke stays a stroke.
    mid = ~background & ~clean

    alpha = np.where(background, 0.0, 1.0).astype(np.float32)
    out = rgb.copy()

    # 2. Mixed pixels: C = a*F + (1-a)*K with F the nearest clean design
    #    colour. Exact un-mixing when C really lies on that mix (small
    #    residual); otherwise alpha from the amount of key in C compared with
    #    F (robust where ChatGPT's pixels are not exact linear mixes: those
    #    used to stay opaque and turn salmon-red after despill) and F as its
    #    colour; far from any clean colour, alpha from the ΔE distance.
    if mid.any():
        pixels = rgb[mid]
        linear = np.clip((delta[mid] - inner) / (outer - inner), 0, 1)
        if clean.any():
            dist, labels = cv2.distanceTransformWithLabels(
                (~clean).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
            )
            colours = np.zeros((int(labels.max()) + 1, 3), dtype=np.float32)
            colours[labels[clean]] = rgb[clean]
            k_lut = np.zeros(int(labels.max()) + 1, dtype=np.float32)
            k_lut[labels[clean]] = keyness[clean]
            fg, fg_k = colours[labels[mid]], k_lut[labels[mid]]
            near = dist[mid] <= EDGE_SEARCH_PX
            del dist, labels
        else:
            fg, fg_k = pixels.copy(), np.zeros(int(mid.sum()), dtype=np.float32)
            near = np.zeros(int(mid.sum()), dtype=bool)
        span = fg - key
        span2 = (span ** 2).sum(axis=1)
        projected = np.clip(((pixels - key) * span).sum(axis=1) / np.maximum(span2, 1e-6), 0, 1)
        residual = np.linalg.norm(pixels - (key + projected[:, None] * span), axis=1)
        usable = near & (span2 >= 60.0 ** 2) & (residual <= MIX_RESIDUAL)
        k_span = key_keyness - fg_k
        by_key = near & ~usable & (k_span >= 60.0)
        a_key = np.clip(1.0 - (keyness[mid] - fg_k) / np.maximum(k_span, 1.0), 0.0, 1.0)
        a = np.where(usable, projected, np.where(by_key, a_key, linear)).astype(np.float32)
        safe = np.maximum(a, 1e-3)[:, None]
        unmixed = np.clip((pixels - (1 - safe) * key) / safe, 0, 255)
        colour = np.where((usable & (a >= 0.3))[:, None], unmixed, np.where(near[:, None], fg, unmixed))
        alpha[mid] = a
        out[mid] = np.where((a >= 0.999)[:, None], pixels, colour)

    alpha[alpha < 1 / 255] = 0
    see_through = alpha < 1

    # 3. Spill suppression near the transparent area: the key's dominant
    #    channels are lowered to the level of the others (green key:
    #    g = min(g, max(r, b)); magenta: r, b ≤ g + what is not spill), so a
    #    red flower or a yellow mane keeps its colour.
    spill_pixels = 0
    if see_through.any() and high.any() and (~high).any():
        near_bg = cv2.distanceTransform((~see_through).astype(np.uint8), cv2.DIST_L2, 3) <= SPILL_PX
        zone = near_bg & (alpha > 0)
        if zone.any():
            px = out[zone]
            spill = np.maximum(0, px[:, high].min(axis=1) - px[:, ~high].max(axis=1))
            px[:, high] -= spill[:, None]
            out[zone] = np.clip(px, 0, 255)
            spill_pixels = int((spill > 2).sum())

    # 5. Pin-holes: tiny transparent specks enclosed by opaque design.
    alpha8 = np.round(alpha * 255).astype(np.uint8)
    out8 = np.round(out).astype(np.uint8)
    pinholes = fill_pinholes(alpha8, out8)

    # Informational: enclosed key-coloured areas (not touching the border).
    count, labels = cv2.connectedComponents(background.astype(np.uint8), connectivity=4)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    enclosed = int(len(np.setdiff1d(np.arange(1, count), edge)))

    rgba = np.dstack([out8, alpha8])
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
        pinholes_filled=pinholes,
    )


def fill_pinholes(alpha: np.ndarray, rgb: np.ndarray, max_px: int = PINHOLE_MAX_PX,
                  solid: int = PINHOLE_SOLID) -> int:
    """Fill (in place) transparent specks of at most ``max_px`` pixels whose
    whole 8-neighbourhood ring is opaque design. Their colour becomes the
    nearest opaque colour. Returns how many specks were filled."""
    hole = (alpha < 128).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(hole, connectivity=8)
    small = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] <= max_px) + 1
    if not len(small):
        return 0
    h, w = alpha.shape
    ring_kernel = np.ones((3, 3), np.uint8)
    filled = np.zeros_like(alpha, dtype=bool)
    n = 0
    for i in small:
        x, y, bw, bh = stats[i, :4]
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h:
            continue  # touches the image border: background, not a hole
        y0, y1, x0, x1 = y - 1, y + bh + 1, x - 1, x + bw + 1
        spot = labels[y0:y1, x0:x1] == i
        ring = cv2.dilate(spot.astype(np.uint8), ring_kernel).astype(bool) & ~spot
        if alpha[y0:y1, x0:x1][ring].min() >= solid:
            filled[y0:y1, x0:x1] |= spot
            n += 1
    if n:
        solid_px = (alpha >= solid) & ~filled
        _, near = cv2.distanceTransformWithLabels((~solid_px).astype(np.uint8), cv2.DIST_L2, 5,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros((int(near.max()) + 1, 3), dtype=np.uint8)
        lut[near[solid_px]] = rgb[solid_px]
        rgb[filled] = lut[near[filled]]
        alpha[filled] = 255
    return n
