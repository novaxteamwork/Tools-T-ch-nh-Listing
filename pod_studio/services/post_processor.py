"""Post-processing for Mode A cutouts — print-ready PNG export.

Turns the RGBA cutout produced by the local background-removal engine into
a clean, print-ready file using Pillow + NumPy + OpenCV (no PyTorch):

1. Auto-crop       trim transparent margins (``alpha > 2`` keeps thin edge
                   details) and re-add a safe padding.
2. Defringe        replace the colours of semi-transparent edge pixels with
                   colours propagated from the fully-opaque core
                   (``alpha == 255``) via morphological dilation on the RGB
                   channels, removing the white/black/fabric halo. Core
                   colours are preserved bit-exact.
3. Alpha erosion   optional 0-5 px erosion of the alpha mask with
                   thin-detail protection: strokes/glyphs that morphological
                   opening would delete entirely keep their original alpha,
                   so small text survives the shrink.
4. Edge refinement Gaussian smoothing + contrast LUT on the alpha channel:
                   softer contour, fewer jaggies, silhouette position (the
                   50% alpha crossing) preserved; hairline strokes and small
                   glyphs that morphological opening at 3x3 would wipe out
                   keep their original alpha (same thin-detail rule as the
                   erosion stage), so 1-2 px text never fades away.
                   A visibility floor (``alpha_visibility_floor`` setting,
                   default 16/255) is applied after the thin-detail restore
                   and zeroes ghost speckle that the model's per-image
                   min-max mask stretch can amplify into sub-visible alpha,
                   without touching visible strokes or the silhouette. A
                   final defringe sweep repairs the ~1px shoulder the
                   smoothing creates around hard edges.
5. Resize & canvas fit into the ``3600x4800`` / ``4500x5400`` presets or a
                   custom size, aspect ratio preserved (no distortion),
                   centred, with optional canvas padding. Resampling is
                   premultiplied so transparent pixels cannot bleed colour.
6. Export          RGBA PNG at 300 DPI, output pixel size verified by
                   reading the file back.

This module is intentionally standalone: it does not touch the FastAPI
routes, the mode registry or the frontend — wiring it behind
``/api/extract/local`` is left for a later phase.

RAM hygiene: every intermediate NumPy array is released with ``del`` as
soon as the next step consumes it, and cv2/NumPy are imported lazily so
requests that never post-process pay nothing at startup.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageOps, UnidentifiedImageError

from pod_studio.core.config import Settings
from pod_studio.core.errors import AppError

if TYPE_CHECKING:  # numpy is imported lazily at runtime
    import numpy as np

logger = logging.getLogger("pod_extractor.post_processor")

__all__ = [
    "DEFAULT_ALPHA_FLOOR",
    "SIZE_PRESETS",
    "PostProcessor",
    "PostProcessOptions",
    "PostProcessResult",
]

#: Canvas presets for print output (pixels at 300 DPI).
SIZE_PRESETS: dict[str, tuple[int, int]] = {
    "3600x4800": (3600, 4800),  # 12 x 16 inch
    "4500x5400": (4500, 5400),  # 15 x 18 inch
}
PRESET_ORIGINAL = "original"
PRESET_CUSTOM = "custom"

EXPORT_DPI = 300

#: Alpha above this threshold counts as foreground when auto-cropping.
ALPHA_CROP_THRESHOLD = 2

EROSION_MAX_PX = 5
DEFRINGE_MAX_RADIUS = 10

# Edge-refinement constants (alpha channel only; colours are untouched).
_EDGE_BLUR_KSIZE = 5
_EDGE_BLUR_SIGMA = 1.0
_EDGE_REMAP_GAIN = 2.0  # narrows the blurred ramp back around the 50% crossing
# Default visibility floor when no Settings is supplied: alpha below this
# (~6% opacity) is invisible and is zeroed after refinement — including
# thin-detail pixels — so model noise amplified into ghost speckle cannot
# survive. Configurable via Settings.alpha_visibility_floor (0-255).
DEFAULT_ALPHA_FLOOR = 16

# 3x3 elliptical structuring element for every morphological operation.
_STRUCT_SIZE = 3

_EDGE_LUT: np.ndarray | None = None


@contextmanager
def _measure(timings: dict[str, int], key: str):
    """Record elapsed milliseconds under ``timings[key]``."""
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[key] = int((time.perf_counter() - started) * 1000)


def _has_alpha(image: Image.Image) -> bool:
    """True when the PIL image carries a usable transparency channel."""
    return image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    )


def _edge_lut() -> np.ndarray:
    """Contrast LUT applied after the Gaussian pass on alpha.

    Keeps the 50% crossing (and therefore the silhouette position) fixed
    while narrowing the blurred ramp, so edges stay tight but lose the
    stair-step aliasing. Built once, cached for the process lifetime.
    """
    global _EDGE_LUT
    if _EDGE_LUT is None:
        import numpy as np

        x = np.arange(256, dtype=np.float32) / 255.0
        ramp = np.clip((x - 0.5) * _EDGE_REMAP_GAIN + 0.5, 0.0, 1.0)
        _EDGE_LUT = np.rint(ramp * 255.0).astype(np.uint8)
    return _EDGE_LUT


def _defringe_pass(rgba: np.ndarray, core: np.ndarray, radius: int) -> bool:
    """One defringe sweep over ``rgba`` using the given opaque core mask.

    Semi-transparent pixels within ``radius`` of the core receive the core
    colours, propagated with a morphological dilation on the RGB channels
    (a per-channel max filter: a pixel sitting between two different core
    colours may receive their channel-wise maximum — confined to the
    ``radius`` band). Core pixels themselves are never modified.
    """
    import cv2
    import numpy as np

    semi = (rgba[:, :, 3] > 0) & (rgba[:, :, 3] < 255)
    if not semi.any():
        return False
    # Square 3x3 on purpose: the elliptical 3x3 is a cross, whose dilation
    # misses diagonal contour slivers (offset (2,2) is unreachable at
    # radius 2), leaving faint un-defringed fringes on diagonal edges.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (_STRUCT_SIZE, _STRUCT_SIZE))
    grown = cv2.dilate(core, kernel, iterations=radius)
    shell = (grown > 0) & (core == 0) & semi
    del grown, semi
    if not shell.any():
        del kernel, shell
        return False
    core_rgb = np.ascontiguousarray(rgba[:, :, :3])
    core_rgb[core == 0] = 0
    spread = cv2.dilate(core_rgb, kernel, iterations=radius)
    del core_rgb, kernel
    rgb = rgba[:, :, :3]  # view — the assignment lands in rgba
    rgb[shell] = spread[shell]
    del spread, shell
    return True


# --- Key-aware edge cleanup (chroma cutouts) ---------------------------------
# A chroma cutout knows the exact background colour K that every rim pixel
# was mixed with (C = a*F + (1-a)*K). The generic max-filter defringe above
# ignores that and invents colours (a channel-wise max of two neighbours), and
# the alpha smoothing of edge_refine re-exposes hidden pixels that still hold
# key-tinted RGB. The functions below clean the rim using K instead.
KEY_UNMATTE_RADIUS = 3        # how far (px) to look for a clean source colour
KEY_UNMATTE_SOURCE_ALPHA = 200  # a source colour must be (nearly) opaque
KEY_UNMATTE_MAX_RESIDUAL = 36.0  # RGB distance: rim pixel must be a mix of K + source
KEY_UNMATTE_PENALTY = 200.0   # prefer the least key-tinted source nearby …
KEY_UNMATTE_DEAD_ZONE = 0.20  # … unless its tint is within 20% of the cleanest one
KEY_NOISE_MAX_ALPHA = 128     # faint pixels …
KEY_NOISE_CAST = 60           # … tinted towards the key's complement (spill noise) …
KEY_NOISE_REACH = 1.5         # … and not touching the design (px from alpha >= 200)
KEY_GHOST_MAX_PX = 12         # isolated faint islands (max alpha < 128) this small
BLEED_SOURCE_ALPHA = 128
# Key spill inside the design (distress / grunge texture, letter counters):
# opaque pixels that are a design colour mixed with a bit of the key (pale
# pink dots on cream with a magenta key) — the cutout keeps them opaque
# because they are far from the key itself.
KEY_SPILL_MIN_TINT = 6        # leans to the key's hue (magenta: min(R, B) - G > 6)
KEY_SPILL_MIN_SHARE = 0.06    # holds at least 6 % key compared with a neighbour
KEY_SPILL_RADIUS = 3          # neighbours (px) it may have been mixed from
KEY_SPILL_SOURCE_ALPHA = 200  # a neighbour must be (nearly) opaque
KEY_SPILL_MAX_ERROR = 40.0    # RGB distance: once the key is removed it IS that neighbour's colour
KEY_SPILL_KEEP_CORE = 9       # a tinted area with this many px surviving a 5x5 erosion is real artwork
KEY_SPILL_RECOLOUR_ABOVE = 0.5  # more key than this: take the neighbour's colour (unmixing is noisy)
KEY_SPILL_MIN_SHIFT = 28.0    # the key moved the colour visibly (RGB units): not just noise in a dark / red area
KEY_SPILL_PINK_SHIFT = 14.0   # … a clearly pink pixel (key channels balanced) is spill from half that
KEY_SPILL_GAIN = 0.5          # and removing it fits the neighbour at least twice as well as before
KEY_SPILL_HOLE = 0.25         # holding at least 25 % key: also see-through (a scratch), else recolour only
KEY_SPILL_SPOT_PX = 64       # tinted spots up to this size may match the design's clean palette
KEY_SPILL_PALETTE = 48        # clean colours kept in that palette
KEY_SPILL_NEUTRAL_SPREAD = 70  # palette = neutral tones only (white, cream, beige, grey: max - min channel <= 70)
KEY_SPILL_SPOT_TINT = 12      # spots / specks must be clearly tinted …
KEY_SPILL_BALANCE = 35        # … with the key's channels balanced (magenta: |R - B| <= tint / 2 + 35): pink, not red / violet
KEY_SPILL_SPOT_ERROR = 24.0   # and match a palette colour closely
KEY_SPECK_MAX_PX = 4          # stray islands this small that were key-tinted are dropped


def parse_key(value: str | None) -> tuple[int, int, int] | None:
    """``#RRGGBB`` → (r, g, b); ``None`` for anything else."""
    if not value or not isinstance(value, str):
        return None
    text = value.strip().lstrip("#")
    if len(text) != 6:
        return None
    try:
        return tuple(int(text[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError:
        return None


def _keyness(rgb: np.ndarray, key: tuple[int, int, int]) -> np.ndarray:
    """How strongly each colour leans towards the key (high channels − low channels)."""
    import numpy as np

    high = [i for i in range(3) if key[i] > 128] or [int(np.argmax(key))]
    low = [i for i in range(3) if i not in high] or [int(np.argmin(key))]
    return rgb[..., high].min(-1) - rgb[..., low].max(-1)


def _despeckle_key_noise(rgba: np.ndarray, key: tuple[int, int, int]) -> tuple[int, int]:
    """Drop background noise the cutout let through: returns (spill px, ghost px).

    * spill: faint (alpha < 128) pixels away from the design whose colour leans
      to the key's complement (e.g. green dust left on a magenta key) — the
      unmixing amplifies tiny key variations into these specks;
    * ghosts: isolated islands whose strongest pixel is still faint and that
      are only a few pixels big.
    Real strokes are never touched: anything within 1.5 px of a pixel of
    alpha >= 200 is kept, and islands with any solid pixel are kept.
    """
    import cv2
    import numpy as np

    alpha = rgba[:, :, 3]
    rgb = rgba[:, :, :3].astype(np.int16)
    high = [i for i in range(3) if key[i] > 128]
    low = [i for i in range(3) if key[i] <= 128]
    spill = np.zeros(alpha.shape, bool)
    if high and low:
        anti = rgb[..., low].min(-1) - rgb[..., high].max(-1)
        reach = cv2.distanceTransform((alpha < KEY_UNMATTE_SOURCE_ALPHA).astype(np.uint8), cv2.DIST_L2, 3)
        spill = (alpha > 0) & (alpha < KEY_NOISE_MAX_ALPHA) & (anti > KEY_NOISE_CAST) & (reach > KEY_NOISE_REACH)
        alpha[spill] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 0).astype(np.uint8), connectivity=8)
    peak = np.zeros(count, np.int32)
    np.maximum.at(peak, labels.ravel(), alpha.ravel().astype(np.int32))
    ids = np.nonzero((peak < KEY_NOISE_MAX_ALPHA) & (stats[:, cv2.CC_STAT_AREA] <= KEY_GHOST_MAX_PX))[0]
    ids = ids[ids > 0]
    ghost = np.isin(labels, ids) if ids.size else np.zeros(alpha.shape, bool)
    alpha[ghost] = 0
    return int(spill.sum()), int(ghost.sum())


def _disc_offsets(radius: int) -> list[tuple[int, int]]:
    return [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
            if (dy or dx) and dy * dy + dx * dx <= radius * radius + 1]


def _spill_fit(c, tc, s, ts, k, key_tint, min_shift=KEY_SPILL_MIN_SHIFT):
    """Spill test of pixels ``c`` (tint ``tc``) against candidate sources
    ``s`` (tint ``ts``): (ok, error, key share t). ``ok``: removing the key
    share gives back the source colour, visibly and clearly better than the
    pixel itself matched it."""
    import numpy as np

    t = (tc - ts) / np.maximum(key_tint - ts, 1.0)
    ok = t >= KEY_SPILL_MIN_SHARE
    t = np.clip(t, 0.0, 0.98)
    f = (c - t[..., None] * k) / (1.0 - t)[..., None]
    err = np.linalg.norm(f - s, axis=-1)
    shift = t * np.linalg.norm(k - s, axis=-1)
    before = np.linalg.norm(c - s, axis=-1)
    ok &= (shift >= min_shift) & (err <= KEY_SPILL_GAIN * before) & (err <= KEY_SPILL_MAX_ERROR)
    return ok, err, t


def _clean_palette(colour: np.ndarray, clean: np.ndarray, max_colours: int = KEY_SPILL_PALETTE) -> np.ndarray:
    """The design's main clean neutral colours (white, cream, beige, grey):
    mean colour of the most frequent 32-level RGB bins of the clean, opaque,
    low-saturation pixels (each >= 0.1 % of them)."""
    import numpy as np

    px = colour[clean]
    px = px[(px.max(axis=1) - px.min(axis=1)) <= KEY_SPILL_NEUTRAL_SPREAD]
    if px.shape[0] < 50:
        return np.zeros((0, 3), np.float32)
    if px.shape[0] > 400_000:
        px = px[:: px.shape[0] // 400_000 + 1]
    q = (px // 32).astype(np.int32)
    code = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    counts = np.bincount(code, minlength=512)
    sums = np.stack([np.bincount(code, px[:, i], minlength=512) for i in range(3)], -1)
    order = np.argsort(counts)[::-1][:max_colours]
    order = order[counts[order] >= max(px.shape[0] // 1000, 5)]
    return (sums[order] / counts[order, None]).astype(np.float32)


def _decontaminate_key(
    rgba: np.ndarray, key: tuple[int, int, int], radius: int = KEY_SPILL_RADIUS, areas: bool = False
) -> tuple[dict[str, int], np.ndarray]:
    """Remove key spill from pixels anywhere in the design, opaque ones included
    (magenta-type keys; a green key keeps the rim-only cleanup).

    A pixel C counts as spill when it is *provably* a mix of the key K and a
    clean design colour S: its hue leans to the key (magenta: R and B above
    G), and removing the key share t it holds more than S — t = (tint(C) -
    tint(S)) / (tint(K) - tint(S)) with tint the key dominance (min(R, B) - G
    for magenta) — gives back S (F = (C - t*K) / (1 - t) within
    ``KEY_SPILL_MAX_ERROR`` of S). Noise is not spill: the key must have
    moved the colour visibly (t * |K - S| >= 28 RGB, 14 for a clearly pink
    pixel: R ≈ B > G on magenta) and taking it out must
    fit S at least twice as well as the pixel did, so dark / red pixels a few
    units off purple stay as they are.

    Sources, in order:
      1. a nearly-opaque neighbour within ``radius`` px (rims, scratches);
      2. small, clearly pink spots only (tinted area <= ``KEY_SPILL_SPOT_PX``,
         key channels balanced: pink, never red / orange / violet): one of
         the design's main clean *neutral* colours (a pale-pink dot inside a
         dark texture has no clean neighbour: it was a cream / white dot);
      3. only with ``areas`` (the photo proves the print has no pink): any
         clearly pink pixel still unexplained — the key share is removed
         down to a neutral hue.
    The pixel takes F (S when t > 0.5). Holding >= 25 % key it also gets
    alpha * (1 - t): a pinhole full of key becomes a see-through scratch,
    while a pale-pink dot in a cream area just becomes cream (no mottled
    transparency inside solid areas).

    Never touched: red, navy, purple artwork (no source explains it as key +
    design colour), pale pink / lavender next to white (< 6 % key) and any
    key-tinted *area* with a solid core (``KEY_SPILL_KEEP_CORE`` px surviving
    a 5x5 erosion): that is real artwork — unless ``areas`` (the shirt photo
    has no colour of the key's hue at all): then tinted areas are cleaned
    too, against neighbours and the neutral palette (a white panel drawn
    20 % see-through over magenta becomes white). Returns (stats, tinted).
    """
    import cv2
    import numpy as np

    stats = {"despilled_px": 0, "see_through_px": 0, "palette_px": 0, "neutral_px": 0}
    if sum(1 for v in key if v > 128) != 2:
        # Magenta-type keys only: on a green key, olive / khaki / leaf greens
        # are everyday artwork and a green tint proves nothing.
        return stats, np.zeros(rgba.shape[:2], bool)
    alpha = rgba[:, :, 3]
    colour = rgba[:, :, :3].astype(np.float32)
    tint = _keyness(colour, key).astype(np.float32)
    k = np.array(key, np.float32)
    key_tint = float(_keyness(k[None, None], key)[0, 0])
    tinted = (alpha > 0) & (tint > KEY_SPILL_MIN_TINT)
    if key_tint < 60 or not tinted.any():
        return stats, tinted
    t8 = tinted.astype(np.uint8)
    core = cv2.erode(t8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    count, labels, cc, _ = cv2.connectedComponentsWithStats(t8, connectivity=8)
    core_px = np.bincount(labels[core > 0], minlength=count)
    artwork = core_px >= KEY_SPILL_KEEP_CORE
    artwork[0] = False
    if areas:
        artwork[:] = False
    target = tinted & ~artwork[labels]
    ys, xs = np.nonzero(target)
    if not ys.size:
        return stats, tinted
    area = cc[labels[ys, xs], cv2.CC_STAT_AREA]
    del t8, core, labels
    source = alpha >= KEY_SPILL_SOURCE_ALPHA
    h, w = alpha.shape
    c = colour[ys, xs]
    tc = tint[ys, xs]
    best_err = np.full(ys.size, np.inf, np.float32)
    best_t = np.zeros(ys.size, np.float32)
    best_s = c.copy()
    # Clearly pink pixels (key channels balanced: not a red, orange or violet
    # detail of the artwork) count as spill from a fainter tint, and only
    # they may use the fallbacks below.
    high = [i for i in range(3) if key[i] > 128]
    spread = c[:, high].max(axis=1) - c[:, high].min(axis=1) if len(high) > 1 else np.zeros_like(tc)
    pinkish = (tc >= KEY_SPILL_SPOT_TINT) & (spread <= 0.5 * tc + KEY_SPILL_BALANCE)
    min_shift = np.where(pinkish, KEY_SPILL_PINK_SHIFT, KEY_SPILL_MIN_SHIFT).astype(np.float32)
    # 1. neighbours
    for dy, dx in _disc_offsets(radius):
        cy, cx = ys + dy, xs + dx
        inside = (cy >= 0) & (cy < h) & (cx >= 0) & (cx < w)
        cy = np.clip(cy, 0, h - 1)
        cx = np.clip(cx, 0, w - 1)
        usable = inside & source[cy, cx] & ~target[cy, cx]
        if not usable.any():
            continue
        s = colour[cy, cx]
        ok, err, t = _spill_fit(c, tc, s, tint[cy, cx], k, key_tint, min_shift)
        better = usable & ok & (err < best_err)
        best_err[better] = err[better]
        best_t[better] = t[better]
        best_s[better] = s[better]
    fixed = np.isfinite(best_err)
    # 2. small spots: the design's clean neutral palette
    spot = ~fixed & pinkish & ((area <= KEY_SPILL_SPOT_PX) | areas)
    if spot.any():
        palette = _clean_palette(colour, source & (tint <= 0) & ~tinted)
        if palette.shape[0]:
            p_tint = _keyness(palette[None], key)[0].astype(np.float32)
            idx = np.nonzero(spot)[0]
            ok, err, t = _spill_fit(c[idx, None], tc[idx, None], palette[None], p_tint[None], k, key_tint,
                                    KEY_SPILL_PINK_SHIFT)
            err = np.where(ok & (err <= KEY_SPILL_SPOT_ERROR), err, np.inf)
            pick = err.argmin(axis=1)
            got = np.isfinite(err[np.arange(idx.size), pick])
            idx, pick = idx[got], pick[got]
            rows = np.nonzero(got)[0]
            best_err[idx] = err[rows, pick]
            best_t[idx] = t[rows, pick]
            best_s[idx] = palette[pick]
            stats["palette_px"] = int(idx.size)
    fixed = np.isfinite(best_err)
    # 3. photo proves the print has no pink: what is left goes neutral (tint 0)
    speck = ~fixed & pinkish if areas else np.zeros_like(fixed)
    if speck.any():
        t = tc[speck] / key_tint
        f = np.clip((c[speck] - t[:, None] * k) / (1.0 - t)[:, None], 0, 255)
        visible = t * np.linalg.norm(k - f, axis=-1) >= KEY_SPILL_PINK_SHIFT
        idx = np.nonzero(speck)[0][visible]
        best_err[idx] = 0.0
        best_t[idx] = t[visible]
        best_s[idx] = f[visible]
        stats["neutral_px"] = int(idx.size)
    fix = np.isfinite(best_err)
    if not fix.any():
        return stats, tinted
    t = best_t[fix]
    c = c[fix]
    f = np.clip((c - t[:, None] * k) / (1.0 - t)[:, None], 0, 255)
    new = np.where((t > KEY_SPILL_RECOLOUR_ABOVE)[:, None], best_s[fix], f)
    fy, fx = ys[fix], xs[fix]
    old_alpha = alpha[fy, fx].astype(np.float32)
    new_alpha = np.where(t >= KEY_SPILL_HOLE, np.rint(old_alpha * (1.0 - t)), old_alpha).astype(np.uint8)
    rgba[fy, fx, :3] = np.rint(new).astype(np.uint8)
    alpha[fy, fx] = new_alpha
    stats["despilled_px"] = int(fix.sum())
    stats["see_through_px"] = int((new_alpha < old_alpha).sum())
    return stats, tinted


def _drop_key_specks(rgba: np.ndarray, tinted: np.ndarray, max_px: int = KEY_SPECK_MAX_PX) -> int:
    """Drop stray visible islands of at most ``max_px`` px (not touching the
    design) that were key-tinted: the pink grains left in the transparent
    gaps of a distressed print. Untinted dots (a white sparkle) are kept."""
    import cv2
    import numpy as np

    alpha = rgba[:, :, 3]
    count, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 0).astype(np.uint8), connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] <= max_px
    small[0] = False
    if not small[1:].any():
        return 0
    hit = np.bincount(labels[tinted], minlength=count) > 0
    ids = np.nonzero(small & hit)[0]
    if not ids.size:
        return 0
    drop = np.isin(labels, ids)
    alpha[drop] = 0
    return int(drop.sum())


def _pinkish(rgb: np.ndarray, key: tuple[int, int, int]) -> np.ndarray:
    """Clearly of the key's hue: key dominance >= KEY_SPILL_SPOT_TINT with the
    key's channels balanced (magenta: R ≈ B > G — pink, not red / violet)."""
    import numpy as np

    rgb = rgb.astype(np.int16)
    tint = _keyness(rgb, key)
    hit = tint >= KEY_SPILL_SPOT_TINT
    high = [i for i in range(3) if key[i] > 128]
    if len(high) > 1:
        hit &= (rgb[..., high].max(-1) - rgb[..., high].min(-1)) <= tint // 2 + KEY_SPILL_BALANCE
    return hit


def suppress_upscale_key_tint(
    big: np.ndarray, small: np.ndarray, key_hex: str | None, radius: int = 2
) -> int:
    """After the 4x AI upscale: key-hued pixels the *upscale* created.

    Real-ESRGAN adds single pink pixels of ringing along white / red edges
    and in fine texture, where the cleaned design (``small``) has none. A
    pixel of ``big`` (RGBA, in place) that is clearly of the key's hue while
    its source pixel area in ``small`` (3x3 around it) holds no such colour
    takes the mean colour of its non-tinted visible neighbours (5x5). Pinks
    already present in the design are left as they are. Returns px fixed."""
    import cv2
    import numpy as np

    key = parse_key(key_hex)
    if key is None or sum(1 for v in key if v > 128) != 2:  # magenta-type keys only
        return 0
    bh, bw = big.shape[:2]
    sh, sw = small.shape[:2]
    if bh < sh or bw < sw:
        return 0
    pink = _pinkish(big[..., :3], key) & (big[..., 3] >= 32)
    if not pink.any():
        return 0
    native = (_pinkish(small[..., :3], key) & (small[..., 3] > 0)).astype(np.uint8)
    native = cv2.dilate(native, np.ones((3, 3), np.uint8))
    native_big = cv2.resize(native, (bw, bh), interpolation=cv2.INTER_NEAREST).astype(bool)
    ys, xs = np.nonzero(pink & ~native_big)
    del native_big
    if not ys.size:
        return 0
    total = np.zeros((ys.size, 3), np.float32)
    weight = np.zeros(ys.size, np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if not (dy or dx):
                continue
            cy = np.clip(ys + dy, 0, bh - 1)
            cx = np.clip(xs + dx, 0, bw - 1)
            ok = ~pink[cy, cx] & (big[cy, cx, 3] >= 32)
            total[ok] += big[cy[ok], cx[ok], :3]
            weight[ok] += 1
    has = weight > 0
    big[ys[has], xs[has], :3] = np.rint(total[has] / weight[has, None]).astype(np.uint8)
    return int(has.sum())


def _unmatte_key(rgba: np.ndarray, key: tuple[int, int, int], radius: int = KEY_UNMATTE_RADIUS) -> int:
    """Give each rim pixel the clean design colour it was mixed from.

    For a rim pixel (0 < alpha < 250, within ``radius`` of the background) the
    colour ChatGPT drew is ``C = a*F + (1-a)*K``. Every nearly-opaque pixel S
    within ``radius`` is a candidate source: C should lie on the segment K→S.
    The candidate with the smallest residual (plus a penalty for sources that
    are themselves key-tinted) wins, and the pixel takes S's colour — alpha is
    left exactly as unmixed, so the soft anti-aliased transition survives.
    A pixel that matches no source (a genuine anti-aliasing colour, e.g. the
    dark outline of a light fill) keeps its own colour: no new hues are made.
    Returns the number of recoloured pixels.
    """
    import cv2
    import numpy as np

    alpha = rgba[:, :, 3]
    clear = (alpha < BLEED_SOURCE_ALPHA).astype(np.uint8)
    if not clear.any():
        return 0
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    target = (cv2.dilate(clear, disc) > 0) & (alpha > 0) & (alpha < 250)
    if not target.any():
        return 0
    k = np.array(key, np.float32)
    key_range = max(float(_keyness(k[None, None], key)[0, 0]), 1.0)
    colour = rgba[:, :, :3].astype(np.float32)
    tint = _keyness(colour, key).astype(np.float32)
    source = alpha >= KEY_UNMATTE_SOURCE_ALPHA
    cleanest = cv2.erode(np.where(source, tint, np.float32(1e4)), disc)
    # Only rim pixels are evaluated (a few % of the image).
    ys, xs = np.nonzero(target)
    a = alpha[ys, xs].astype(np.float32)[:, None] / 255.0
    drawn_minus_key = a * colour[ys, xs] + (1.0 - a) * k - k
    floor = cleanest[ys, xs]
    h, w = alpha.shape
    n = ys.size
    best = np.full(n, np.inf, np.float32)
    best_resid = np.full(n, np.inf, np.float32)
    best_colour = colour[ys, xs].copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy * dy + dx * dx > radius * radius + 1:
                continue
            cy, cx = ys + dy, xs + dx
            inside = (cy >= 0) & (cy < h) & (cx >= 0) & (cx < w)
            cy = np.clip(cy, 0, h - 1)
            cx = np.clip(cx, 0, w - 1)
            cand = colour[cy, cx]
            direction = cand - k
            norm = np.maximum((direction * direction).sum(-1), 1.0)
            mix = (drawn_minus_key * direction).sum(-1) / norm
            resid = np.linalg.norm(drawn_minus_key - mix[:, None] * direction, axis=-1)
            score = resid + KEY_UNMATTE_PENALTY * np.maximum(
                0.0, (tint[cy, cx] - floor) / key_range - KEY_UNMATTE_DEAD_ZONE
            )
            score[~(inside & source[cy, cx] & (mix >= 0.05) & (mix <= 1.05))] = np.inf
            better = score < best
            best[better] = score[better]
            best_resid[better] = resid[better]
            best_colour[better] = cand[better]
    fix = best_resid < KEY_UNMATTE_MAX_RESIDUAL
    fy, fx = ys[fix], xs[fix]
    new = np.rint(best_colour[fix]).astype(np.uint8)
    changed = int((np.abs(new.astype(np.int16) - rgba[fy, fx, :3].astype(np.int16)).sum(-1) > 3).sum())
    rgba[fy, fx, :3] = new
    return changed


def _bleed_hidden(rgba: np.ndarray) -> None:
    """Fully transparent pixels take the colour of the nearest visible design pixel.

    Their RGB is invisible in the file, but resizing / the 4x AI upscale mixes
    it into the rim; left as the key colour it comes back as a tinted halo.
    """
    import cv2
    import numpy as np

    alpha = rgba[:, :, 3]
    hidden = alpha == 0
    source = alpha >= BLEED_SOURCE_ALPHA
    if not source.any():
        source = alpha > 0
    if not hidden.any() or not source.any():
        return
    _, labels = cv2.distanceTransformWithLabels(
        (~source).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    lut = np.zeros((int(labels.max()) + 1, 3), np.uint8)
    lut[labels[source]] = rgba[source][:, :3]
    rgba[hidden, :3] = lut[labels[hidden]]


def _resize_premultiplied(
    rgba: np.ndarray,
    size: tuple[int, int],
    downscale: bool,
) -> np.ndarray:
    """Aspect-preserving resize that cannot bleed transparent-pixel colours.

    RGB is premultiplied by alpha before resampling and un-premultiplied
    afterwards, so fully transparent pixels (whose RGB is arbitrary) never
    contaminate edge colours; opaque interiors stay bit-exact.
    """
    import cv2
    import numpy as np

    dst_w, dst_h = size
    src_h, src_w = rgba.shape[:2]
    if (dst_w, dst_h) == (src_w, src_h):
        return rgba.copy()

    interp = cv2.INTER_AREA if downscale else cv2.INTER_LANCZOS4
    dst = np.empty((dst_h, dst_w, 4), dtype=np.uint8)
    dst[:, :, 3] = cv2.resize(
        np.ascontiguousarray(rgba[:, :, 3]), (dst_w, dst_h), interpolation=interp
    )

    src_a = rgba[:, :, 3].astype(np.float32)
    src_a *= 1.0 / 255.0
    dst_a = dst[:, :, 3].astype(np.float32)
    dst_a *= 1.0 / 255.0
    for channel in range(3):
        prem = rgba[:, :, channel].astype(np.float32)
        prem *= src_a
        prem = cv2.resize(prem, (dst_w, dst_h), interpolation=interp)
        np.maximum(prem, 0.0, out=prem)  # guard Lanczos undershoot
        visible = dst_a > 0.0
        np.divide(prem, dst_a, out=prem, where=visible)
        prem[~visible] = 0.0
        np.clip(prem, 0.0, 255.0, out=prem)
        dst[:, :, channel] = prem.astype(np.uint8)
        del prem, visible
    del src_a, dst_a
    return dst


@dataclass
class PostProcessOptions:
    """Tunable knobs for one post-processing run."""

    auto_crop: bool = True
    padding: int = 24
    defringe: bool = True
    defringe_radius: int = 2
    erosion_px: int = 0
    edge_refine: bool = True
    size_preset: str = PRESET_ORIGINAL
    width: int | None = None
    height: int | None = None
    canvas_padding: int = 0
    # Background colour of a chroma cutout (#RRGGBB). When set, the rim is
    # cleaned key-aware (spill despeckle + unmatting + hidden-colour bleed)
    # instead of the max-filter defringe and the alpha re-smoothing.
    matte_key: str | None = None
    # The shirt photo holds no colour of the key's hue (no pink / purple
    # artwork for a magenta key): key-tinted *areas* are spill too, not only
    # small spots (a white panel ChatGPT drew 20 % see-through over magenta).
    key_areas: bool = False

    def canvas_size(self) -> tuple[int, int] | None:
        """Target canvas (width, height), or ``None`` to keep the source size."""
        if self.size_preset == PRESET_CUSTOM:
            return int(self.width), int(self.height)  # type: ignore[arg-type]
        return SIZE_PRESETS.get(self.size_preset)

    def validated(self, settings: Settings | None = None) -> PostProcessOptions:
        """Return a normalised copy; raise ``AppError`` (422) on bad input."""
        opts = replace(self)
        opts.size_preset = str(opts.size_preset).lower()
        opts.padding = int(opts.padding)
        opts.defringe_radius = int(opts.defringe_radius)
        opts.erosion_px = int(round(float(opts.erosion_px)))
        opts.canvas_padding = int(opts.canvas_padding)
        if opts.matte_key is not None and parse_key(opts.matte_key) is None:
            raise AppError(
                "invalid_postprocess_options",
                "matte_key phải có dạng #RRGGBB.",
                422,
                detail={"matte_key": opts.matte_key},
            )

        if opts.padding < 0:
            raise AppError(
                "invalid_postprocess_options",
                "padding không được âm.",
                422,
                detail={"padding": opts.padding},
            )
        if opts.defringe and not 1 <= opts.defringe_radius <= DEFRINGE_MAX_RADIUS:
            raise AppError(
                "invalid_postprocess_options",
                f"defringe_radius phải trong khoảng 1-{DEFRINGE_MAX_RADIUS}.",
                422,
                detail={"defringe_radius": opts.defringe_radius},
            )
        if not 0 <= opts.erosion_px <= EROSION_MAX_PX:
            clamped = max(0, min(EROSION_MAX_PX, opts.erosion_px))
            logger.warning(
                "erosion_px=%s outside 0-%d, clamped to %d",
                opts.erosion_px,
                EROSION_MAX_PX,
                clamped,
            )
            opts.erosion_px = clamped
        if opts.canvas_padding < 0:
            raise AppError(
                "invalid_postprocess_options",
                "canvas_padding không được âm.",
                422,
                detail={"canvas_padding": opts.canvas_padding},
            )

        if opts.size_preset == PRESET_CUSTOM:
            if not opts.width or not opts.height or opts.width < 1 or opts.height < 1:
                raise AppError(
                    "invalid_postprocess_options",
                    "Preset 'custom' cần width và height nguyên dương.",
                    422,
                    detail={"width": opts.width, "height": opts.height},
                )
            opts.width = int(opts.width)
            opts.height = int(opts.height)
        elif opts.size_preset != PRESET_ORIGINAL and opts.size_preset not in SIZE_PRESETS:
            raise AppError(
                "invalid_postprocess_options",
                f"Preset kích thước '{opts.size_preset}' không tồn tại.",
                422,
                detail={
                    "allowed": [PRESET_ORIGINAL, *SIZE_PRESETS, PRESET_CUSTOM],
                },
            )

        cap = settings.max_image_dimension if settings is not None else None
        target = opts.canvas_size()
        if cap is not None and target is not None and max(target) > cap:
            raise AppError(
                "invalid_postprocess_options",
                f"Kích thước canvas {target[0]}x{target[1]} vượt giới hạn {cap}px.",
                422,
                detail={"canvas": list(target), "limit": cap},
            )
        return opts


@dataclass
class PostProcessResult:
    """Outcome of one post-processing run (pipeline + export stats)."""

    output_path: Path | None
    source_width: int
    source_height: int
    crop_box: tuple[int, int, int, int] | None
    crop_padding: int
    defringe_applied: bool
    defringe_radius: int
    erosion_px: int
    edge_refined: bool
    resized: bool
    canvas_width: int | None
    canvas_height: int | None
    content_width: int
    content_height: int
    content_offset: tuple[int, int] | None
    alpha_min: int
    alpha_max: int
    transparent_ratio: float
    dpi: float
    dpi_verified: bool
    stage_timings_ms: dict[str, int]
    processing_time_ms: int
    output_size_bytes: int
    edge_mode: str = "legacy"
    edge_cleanup: dict[str, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["output_path"] = str(self.output_path) if self.output_path else None
        return data


class PostProcessor:
    """Standalone post-processing pipeline for Mode A RGBA cutouts."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def process(
        self,
        source: Path | str,
        destination: Path | str,
        options: PostProcessOptions | None = None,
    ) -> PostProcessResult:
        """Load a cutout from disk, post-process it, export and verify."""
        opts = (options or PostProcessOptions()).validated(self._settings)
        started = time.perf_counter()

        image = self._load(Path(source))
        out_image, result = self._run(image, opts)
        del image

        target = opts.canvas_size()
        if target is not None and out_image.size != target:
            raise AppError(
                "output_size_mismatch",
                f"Kích thước đầu ra {out_image.size[0]}x{out_image.size[1]} "
                f"khác canvas {target[0]}x{target[1]}.",
                500,
            )

        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with _measure(result.stage_timings_ms, "export_ms"):
            try:
                out_image.save(
                    destination,
                    format="PNG",
                    dpi=(EXPORT_DPI, EXPORT_DPI),
                    optimize=True,
                )
            except OSError as exc:
                raise AppError(
                    "output_write_failed",
                    "Không ghi được file kết quả post-process.",
                    500,
                ) from exc

        self._verify_written(destination, out_image.size, result)
        result.output_path = destination
        result.output_size_bytes = destination.stat().st_size
        result.processing_time_ms = int((time.perf_counter() - started) * 1000)

        logger.info(
            "Post-processed | src=%dx%d | out=%dx%d | crop=%s | defringe=%s | "
            "erosion=%dpx | edge=%s (%s %s) | canvas=%s | dpi=%s | %d ms | %d bytes",
            result.source_width,
            result.source_height,
            result.content_width,
            result.content_height,
            result.crop_box,
            result.defringe_applied,
            result.erosion_px,
            result.edge_refined,
            result.edge_mode,
            result.edge_cleanup or "",
            (result.canvas_width, result.canvas_height) if result.resized else None,
            result.dpi if result.dpi_verified else "unverified",
            result.processing_time_ms,
            result.output_size_bytes,
        )
        return result

    def process_image(
        self,
        image: Image.Image,
        options: PostProcessOptions | None = None,
    ) -> tuple[Image.Image, PostProcessResult]:
        """Run the pipeline on an in-memory image (no disk I/O).

        Intended for wiring the post-processor directly behind the Mode A
        engine in a later phase, avoiding a redundant file round-trip.
        """
        opts = (options or PostProcessOptions()).validated(self._settings)
        return self._run(image, opts)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _load(self, source: Path) -> Image.Image:
        try:
            with Image.open(source) as probe:
                probe.verify()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise AppError(
                "invalid_image",
                "File không phải ảnh hợp lệ hoặc đã bị hỏng.",
                400,
                detail={"file": source.name},
            ) from exc

        try:
            image = Image.open(source)
            image.load()
        except Exception as exc:
            raise AppError("invalid_image", "Không giải mã được dữ liệu ảnh.", 400) from exc

        image = ImageOps.exif_transpose(image)
        if not _has_alpha(image):
            image.close()
            raise AppError(
                "missing_alpha",
                "Post-processing cần ảnh RGBA đã tách nền (có kênh alpha).",
                422,
                detail={"file": source.name},
            )
        return image.convert("RGBA")

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------
    def _run(
        self,
        image: Image.Image,
        opts: PostProcessOptions,
    ) -> tuple[Image.Image, PostProcessResult]:
        import numpy as np

        started = time.perf_counter()
        timings: dict[str, int] = {}

        if not _has_alpha(image):
            raise AppError(
                "missing_alpha",
                "Post-processing cần ảnh RGBA đã tách nền (có kênh alpha).",
                422,
                detail={"mode": image.mode},
            )
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        source_w, source_h = image.size
        # Own writable buffer; the PIL image can then be released.
        rgba = np.asarray(image, dtype=np.uint8).copy()
        del image

        rgba, crop_box = self._stage_crop(rgba, opts, timings)
        # Opaque core (alpha == 255) captured once: colour source for every
        # defringe sweep, immune to erosion/refinement shrinking it later.
        key = parse_key(opts.matte_key)
        cleanup: dict[str, int] | None = None
        if key is not None:
            rgba, defringed, cleanup = self._stage_key_cleanup(rgba, key, opts, timings)
            rgba, erosion_applied = self._stage_erosion(rgba, opts, timings)
            if erosion_applied:
                _bleed_hidden(rgba)
            refined = repaired = False
        else:
            core = (rgba[:, :, 3] == 255).astype(np.uint8)
            rgba, defringed = self._stage_defringe(rgba, core, opts, timings)
            rgba, erosion_applied = self._stage_erosion(rgba, opts, timings)
            alpha_floor = self._alpha_floor()
            rgba, refined, repaired = self._stage_edge_refine(
                rgba, core, opts, timings, alpha_floor
            )
            del core
        rgba, paste = self._stage_canvas(rgba, opts, timings)

        alpha = rgba[:, :, 3]
        alpha_min = int(alpha.min())
        alpha_max = int(alpha.max())
        transparent_ratio = round(float((alpha < 255).mean()), 4)
        content_h, content_w = rgba.shape[:2]
        content_offset: tuple[int, int] | None = None
        if paste is not None:
            paste_left, paste_top, content_w, content_h = paste
            content_offset = (paste_left, paste_top)
        out_image = Image.fromarray(rgba, "RGBA")
        del rgba, alpha

        target = opts.canvas_size()
        result = PostProcessResult(
            output_path=None,
            source_width=source_w,
            source_height=source_h,
            crop_box=crop_box,
            crop_padding=opts.padding if opts.auto_crop else 0,
            defringe_applied=defringed or repaired,
            defringe_radius=opts.defringe_radius if (defringed or repaired) else 0,
            erosion_px=erosion_applied,
            edge_refined=refined,
            resized=target is not None,
            canvas_width=target[0] if target else None,
            canvas_height=target[1] if target else None,
            content_width=content_w,
            content_height=content_h,
            content_offset=content_offset,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            transparent_ratio=transparent_ratio,
            dpi=float(EXPORT_DPI),
            dpi_verified=False,
            stage_timings_ms=timings,
            processing_time_ms=int((time.perf_counter() - started) * 1000),
            output_size_bytes=0,
            edge_mode="key_unmatte" if key is not None else "legacy",
            edge_cleanup=cleanup,
        )
        return out_image, result

    def _alpha_floor(self) -> int:
        """Visibility floor for the edge-refinement stage (0-255)."""
        if self._settings is None:
            return DEFAULT_ALPHA_FLOOR
        return int(self._settings.alpha_visibility_floor)

    # ------------------------------------------------------------------
    # Stages (each frees its intermediates before returning)
    # ------------------------------------------------------------------
    @staticmethod
    def _stage_crop(
        rgba: np.ndarray,
        opts: PostProcessOptions,
        timings: dict[str, int],
    ) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
        """Trim transparent margins (alpha > threshold) and add safe padding."""
        if not opts.auto_crop:
            return rgba, None

        import numpy as np

        with _measure(timings, "auto_crop_ms"):
            mask = rgba[:, :, 3] > ALPHA_CROP_THRESHOLD
            if not mask.any():
                raise AppError(
                    "no_foreground",
                    "Ảnh không còn vùng hiển thị (alpha rỗng) nên không thể post-process.",
                    422,
                )
            rows = np.flatnonzero(mask.any(axis=1))
            cols = np.flatnonzero(mask.any(axis=0))
            height, width = mask.shape
            top = max(0, int(rows[0]) - opts.padding)
            bottom = min(height, int(rows[-1]) + 1 + opts.padding)
            left = max(0, int(cols[0]) - opts.padding)
            right = min(width, int(cols[-1]) + 1 + opts.padding)
            del mask, rows, cols
            cropped = rgba[top:bottom, left:right].copy()
        logger.debug(
            "Auto-crop | box=(%d, %d, %d, %d) | %dx%d -> %dx%d",
            left,
            top,
            right,
            bottom,
            width,
            height,
            cropped.shape[1],
            cropped.shape[0],
        )
        del rgba  # release the pre-crop frame promptly
        return cropped, (left, top, right, bottom)

    @staticmethod
    def _stage_key_cleanup(
        rgba: np.ndarray,
        key: tuple[int, int, int],
        opts: PostProcessOptions,
        timings: dict[str, int],
    ) -> tuple[np.ndarray, bool, dict[str, int]]:
        """Key-aware rim cleanup for chroma cutouts (replaces defringe + edge_refine).

        1. despeckle: drop faint key-spill dust and tiny faint islands;
        2. unmatte: rim pixels take the clean design colour they were mixed
           from (alpha untouched → soft, continuous transition, no on/off
           specks; holes and gaps keep their exact alpha);
        3. bleed: invisible pixels take the nearest design colour so resizing
           and the 4x upscale cannot pull the key back into the edge.
        """
        stats = {"spill_px": 0, "ghost_px": 0, "despilled_px": 0, "see_through_px": 0,
                 "palette_px": 0, "neutral_px": 0, "speck_px": 0, "unmatted_px": 0}
        with _measure(timings, "key_cleanup_ms"):
            stats["spill_px"], stats["ghost_px"] = _despeckle_key_noise(rgba, key)
            if opts.defringe:
                spill, tinted = _decontaminate_key(rgba, key, areas=opts.key_areas)
                stats.update(spill)
                stats["speck_px"] = _drop_key_specks(rgba, tinted)
                del tinted
                stats["unmatted_px"] = _unmatte_key(rgba, key)
            _bleed_hidden(rgba)
        logger.debug("Key cleanup | key=%s | %s", key, stats)
        return rgba, bool(opts.defringe), stats

    @staticmethod
    def _stage_defringe(
        rgba: np.ndarray,
        core: np.ndarray,
        opts: PostProcessOptions,
        timings: dict[str, int],
    ) -> tuple[np.ndarray, bool]:
        """Push core colours (alpha == 255) into semi-transparent pixels.

        Only the core region feeds the dilation, so fringe colours can never
        propagate back in; pixels outside the semi-transparent band keep
        their original colours untouched. ``core`` is captured once, right
        after cropping, so later stages cannot shrink it away.
        """
        if not opts.defringe:
            return rgba, False

        with _measure(timings, "defringe_ms"):
            if not core.any():
                logger.warning(
                    "Defringe skipped: no fully-opaque pixels to propagate colours from."
                )
                return rgba, False
            applied = _defringe_pass(rgba, core, opts.defringe_radius)
        return rgba, applied

    @staticmethod
    def _stage_erosion(
        rgba: np.ndarray,
        opts: PostProcessOptions,
        timings: dict[str, int],
    ) -> tuple[np.ndarray, int]:
        """Erode the alpha mask while protecting thin strokes and glyphs."""
        px = opts.erosion_px
        if px <= 0:
            return rgba, 0

        import cv2
        import numpy as np

        with _measure(timings, "erosion_ms"):
            alpha = np.ascontiguousarray(rgba[:, :, 3])
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (_STRUCT_SIZE, _STRUCT_SIZE)
            )
            eroded = cv2.erode(alpha, kernel, iterations=px)
            # Thin-detail protection: everything morphological opening wipes
            # out (strokes/glyphs thinner than ~2*px) keeps its original
            # alpha, so small text survives; only the bulk silhouette is
            # pulled in.
            opened = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel, iterations=px)
            del alpha, kernel
            thin = (rgba[:, :, 3] > 0) & (opened == 0)
            del opened
            final = np.where(thin, rgba[:, :, 3], eroded)
            del eroded, thin
            rgba[:, :, 3] = final
            del final
            if not (rgba[:, :, 3] > 0).any():
                raise AppError(
                    "no_foreground",
                    f"erosion_px={px} đã xóa sạch vùng hiển thị; hãy giảm giá trị này.",
                    422,
                )
        return rgba, px

    @staticmethod
    def _stage_edge_refine(
        rgba: np.ndarray,
        core: np.ndarray,
        opts: PostProcessOptions,
        timings: dict[str, int],
        alpha_floor: int,
    ) -> tuple[np.ndarray, bool, bool]:
        """Smooth the alpha contour, then repair the shoulder smoothing adds.

        Gaussian smoothing + contrast LUT keeps the 50% crossing (and the
        silhouette position) fixed while narrowing the ramp; a coverage
        guard then keeps every pixel on its side of the 50 % line, so no
        stroke pixel is lost and no gap is filled. Hairline
        strokes and small glyphs — anything morphological opening at 3x3
        wipes out — keep their original alpha, because the Gaussian ramp
        would otherwise fade a 1px stroke to ~30% opacity; this is the same
        thin-detail rule the erosion stage applies. The visibility floor
        (``alpha_floor``, from ``Settings.alpha_visibility_floor``) is applied
        after that restore, so ghost speckle the model's per-image min-max
        mask stretch amplified into thin sub-visible alpha is zeroed too —
        with the floor kept below real stroke opacity, small text survives.
        With ``alpha_floor=0`` nothing is floored. The smoothing creates a
        fresh ~1px semi-transparent shoulder around hard alpha edges; when
        defringe is enabled, one more sweep with the captured core
        re-colours that shoulder so it carries object colours instead of
        the background that used to surround the cutout.
        """
        if not opts.edge_refine:
            return rgba, False, False

        import cv2
        import numpy as np

        repaired = False
        with _measure(timings, "edge_refine_ms"):
            alpha = np.ascontiguousarray(rgba[:, :, 3])
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (_STRUCT_SIZE, _STRUCT_SIZE)
            )
            opened = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel, iterations=1)
            del kernel
            thin = (alpha > 0) & (opened == 0)
            del opened
            smoothed = cv2.GaussianBlur(
                alpha,
                (_EDGE_BLUR_KSIZE, _EDGE_BLUR_KSIZE),
                sigmaX=_EDGE_BLUR_SIGMA,
                borderType=cv2.BORDER_REPLICATE,
            )
            refined_alpha = cv2.LUT(smoothed, _edge_lut())
            del smoothed
            refined_alpha[thin] = alpha[thin]
            del thin
            # Coverage guard: smoothing may soften a contour but never move a
            # pixel across the 50 % line. A stroke pixel (alpha >= 128) stays
            # visible, so stroke ends, diagonals and 2-3 px lines cannot break
            # into dashes; a gap pixel stays a gap, so close strokes do not
            # merge into blobs.
            solid = alpha >= 128
            refined_alpha = np.where(
                solid, np.maximum(refined_alpha, 128), np.minimum(refined_alpha, 127)
            ).astype(np.uint8)
            del solid, alpha
            if alpha_floor > 0:
                refined_alpha[refined_alpha < alpha_floor] = 0
            rgba[:, :, 3] = refined_alpha
            del refined_alpha
            if not (rgba[:, :, 3] > 0).any():
                raise AppError(
                    "no_foreground",
                    f"Sàn alpha={alpha_floor} đã xóa sạch vùng hiển thị; "
                    "hãy giảm alpha_visibility_floor.",
                    422,
                )
            if opts.defringe and core.any():
                repaired = _defringe_pass(rgba, core, opts.defringe_radius)
        return rgba, True, repaired

    @staticmethod
    def _stage_canvas(
        rgba: np.ndarray,
        opts: PostProcessOptions,
        timings: dict[str, int],
    ) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
        """Scale the artwork (aspect preserved) and centre it on the canvas.

        Returns the canvas array plus the pasted artwork box
        ``(left, top, width, height)``, or ``None`` when no canvas applies.
        """
        target = opts.canvas_size()
        if target is None:
            return rgba, None

        import numpy as np

        canvas_w, canvas_h = target
        if opts.canvas_padding * 2 >= min(canvas_w, canvas_h):
            raise AppError(
                "invalid_canvas_padding",
                f"canvas_padding={opts.canvas_padding} quá lớn cho khổ "
                f"{canvas_w}x{canvas_h}.",
                422,
            )

        with _measure(timings, "canvas_ms"):
            height, width = rgba.shape[:2]
            avail_w = canvas_w - 2 * opts.canvas_padding
            avail_h = canvas_h - 2 * opts.canvas_padding
            scale = min(avail_w / width, avail_h / height)
            new_w = max(1, min(avail_w, int(round(width * scale))))
            new_h = max(1, min(avail_h, int(round(height * scale))))

            content = _resize_premultiplied(rgba, (new_w, new_h), scale < 1.0)
            del rgba

            canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
            left = (canvas_w - new_w) // 2
            top = (canvas_h - new_h) // 2
            canvas[top : top + new_h, left : left + new_w] = content
            del content
        logger.debug(
            "Canvas | %dx%d | content %dx%d at (%d, %d) | scale=%.4f",
            canvas_w,
            canvas_h,
            new_w,
            new_h,
            left,
            top,
            scale,
        )
        return canvas, (left, top, new_w, new_h)

    # ------------------------------------------------------------------
    # Export verification
    # ------------------------------------------------------------------
    @staticmethod
    def _verify_written(
        destination: Path,
        expected_size: tuple[int, int],
        result: PostProcessResult,
    ) -> None:
        """Re-open the written PNG: pixel size must match, DPI when present."""
        try:
            with Image.open(destination) as check:
                if check.size != expected_size:
                    raise AppError(
                        "output_size_mismatch",
                        f"File ghi ra sai kích thước {check.size[0]}x{check.size[1]} "
                        f"(kỳ vọng {expected_size[0]}x{expected_size[1]}).",
                        500,
                    )
                dpi_info = check.info.get("dpi")
        except OSError as exc:
            raise AppError(
                "output_write_failed", "Không đọc lại được file kết quả.", 500
            ) from exc

        if dpi_info:
            dpi_x = float(dpi_info[0])
            result.dpi = round(dpi_x, 2)
            result.dpi_verified = abs(dpi_x - EXPORT_DPI) <= 1.0
            if not result.dpi_verified:
                logger.warning("Written DPI %s deviates from %d", dpi_x, EXPORT_DPI)
        else:
            logger.warning("Written PNG carries no DPI metadata.")
