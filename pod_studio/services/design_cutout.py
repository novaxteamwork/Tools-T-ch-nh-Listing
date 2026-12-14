"""Background removal for flat designs returned by Gemini / ChatGPT.

The AI models draw the design on a plain (usually white) background. A
segmentation model such as isnet treats small text and thin strokes as
background noise and erases them, so for these images the background is
removed by colour instead:

1. The background colour is sampled from the four corners.
2. Pixels within ``tolerance`` of that colour that are connected to the image
   border (flood fill, 4-connected) become fully transparent. Background-
   coloured areas enclosed by the design are handled by ``holes``:
   "auto" removes every enclosed area that is flat pure / near white
   (brightness > 242 and saturation < 12, or within 8 of the background
   colour, with no shading inside) whatever its size: gaps between leaves
   and branches, the space under a neck or between arms, letter counters.
   It also removes any area separated from the outside by a thin wall only.
   Cream / ivory areas with a warm tint or shading inside (fur, petals, a
   unicorn's body) are kept. "thin" removes only the areas behind a thin
   wall (letter counters) and keeps every larger white area: for white-filled
   outlined lettering or white eyes. "keep" keeps them all; "remove" removes
   them all.
3. Pixels in a thin band around the removed area (the anti-aliased edges)
   get an alpha proportional to how far their colour is from the
   background, and the background tint is removed from their colour
   ("colour to alpha" un-mixing), so dark text keeps crisp edges with no
   white halo.
4. Micro-gap / halo cleanup: light, low-saturation pixels still kept within
   2 px of a removed area AND next to dark strokes (branches, outlines) are
   re-computed by colour-to-alpha without the depth protection, so the pale
   fringe left in narrow gaps between leaves disappears.

Every pixel that differs from the background by more than ``tolerance`` is
kept: text and fine details are never removed.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

MODEL_NAME = "design-colorkey"
DEFAULT_TOLERANCE = 26
MIN_TOLERANCE = 5
MAX_TOLERANCE = 50
EDGE_PX = 3          # width of the anti-aliasing band that gets soft alpha
CORNER_PX = 12       # size of the square sampled in each corner
HOLE_MODES = ("auto", "thin", "keep", "remove")
# "auto": what counts as background-white inside the design.
WHITE_BRIGHTNESS = 242      # mean of R, G, B above this...
WHITE_SATURATION = 12       # ...and HSV saturation (0–255) below this
NEAR_BG_DISTANCE = 8        # or this close to the sampled background colour
FLAT_WHITE_SHARE = 0.9      # share of a hole's (inner) pixels that must be flat white
# Micro-gap / halo cleanup.
FRINGE_PX = 2.5             # distance to the removed area
DARK_BRIGHTNESS = 150       # "dark stroke" pixels (branches, outlines)
FRINGE_SATURATION = 40


@dataclass
class DesignCutoutResult:
    output_path: Path
    model: str
    device: str
    providers: list[str]
    model_cached: bool
    model_load_ms: int
    processing_time_ms: int
    input_format: str
    input_width: int
    input_height: int
    output_width: int
    output_height: int
    alpha_min: int
    alpha_max: int
    transparent_ratio: float
    method: str
    tolerance: int
    holes: str
    background_color: str
    background_uniform: bool
    holes_removed: int
    holes_kept: int
    white_holes_removed: int = 0
    fringe_pixels_cleaned: int = 0
    # chroma_cutout: key colour drawn by ChatGPT, or fallback to this module.
    chroma_key: str | None = None
    chroma_fallback: bool = False
    spill_pixels_cleaned: int = 0
    pinholes_filled: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["output_path"] = str(self.output_path)
        return data


def _load_rgb(path: Path) -> tuple[np.ndarray, str]:
    with Image.open(path) as im:
        fmt = im.format or "PNG"
        im = im.convert("RGBA")
        flat = Image.new("RGBA", im.size, (255, 255, 255, 255))
        flat.alpha_composite(im)
        return np.asarray(flat.convert("RGB"), dtype=np.float32), fmt


def sample_background(rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    """Median colour of the four corners; ``uniform`` if they agree."""
    h, w, _ = rgb.shape
    k = max(1, min(CORNER_PX, h // 4, w // 4))
    corners = [rgb[:k, :k], rgb[:k, -k:], rgb[-k:, :k], rgb[-k:, -k:]]
    medians = np.array([np.median(c.reshape(-1, 3), axis=0) for c in corners])
    bg = np.median(medians, axis=0)
    uniform = bool(np.abs(medians - bg).max() <= 12)
    return bg, uniform


def _colour_to_alpha(rgb: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Smallest alpha such that rgb = a*F + (1-a)*bg with F a valid colour."""
    above = np.where(bg < 255, (rgb - bg) / np.maximum(255 - bg, 1e-6), 0)
    below = np.where(bg > 0, (bg - rgb) / np.maximum(bg, 1e-6), 0)
    per_channel = np.where(rgb >= bg, above, below)
    return np.clip(per_channel.max(axis=2), 0, 1)


def _flat_white(rgb: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Pure / near-white with no tint: brightness > 242 and saturation < 12,
    or practically the background colour itself (ivory backgrounds)."""
    brightness = rgb.mean(axis=2)
    top = rgb.max(axis=2)
    saturation = np.where(top > 0, (top - rgb.min(axis=2)) / np.maximum(top, 1e-6) * 255, 0)
    near_bg = np.abs(rgb - bg).max(axis=2) <= NEAR_BG_DISTANCE
    return ((brightness > WHITE_BRIGHTNESS) & (saturation < WHITE_SATURATION)) | near_bg


def _white_hole_labels(labels: np.ndarray, hole_labels: np.ndarray, flat: np.ndarray, count: int) -> np.ndarray:
    """Holes that are flat white throughout (shading / warm tint → kept).
    Judged on each hole's inner pixels: its 1-px rim is blended with the
    surrounding stroke and would make every small gap look "shaded"."""
    if not hole_labels.size:
        return hole_labels
    is_hole = np.isin(labels, hole_labels)
    inner = cv2.erode(is_hole.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    lab = labels.ravel()
    total = np.bincount(lab[is_hole.ravel()], minlength=count)
    total_flat = np.bincount(lab[(is_hole & flat).ravel()], minlength=count)
    core = np.bincount(lab[inner.ravel()], minlength=count)
    core_flat = np.bincount(lab[(inner & flat).ravel()], minlength=count)
    use_core = core[hole_labels] >= 4
    share = np.where(
        use_core,
        core_flat[hole_labels] / np.maximum(core[hole_labels], 1),
        total_flat[hole_labels] / np.maximum(total[hole_labels], 1),
    )
    return hole_labels[share >= FLAT_WHITE_SHARE]


def remove_flat_background(
    input_path: Path,
    output_path: Path,
    *,
    tolerance: int = DEFAULT_TOLERANCE,
    holes: str = "auto",
) -> DesignCutoutResult:
    if holes not in HOLE_MODES:
        raise ValueError(f"holes must be one of {HOLE_MODES}")
    started = time.perf_counter()
    tolerance = int(min(MAX_TOLERANCE, max(MIN_TOLERANCE, tolerance)))
    rgb, fmt = _load_rgb(input_path)
    h, w, _ = rgb.shape
    bg, uniform = sample_background(rgb)

    # 1. Background-coloured pixels.
    distance = np.abs(rgb - bg).max(axis=2)
    candidate = (distance <= tolerance).astype(np.uint8)

    # 2. Keep only the ones connected to the border (flood fill from edges).
    count, labels = cv2.connectedComponents(candidate, connectivity=4)
    edge_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    edge_labels = edge_labels[edge_labels != 0]
    outside = np.isin(labels, edge_labels)
    background = outside.copy()
    hole_labels = np.setdiff1d(np.unique(labels[candidate.astype(bool) & ~outside]), edge_labels)
    removed = 0
    white_removed = 0
    if hole_labels.size and holes != "keep":
        if holes == "remove":
            remove = hole_labels
        else:
            # a) "auto": flat pure/near-white areas, any size (gaps between
            #    leaves, under a neck, between arms...)
            white = (_white_hole_labels(labels, hole_labels, _flat_white(rgb, bg), count)
                     if holes == "auto" else hole_labels[:0])
            # b) anything behind a thin wall only (letter counters)
            wall = cv2.distanceTransform((~outside).astype(np.uint8), cv2.DIST_L2, 5)
            limit = max(6.0, 0.01 * min(h, w))
            mins = np.full(count, np.inf, dtype=np.float32)
            np.minimum.at(mins, labels.ravel(), wall.ravel())
            thin = hole_labels[mins[hole_labels] <= limit]
            remove = np.union1d(white, thin)
            white_removed = int(white.size)
        background |= np.isin(labels, remove)
        removed = int(remove.size)

    # 3. Soft alpha + colour un-mixing in the band around the background.
    alpha = np.ones((h, w), dtype=np.float32)
    alpha[background] = 0
    out = rgb.copy()
    if background.any():
        # Distance (px) of every kept pixel to the nearest removed pixel.
        depth = cv2.distanceTransform((~background).astype(np.uint8), cv2.DIST_L2, 3)
        band = ~background & (depth <= EDGE_PX + 0.5)
        if band.any():
            pixels = rgb[band]
            raw = _colour_to_alpha(pixels[:, None, :], bg)[:, 0]
            cut = tolerance / 255.0
            soft = np.clip((raw - cut) / (1 - cut), 0, 1)
            # Deeper pixels are surely design (protects light objects that
            # touch the background from being eaten away).
            floor = np.clip((depth[band] - 1) / EDGE_PX, 0, 1)
            final = np.maximum(soft, floor)
            alpha[band] = final
            # Remove the background tint for the alpha actually used:
            # F = (C - (1 - a) * B) / a, so on white the pixel looks exactly
            # as before (also where the depth floor decided the alpha).
            safe = np.maximum(final, 1e-3)[:, None]
            out[band] = np.clip((pixels - (1 - safe) * bg) / safe, 0, 255)
        out[background] = bg

    # 4. Micro-gap / halo cleanup next to dark strokes.
    cleaned = 0
    if background.any():
        near = ~background & (cv2.distanceTransform((~background).astype(np.uint8), cv2.DIST_L2, 3) <= FRINGE_PX)
        brightness = rgb.mean(axis=2)
        top = rgb.max(axis=2)
        saturation = np.where(top > 0, (top - rgb.min(axis=2)) / np.maximum(top, 1e-6) * 255, 0)
        light = (np.abs(rgb - bg).max(axis=2) <= 2.5 * tolerance + 20) & (saturation < FRINGE_SATURATION)
        dark = (brightness < DARK_BRIGHTNESS).astype(np.uint8)
        by_dark = cv2.dilate(dark, np.ones((5, 5), np.uint8)).astype(bool)
        fringe = near & light & by_dark & ~dark.astype(bool)
        if fringe.any():
            pixels = rgb[fringe]
            raw = _colour_to_alpha(pixels[:, None, :], bg)[:, 0]
            cut = tolerance / 255.0
            soft = np.clip((raw - cut) / (1 - cut), 0, 1)
            alpha[fringe] = np.minimum(alpha[fringe], soft)
            safe = np.maximum(raw, 1e-3)[:, None]
            out[fringe] = np.clip((pixels - (1 - safe) * bg) / safe, 0, 255)
            cleaned = int(fringe.sum())

    alpha8 = np.round(alpha * 255).astype(np.uint8)
    rgba = np.dstack([np.round(out).astype(np.uint8), alpha8])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(output_path, "PNG", optimize=False)

    return DesignCutoutResult(
        output_path=output_path,
        model=MODEL_NAME,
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
        method="design",
        tolerance=tolerance,
        holes=holes,
        background_color="#%02X%02X%02X" % tuple(int(round(v)) for v in bg),
        background_uniform=uniform,
        holes_removed=removed,
        holes_kept=int(hole_labels.size) - removed,
        white_holes_removed=white_removed,
        fringe_pixels_cleaned=cleaned,
    )
