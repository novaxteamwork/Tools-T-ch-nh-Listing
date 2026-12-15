"""Luồng 2: the photo is prepared before ChatGPT sees it.

1. Locate the print: on a ~512 px copy, edges of the slightly blurred photo
   (fabric weave and soft folds blur away, print edges stay) are closed into
   blobs; the blob nearest the centre plus every blob close to it is the
   design. Sanity checks (size, centre) fall back to the whole photo, so a
   design is never cut by a bad guess.
2. Crop that box (plus a margin) from the FULL-resolution upload.
3. Enlarge the crop so its long edge reaches ``target_side`` (Lanczos, at most
   4x; a larger crop is reduced to it).
4. Sharpen (unsharp mask: crisper letters, colours unchanged).

The result is saved next to the job (``source_flow2.jpg``) and sent to
ChatGPT instead of the 1500 px photo; Gemini QA still compares with the whole
original photo, so anything a crop would have cut is still caught.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps

FLOW2_FILENAME = "source_flow2.jpg"
_PROBE_SIDE = 512
_MIN_DETAIL_SHARE = 0.45  # share of the shirt's sharp detail the box must hold
_FABRIC_DELTA = 22.0  # Lab distance still counted as the shirt's fabric colour


@dataclass(frozen=True)
class Flow2Params:
    target_side: int = 2048
    padding: float = 0.08          # margin around the found print, share of its size
    min_padding: float = 0.025     # ...and at least this share of the photo's long edge
    sharpen_radius: float = 2.0
    sharpen_percent: int = 120
    sharpen_threshold: int = 3
    jpeg_quality: int = 92
    max_enlarge: float = 4.0
    min_area: float = 0.02         # found box below this share of the photo: not trusted
    max_area: float = 0.95         # above: the print fills the photo, keep it whole


def _probe(image: Image.Image) -> tuple[np.ndarray, float]:
    width, height = image.size
    scale = min(1.0, _PROBE_SIDE / max(width, height))
    small = image.convert("RGB")
    if scale < 1:
        small = small.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.BILINEAR)
    arr = np.asarray(small.filter(ImageFilter.GaussianBlur(1.6)), dtype=np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32), scale


def _edge_strength(lab: np.ndarray) -> np.ndarray:
    grad = np.zeros(lab.shape[:2], np.float32)
    for ch in range(3):
        gx = cv2.Sobel(lab[..., ch], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab[..., ch], cv2.CV_32F, 0, 1, ksize=3)
        grad = np.maximum(grad, np.hypot(gx, gy))
    return grad


def _shirt_region(lab: np.ndarray, grad: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(shirt with its holes filled, its convex hull, fabric-coloured mask) or None. The fabric colour is
    the most common colour of the smooth pixels in the middle of the photo;
    the shirt is the fabric-coloured area around the centre, its holes (the
    print) filled."""
    h, w = grad.shape
    y0, y1, x0, x1 = int(h * 0.2), int(h * 0.8), int(w * 0.2), int(w * 0.8)
    mid, mid_grad = lab[y0:y1, x0:x1].reshape(-1, 3), grad[y0:y1, x0:x1].reshape(-1)
    smooth = mid[mid_grad <= np.percentile(mid_grad, 40)]
    if len(smooth) < 50:
        return None
    bins = (smooth // 16).astype(np.int32)
    codes = bins[:, 0] * 256 + bins[:, 1] * 16 + bins[:, 2]
    top = np.bincount(codes).argmax()
    fabric = smooth[codes == top].mean(axis=0)
    like = (np.linalg.norm(lab - fabric, axis=2) < _FABRIC_DELTA).astype(np.uint8)
    k = max(3, round(0.02 * max(h, w)) | 1)
    like = cv2.morphologyEx(like, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    count, labels, _, _ = cv2.connectedComponentsWithStats(like, connectivity=4)
    if count < 2:
        return None
    centre = labels[y0:y1, x0:x1]
    overlap = np.bincount(centre.reshape(-1), minlength=count)
    overlap[0] = 0
    shirt = (labels == overlap.argmax()).astype(np.uint8)
    # Fill the holes of the shirt (the print): everything not reachable from the photo border.
    pad = np.pad(1 - shirt, 1, constant_values=1).astype(np.uint8)
    cv2.floodFill(pad, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 2)
    filled = (pad[1:-1, 1:-1] != 2).astype(np.uint8)
    if filled.mean() > 0.97 or filled.mean() < 0.05:
        return None
    # A print that reaches the collar / an arm / hair is not a closed hole: the
    # shirt's convex hull also covers it.
    hull = filled.copy()
    points = cv2.findNonZero(shirt)
    if points is not None:
        cv2.fillConvexPoly(hull, cv2.convexHull(points), 1)
    return filled, hull, shirt


def _boxes(mask: np.ndarray) -> list[tuple[float, list[int]]]:
    h, w = mask.shape
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    found = []
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if area < 0.0015 * w * h:
            continue
        if (x <= 1 and x + bw >= w - 1) or (y <= 1 and y + bh >= h - 1):
            continue  # spans the photo: shirt outline / table / person, not the print
        dist = float(np.hypot((centroids[i][0] - w / 2) / w, (centroids[i][1] - h / 2) / h))
        found.append((dist, [int(x), int(y), int(x + bw), int(y + bh)]))
    return sorted(found)


def _grow(found: list[tuple[float, list[int]]], gap: float) -> list[int] | None:
    """The blob nearest the centre, grown by every blob within ``gap`` of it."""
    if not found or found[0][0] > 0.3:
        return None
    box = list(found[0][1])
    merged = True
    while merged:
        merged = False
        for _, other in found:
            if other[0] >= box[0] and other[1] >= box[1] and other[2] <= box[2] and other[3] <= box[3]:
                continue
            if (other[0] - gap <= box[2] and other[2] + gap >= box[0]
                    and other[1] - gap <= box[3] and other[3] + gap >= box[1]):
                box = [min(box[0], other[0]), min(box[1], other[1]), max(box[2], other[2]), max(box[3], other[3])]
                merged = True
    return box


def _touching(box: list[int], mask: np.ndarray, gap: float) -> list[int]:
    """``box`` widened by every blob of ``mask`` with a pixel within ``gap``
    of it (one pass; blobs spanning the photo are ignored)."""
    h, w = mask.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    g = round(gap)
    window = labels[max(0, box[1] - g):min(h, box[3] + g), max(0, box[0] - g):min(w, box[2] + g)]
    out = list(box)
    for i in np.unique(window):
        if i == 0:
            continue
        x, y, bw, bh, area = stats[i]
        if area < 0.0015 * w * h or (x <= 1 and x + bw >= w - 1) or (y <= 1 and y + bh >= h - 1):
            continue
        out = [min(out[0], x), min(out[1], y), max(out[2], x + bw), max(out[3], y + bh)]
    return [int(v) for v in out]


def locate_design(image: Image.Image) -> tuple[tuple[int, int, int, int], str]:
    """((x0, y0, x1, y1) in ``image`` pixels, "detected" | "whole")."""
    width, height = image.size
    lab, scale = _probe(image)
    grad = _edge_strength(lab)
    h, w = grad.shape
    edges = (grad >= max(40.0, float(np.percentile(grad, 92)) * 0.6)).astype(np.uint8)
    close = max(3, round(0.03 * max(h, w)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
    region = _shirt_region(lab, grad)
    box = None
    if region is not None:
        filled, hull, shirt = region
        # The shirt's own outline (collar, sleeves, hem) is not print: look a little inside it.
        inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
        filled, hull = cv2.erode(filled, inner), cv2.erode(hull, inner)
        # The print: inside the shirt, not fabric-coloured, or with a sharp edge.
        marks = ((shirt == 0) | (edges == 1)).astype(np.uint8)
        opened = np.ones((3, 3), np.uint8)
        ink = cv2.morphologyEx(marks & filled, cv2.MORPH_OPEN, opened)
        box = _grow(_boxes(cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)), 0.05 * max(h, w))
        if box is not None:
            # Never cut what the closed-hole test missed (a print running into the
            # collar or hair): ink inside the shirt's hull touching the box joins
            # it, once (no chaining out into the background).
            near = cv2.morphologyEx(marks & hull, cv2.MORPH_OPEN, opened)
            box = _touching(box, cv2.morphologyEx(near, cv2.MORPH_CLOSE, kernel), 0.03 * max(h, w))
            # ...and so does any sharp-edged blob crossing the box border.
            box = _touching(box, cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel), 0.0)
    if box is None:
        box = _grow(_boxes(cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)), 0.05 * max(h, w))
    if box is None:
        return (0, 0, width, height), "whole"
    # Trust the box only when it holds most of the sharp detail on the shirt:
    # a print the detector half-missed (low contrast photo print) keeps the whole photo.
    area = region[1] if region is not None else np.ones_like(edges)
    detail = edges & area
    inside = detail[box[1]:box[3], box[0]:box[2]].sum()
    if detail.sum() and inside / float(detail.sum()) < _MIN_DETAIL_SHARE:
        return (0, 0, width, height), "whole"
    x0, y0, x1, y1 = (round(v / scale) for v in box)
    return (max(0, x0), max(0, y0), min(width, x1), min(height, y1)), "detected"


def preprocess(src: Path, dst: Path, params: Flow2Params = Flow2Params()) -> dict:
    """Crop + enlarge + sharpen ``src`` (the original upload) into ``dst``
    (JPEG). Returns what was done, for the job record and the page."""
    with Image.open(src) as probe:
        image = ImageOps.exif_transpose(probe)
        if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, (255, 255, 255))
            image.paste(rgba, mask=rgba.getchannel("A"))
        else:
            image = image.convert("RGB")
    width, height = image.size
    (x0, y0, x1, y1), method = locate_design(image)
    share = (x1 - x0) * (y1 - y0) / float(width * height)
    if method == "detected" and not params.min_area <= share <= params.max_area:
        method = "whole"
    if method == "whole":
        x0, y0, x1, y1 = 0, 0, width, height
    else:
        pad = max(params.padding * max(x1 - x0, y1 - y0), params.min_padding * max(width, height))
        x0, y0 = max(0, round(x0 - pad)), max(0, round(y0 - pad))
        x1, y1 = min(width, round(x1 + pad)), min(height, round(y1 + pad))
    crop = image.crop((x0, y0, x1, y1))
    long_side = max(crop.size)
    factor = min(params.max_enlarge, params.target_side / long_side)
    if abs(factor - 1) > 0.01:
        size = (max(1, round(crop.width * factor)), max(1, round(crop.height * factor)))
        crop = crop.resize(size, Image.Resampling.LANCZOS)
    crop = crop.filter(ImageFilter.UnsharpMask(radius=params.sharpen_radius, percent=params.sharpen_percent,
                                               threshold=params.sharpen_threshold))
    dst.parent.mkdir(parents=True, exist_ok=True)
    crop.save(dst, format="JPEG", quality=params.jpeg_quality, optimize=True, subsampling=0)
    return {
        "method": method,                       # detected = cropped to the print, whole = full photo kept
        "crop": [x0, y0, x1, y1],               # in the original upload's pixels
        "originalSize": [width, height],
        "cropShare": round((x1 - x0) * (y1 - y0) / float(width * height), 3),
        "scale": round(factor, 3),
        "width": crop.width,
        "height": crop.height,
        "sizeBytes": dst.stat().st_size,
        "storedAs": dst.name,
    }
