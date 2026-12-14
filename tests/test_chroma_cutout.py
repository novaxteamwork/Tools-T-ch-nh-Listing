"""Chroma-key cutout: thin strokes stay whole, no pin-holes, no key-coloured rims."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from pod_studio.services.chroma_cutout import fill_pinholes, remove_chroma_background

KEY = (252, 2, 251)  # the magenta ChatGPT really draws


def _cut(img: Image.Image, tmp_path) -> tuple[np.ndarray, object]:
    src, out = tmp_path / "src.png", tmp_path / "out.png"
    img.save(src)
    result = remove_chroma_background(src, out, tolerance=26)
    return np.asarray(Image.open(out)), result


def test_gaps_where_the_shirt_shows_stay_gaps_not_dark_strokes(tmp_path):
    # Light-blue line art (printed on a dark shirt): ChatGPT leaves the slits
    # between fur strokes as a blend of fur and key. They are the shirt
    # showing through: see-through, never turned into new dark strokes.
    img = Image.new("RGB", (200, 160), KEY)
    d = ImageDraw.Draw(img)
    d.rectangle([30, 30, 170, 130], fill=(140, 220, 240))
    for x in range(50, 160, 12):
        d.line([(x, 45), (x + 6, 115)], fill=(185, 125, 245), width=2)  # ~half fur, half key
    rgba, _ = _cut(img, tmp_path)
    alpha = rgba[..., 3].astype(int)
    probe = Image.new("L", (200, 160), 0)
    for x in range(50, 160, 12):
        ImageDraw.Draw(probe).line([(x, 45), (x + 6, 115)], fill=255, width=1)
    slit = (np.asarray(probe) > 0) & (np.arange(160)[:, None] > 50) & (np.arange(160)[:, None] < 110)
    assert alpha[slit].max() < 200  # the slits are see-through
    visible = rgba[..., :3].astype(int)[slit & (alpha > 0)]
    assert visible.max(axis=1).min() > 120  # whatever is left is fur colour, not a dark line
    assert alpha[35:42, 36:165].min() == 255 and alpha[5, 5] == 0


def test_hollow_double_line_stays_hollow(tmp_path):
    # A frame drawn as two dark strokes with a darkened key in between.
    img = Image.new("RGB", (160, 120), KEY)
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 140, 100], outline=(20, 20, 20), width=6)
    d.rectangle([22, 22, 138, 98], outline=(90, 8, 80), width=2)  # shaded key channel
    rgba, _ = _cut(img, tmp_path)
    alpha = rgba[..., 3]
    assert (alpha[22:24, 30:130] == 0).all()  # channel inside the double line: transparent
    assert (alpha[20, 30:130] == 255).all() and (alpha[25, 30:130] == 255).all()  # both strokes kept
    assert alpha[60, 80] == 0 and alpha[5, 5] == 0


def test_thin_stroke_on_key_stays_continuous_without_pink_rim(tmp_path):
    # A 1 px cream outline drawn with anti-aliasing on the key.
    big = Image.new("RGB", (800, 640), KEY)
    ImageDraw.Draw(big).ellipse([100, 100, 700, 540], outline=(250, 230, 180), width=5)
    img = big.resize((200, 160), Image.LANCZOS)
    rgba, _ = _cut(img, tmp_path)
    alpha = rgba[..., 3]
    import cv2

    count, _ = cv2.connectedComponents((alpha >= 128).astype(np.uint8), connectivity=8)
    assert count - 1 == 1  # one closed outline, not dashes
    visible = alpha > 0
    rgb = rgba[..., :3].astype(int)
    pink = visible & (np.minimum(rgb[..., 0], rgb[..., 2]) - rgb[..., 1] > 40)
    assert not pink.any()


def test_fill_pinholes_only_fills_tiny_enclosed_specks():
    alpha = np.zeros((40, 40), np.uint8)
    alpha[5:35, 5:35] = 255
    rgb = np.full((40, 40, 3), (10, 120, 30), np.uint8)
    alpha[10, 10] = 0             # 1 px pin-hole
    alpha[20:22, 20] = 0          # 2 px pin-hole
    alpha[26:30, 26:30] = 0       # 16 px: a real gap, kept
    rgb[10, 10] = (255, 0, 255)
    filled = fill_pinholes(alpha, rgb)
    assert filled == 2
    assert alpha[10, 10] == 255 and alpha[20, 20] == 255 and alpha[21, 20] == 255
    assert tuple(rgb[10, 10]) == (10, 120, 30)
    assert (alpha[26:30, 26:30] == 0).all()
    assert alpha[0, 0] == 0
