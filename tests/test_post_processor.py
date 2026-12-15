"""Mode A post-processing acceptance tests — engine + POST /api/process/post.

Run: .venv\\Scripts\\python.exe -m pytest tests\\test_post_processor.py -q

Every image-processing assertion runs on real synthetic RGBA images through
the actual Pillow/OpenCV pipeline — the pipeline itself is never mocked.
The only model-dependent test is the end-to-end chained one, which reuses
the ISNet session already warmed by tests/test_local_removal.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from pod_studio.core.config import Settings
from pod_studio.core.errors import AppError
from pod_studio.services.post_processor import (
    EROSION_MAX_PX,
    KEY_NOISE_MAX_ALPHA,
    PostProcessOptions,
    PostProcessor,
)
from tests.conftest import make_detailed_artwork


# ---------------------------------------------------------------------------
# Synthetic RGBA builders
# ---------------------------------------------------------------------------
def make_thin_strokes_image(size: tuple[int, int] = (420, 320)):
    """Transparent background, opaque core, 1px/2px strokes and small text."""
    w, h = size
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 180, 120], fill=(30, 60, 160, 255))  # solid core
    d.line([(220, 50), (w - 40, 50)], fill=(200, 30, 30, 255), width=1)
    d.line([(220, 80), (w - 40, 80)], fill=(200, 30, 30, 255), width=2)
    d.line([(250, 140), (250, h - 40)], fill=(200, 30, 30, 255), width=1)
    d.line([(300, 140), (300, h - 40)], fill=(200, 30, 30, 255), width=2)
    d.text((330, 150), "Ab1 12", fill=(20, 20, 20, 255))
    boxes = {
        "core": (20, 20, 181, 121),
        "line_1px_h": (220, 48, 381, 53),
        "line_2px_h": (220, 77, 381, 84),
        "line_1px_v": (247, 140, 254, 283),
        "line_2px_v": (297, 140, 304, 283),
        "text": (326, 146, 392, 168),
    }
    return img, boxes


def make_fringed_cutout(
    fringe_rgb: tuple[int, int, int],
    size: int = 160,
    core_radius: int = 40,
    ring_radius: int = 55,
    ring_alpha: int = 110,
):
    """Opaque core disc wrapped in a semi-transparent fringe ring."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = size // 2
    d.ellipse(
        [c - ring_radius, c - ring_radius, c + ring_radius, c + ring_radius],
        fill=(*fringe_rgb, ring_alpha),
    )
    d.ellipse(
        [c - core_radius, c - core_radius, c + core_radius, c + core_radius],
        fill=(190, 40, 60, 255),
    )
    return img, c


def make_full_bleed_artwork(size: tuple[int, int] = (600, 800)) -> Image.Image:
    """Fully opaque gradient artwork — no transparent margins."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    r = (xx * 255 // w).astype(np.uint8)
    g = (yy * 255 // h).astype(np.uint8)
    b = np.full((h, w), 90, dtype=np.uint8)
    alpha = np.full((h, w), 255, dtype=np.uint8)
    return Image.fromarray(np.dstack([r, g, b, alpha]), "RGBA")


def make_large_artwork(size: tuple[int, int] = (2200, 1600)) -> Image.Image:
    """Large RGBA cutout: noise-textured disc with a transparent margin."""
    w, h = size
    rng = np.random.default_rng(11)
    rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    radius = min(w, h) // 2 - 10
    mask = ((xx - w // 2) ** 2 + (yy - h // 2) ** 2) <= radius**2
    alpha[mask] = 255
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")


def make_soft_masked_artwork(size: int = 448) -> Image.Image:
    """Detailed artwork with a soft rembg-like alpha edge."""
    base = make_detailed_artwork(size).convert("RGBA")
    mask = Image.new("L", base.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [16, 16, size - 17, size - 17], radius=60, fill=255
    )
    mask = mask.filter(ImageFilter.GaussianBlur(2))
    base.putalpha(mask)
    return base


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _dilate(mask: np.ndarray, iterations: int) -> np.ndarray:
    """Square 3x3 binary dilation — mirrors the engine's MORPH_RECT kernel."""
    out = mask.copy()
    for _ in range(iterations):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        grown[1:, 1:] |= out[:-1, :-1]
        grown[1:, :-1] |= out[:-1, 1:]
        grown[:-1, 1:] |= out[1:, :-1]
        grown[:-1, :-1] |= out[1:, 1:]
        out = grown
    return out


def _max_alpha(arr: np.ndarray, box, dx: int = 0, dy: int = 0) -> int:
    x0, y0, x1, y1 = box
    return int(arr[y0 + dy : y1 + dy, x0 + dx : x1 + dx, 3].max())


@pytest.fixture(scope="module")
def processor() -> PostProcessor:
    # Default limits (8000 px / 36 MP) so the big canvas presets are allowed.
    return PostProcessor(Settings())


def run_processor(
    processor: PostProcessor,
    img: Image.Image,
    tmp_path: Path,
    options: PostProcessOptions | None = None,
):
    """Exercise the full file path: save source -> process -> verify export."""
    src = tmp_path / "src.png"
    img.save(src)
    out = tmp_path / "out.png"
    result = processor.process(src, out, options)
    return result, out


# ---------------------------------------------------------------------------
# Engine — thin detail protection (text 1-2 px, erosion=0, auto-crop)
# ---------------------------------------------------------------------------
def test_small_text_survives_defaults(processor, tmp_path):
    """Erosion=0 + auto-crop + defringe + edge refine: 1-2px strokes survive."""
    img, boxes = make_thin_strokes_image()
    result, out = run_processor(processor, img, tmp_path, PostProcessOptions())

    assert result.erosion_px == 0
    assert result.crop_box is not None  # auto-crop ran
    left, top, _, _ = result.crop_box
    arr = np.asarray(Image.open(out))
    assert Image.open(out).mode == "RGBA"

    for name in ("line_1px_h", "line_2px_h", "line_1px_v", "line_2px_v"):
        assert _max_alpha(arr, boxes[name], -left, -top) == 255, name
    # Antialiased text keeps essentially all of its peak opacity.
    assert _max_alpha(arr, boxes["text"], -left, -top) >= 240
    # Opaque core colours survive untouched.
    assert tuple(arr[60 - top, 100 - left][:3]) == (30, 60, 160)


def test_small_text_bit_exact_without_edge_refine(processor, tmp_path):
    img, _ = make_thin_strokes_image()
    result, out = run_processor(
        processor, img, tmp_path, PostProcessOptions(edge_refine=False)
    )
    left, top, right, bottom = result.crop_box
    src_alpha = np.asarray(img)[:, :, 3]
    out_alpha = np.asarray(Image.open(out))[:, :, 3]
    assert np.array_equal(out_alpha, src_alpha[top:bottom, left:right])


def test_auto_crop_trims_and_pads(processor, tmp_path):
    img = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse([100, 100, 200, 200], fill=(20, 120, 90, 255))
    result, out = run_processor(processor, img, tmp_path, PostProcessOptions())

    assert result.crop_box == (76, 76, 225, 225)
    check = Image.open(out)
    check.load()
    assert check.size == (149, 149)
    assert check.mode == "RGBA"
    arr = np.asarray(check)
    assert arr[0, 0, 3] == 0  # transparent margin kept around content
    assert arr[74, 74, 3] == 255
    assert tuple(arr[74, 74][:3]) == (20, 120, 90)


def test_transparent_background_preserved(processor, tmp_path):
    img = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse([100, 100, 200, 200], fill=(20, 120, 90, 255))
    result, out = run_processor(processor, img, tmp_path, PostProcessOptions())

    arr = np.asarray(Image.open(out))
    # Circle (d=100) inside the 149x149 crop -> ~35% opaque, ~65% transparent.
    assert 0.55 < result.transparent_ratio < 0.75
    assert result.alpha_min == 0 and result.alpha_max == 255
    # Transparent pixels stay fully transparent — no ghost background.
    assert (arr[arr[:, :, 3] == 0][:, 3] == 0).all()


def test_fully_transparent_image_rejected(processor, tmp_path):
    img = Image.new("RGBA", (64, 64), (0, 255, 0, 0))
    with pytest.raises(AppError) as excinfo:
        processor.process(_save(tmp_path, img), tmp_path / "out.png", PostProcessOptions())
    assert excinfo.value.code == "no_foreground"
    assert excinfo.value.status_code == 422


def _save(tmp_path: Path, img: Image.Image) -> Path:
    src = tmp_path / "src.png"
    img.save(src)
    return src


# ---------------------------------------------------------------------------
# Engine — defringe
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fringe", [(255, 255, 255), (10, 10, 10)])
def test_fringe_recoloured_to_core_colour(processor, tmp_path, fringe):
    img, _c = make_fringed_cutout(fringe)
    result, out = run_processor(
        processor,
        img,
        tmp_path,
        PostProcessOptions(auto_crop=False, edge_refine=False),
    )

    arr = np.asarray(Image.open(out))
    alpha = arr[:, :, 3]
    core = alpha == 255
    semi = (alpha > 0) & (alpha < 255)
    assert core.any() and semi.any()

    near = _dilate(core, 2) & semi  # shell the defringe sweep must reach
    far = semi & ~_dilate(core, 6)  # outer ring, beyond the sweep radius
    assert near.any() and far.any()

    assert (arr[near][:, :3] == (190, 40, 60)).all()  # fringe -> core colour
    assert (arr[far][:, :3] == fringe).all()  # untouched beyond radius
    assert (arr[core][:, :3] == (190, 40, 60)).all()  # core bit-exact
    assert result.defringe_applied is True
    assert result.defringe_radius == 2


def test_defringe_disabled_keeps_fringe(processor, tmp_path):
    img, _ = make_fringed_cutout((255, 255, 255))
    result, out = run_processor(
        processor,
        img,
        tmp_path,
        PostProcessOptions(auto_crop=False, defringe=False, edge_refine=False),
    )
    assert result.defringe_applied is False
    arr = np.asarray(Image.open(out))
    alpha = arr[:, :, 3]
    core = alpha == 255
    semi = (alpha > 0) & (alpha < 255)
    near = _dilate(core, 2) & semi
    assert (arr[near][:, :3] == (255, 255, 255)).all()  # fringe intact


# ---------------------------------------------------------------------------
# Engine — erosion with thin-detail protection
# ---------------------------------------------------------------------------
def test_erosion_shrinks_core_but_keeps_thin_strokes(processor, tmp_path):
    img, boxes = make_thin_strokes_image()
    result, out = run_processor(
        processor, img, tmp_path, PostProcessOptions(erosion_px=2, edge_refine=False)
    )
    assert result.erosion_px == 2

    left, top, _, _ = result.crop_box
    arr = np.asarray(Image.open(out))
    assert _max_alpha(arr, boxes["line_1px_h"], -left, -top) == 255
    assert _max_alpha(arr, boxes["line_2px_h"], -left, -top) == 255

    core = boxes["core"]
    src_alpha = np.asarray(img)[core[1] : core[3], core[0] : core[2], 3]
    out_alpha = arr[core[1] - top : core[3] - top, core[0] - left : core[2] - left, 3]
    assert (out_alpha == 255).sum() < (src_alpha == 255).sum()  # bulk shrunk
    assert (out_alpha == 255).sum() > 0  # ...but not erased


def test_erosion_px_clamped_to_range():
    assert PostProcessOptions(erosion_px=99).validated().erosion_px == EROSION_MAX_PX
    assert PostProcessOptions(erosion_px=-7).validated().erosion_px == 0


# ---------------------------------------------------------------------------
# Engine — visibility floor (Settings.alpha_visibility_floor)
# ---------------------------------------------------------------------------
def make_speckled_image() -> Image.Image:
    """Solid block plus isolated sub-visible speckle — the ghost-dot case.

    The speckles are 1 px wide, so the thin-detail rule restores their
    original alpha; the visibility floor then decides whether they survive.
    """
    img = Image.new("RGBA", (300, 200), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([40, 60, 200, 160], fill=(30, 60, 160, 255))  # solid content
    d.point((250, 40), fill=(200, 30, 30, 10))  # 1px speckle, alpha 10
    d.point((250, 90), fill=(200, 30, 30, 30))  # 1px speckle, alpha 30
    d.line([(230, 130), (280, 130)], fill=(90, 90, 90, 12), width=1)  # 1px, alpha 12
    return img


def test_visibility_floor_zeroes_ghost_speckle(processor, tmp_path):
    """Default floor 16: speckle ≤15 dies, visible speckle and content stay."""
    img = make_speckled_image()
    result, out = run_processor(
        processor, img, tmp_path, PostProcessOptions(auto_crop=False)
    )

    assert result.edge_refined is True
    arr = np.asarray(Image.open(out))
    assert arr[40, 250, 3] == 0  # speckle alpha 10 → below floor → zeroed
    assert arr[130, 250, 3] == 0  # 1px line alpha 12 → below floor → zeroed
    assert arr[90, 250, 3] == 30  # speckle alpha 30 ≥ floor → kept
    assert arr[100, 100, 3] == 255  # solid content untouched
    assert tuple(arr[100, 100][:3]) == (30, 60, 160)


def test_visibility_floor_configurable(tmp_path):
    img = make_speckled_image()

    strict = PostProcessor(Settings(alpha_visibility_floor=40))
    _result, out = run_processor(strict, img, tmp_path, PostProcessOptions(auto_crop=False))
    arr = np.asarray(Image.open(out))
    assert arr[40, 250, 3] == 0  # 10 < 40
    assert arr[90, 250, 3] == 0  # 30 < 40 → zeroed too
    assert arr[100, 100, 3] == 255

    permissive = PostProcessor(Settings(alpha_visibility_floor=0))
    _result, out = run_processor(
        permissive, img, tmp_path, PostProcessOptions(auto_crop=False)
    )
    arr = np.asarray(Image.open(out))
    assert arr[40, 250, 3] == 10  # floor disabled: speckle keeps its alpha
    assert arr[90, 250, 3] == 30
    assert arr[130, 250, 3] == 12


def test_visibility_floor_zeroing_everything_rejected(tmp_path):
    """A floor that wipes all content must fail loudly, not export a blank."""
    img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    ImageDraw.Draw(img).line([(10, 50), (90, 50)], fill=(0, 0, 0, 200), width=1)

    killer = PostProcessor(Settings(alpha_visibility_floor=255))
    with pytest.raises(AppError) as excinfo:
        killer.process(
            _save(tmp_path, img), tmp_path / "out.png", PostProcessOptions(auto_crop=False)
        )
    assert excinfo.value.code == "no_foreground"
    assert excinfo.value.status_code == 422


def test_bit_exact_alpha_without_edge_refine_ignores_floor(processor, tmp_path):
    """The floor lives inside edge refinement; opt-out stays bit-exact."""
    img = make_speckled_image()
    _result, out = run_processor(
        processor, img, tmp_path, PostProcessOptions(auto_crop=False, edge_refine=False)
    )
    arr = np.asarray(Image.open(out))
    src = np.asarray(img)
    assert np.array_equal(arr, src)


# ---------------------------------------------------------------------------
# Engine — detailed artwork, large images, presets, metadata
# ---------------------------------------------------------------------------
def test_detailed_artwork_pipeline(processor, tmp_path):
    img = make_soft_masked_artwork()
    result, out = run_processor(processor, img, tmp_path, PostProcessOptions())

    check = Image.open(out)
    check.load()
    assert check.mode == "RGBA"
    arr = np.asarray(check)
    alpha = arr[:, :, 3]
    assert alpha.min() < 100 and alpha.max() == 255  # soft edge preserved
    assert result.transparent_ratio > 0.05

    ring_colors = [
        (220, 42, 52),
        (245, 150, 32),
        (250, 205, 45),
        (60, 165, 92),
        (48, 98, 190),
        (128, 62, 168),
    ]
    core_pixels = arr[alpha == 255][:, :3]
    present = sum(
        1 for c in ring_colors if (core_pixels == c).all(axis=1).any()
    )
    assert present >= 6, "all six ring colours must survive bit-exact"


def test_large_image_pipeline(processor, tmp_path):
    img = make_large_artwork((2200, 1600))
    result, out = run_processor(
        processor, img, tmp_path, PostProcessOptions(auto_crop=False)
    )

    check = Image.open(out)
    check.load()
    assert check.size == (2200, 1600)
    assert check.mode == "RGBA"
    assert result.source_width == 2200 and result.source_height == 1600
    assert result.dpi_verified is True and result.dpi == 300.0
    arr = np.asarray(check)
    assert arr[0, 0, 3] == 0  # margin stays transparent
    assert arr[800, 1100, 3] == 255  # centre opaque


def test_preset_3600x4800(processor, tmp_path):
    src = make_full_bleed_artwork((600, 800))  # same 3:4 aspect
    result, out = run_processor(
        processor, src, tmp_path, PostProcessOptions(size_preset="3600x4800")
    )

    check = Image.open(out)
    check.load()
    assert check.size == (3600, 4800)
    assert check.mode == "RGBA"
    assert result.resized is True
    assert (result.canvas_width, result.canvas_height) == (3600, 4800)
    assert (result.content_width, result.content_height) == (3600, 4800)
    assert result.content_offset == (0, 0)
    assert result.dpi_verified is True and abs(result.dpi - 300.0) <= 0.5

    # Pillow-side DPI metadata check on the actual file.
    dpi = check.info.get("dpi")
    assert dpi is not None
    assert abs(float(dpi[0]) - 300.0) <= 0.5
    assert abs(float(dpi[1]) - 300.0) <= 0.5

    arr = np.asarray(check)
    assert arr[:, :, 3].min() == 255  # fills the canvas, no transparent band
    assert arr[0, 0, 0] < 25 and arr[0, 0, 1] < 25  # gradient top-left
    assert arr[-1, -1, 0] > 230 and arr[-1, -1, 1] > 230  # bottom-right


def test_preset_4500x5400(processor, tmp_path):
    src = make_full_bleed_artwork((600, 800))
    result, out = run_processor(
        processor, src, tmp_path, PostProcessOptions(size_preset="4500x5400")
    )

    check = Image.open(out)
    check.load()
    assert check.size == (4500, 5400)
    # 600x800 scaled by 6.75 -> 4050x5400, centred horizontally.
    assert (result.content_width, result.content_height) == (4050, 5400)
    assert result.content_offset == (225, 0)
    arr = np.asarray(check)
    assert arr[:, :225, 3].max() == 0  # side bands transparent
    assert arr[:, 225:4275, 3].min() == 255  # content fully opaque
    dpi = check.info.get("dpi")
    assert dpi is not None and abs(float(dpi[0]) - 300.0) <= 0.5


def test_preset_custom_size(processor, tmp_path):
    src = make_full_bleed_artwork((600, 800))
    result, out = run_processor(
        processor,
        src,
        tmp_path,
        PostProcessOptions(size_preset="custom", width=1200, height=900),
    )

    check = Image.open(out)
    check.load()
    assert check.size == (1200, 900)
    # scale = min(2.0, 1.125) = 1.125 -> 675x900, centred.
    assert (result.content_width, result.content_height) == (675, 900)
    assert result.content_offset == (262, 0)
    arr = np.asarray(check)
    assert arr[:, :262, 3].max() == 0
    assert arr[:, 262:937, 3].min() == 255


def test_canvas_padding_positions_content(processor, tmp_path):
    src = make_full_bleed_artwork((600, 800))
    result, _out = run_processor(
        processor,
        src,
        tmp_path,
        PostProcessOptions(
            size_preset="custom", width=1000, height=1000, canvas_padding=50
        ),
    )
    # avail 900x900 -> content 675x900 at ((1000-675)//2, (1000-900)//2).
    assert (result.content_width, result.content_height) == (675, 900)
    assert result.content_offset == (162, 50)


def test_canvas_padding_too_large_rejected(processor, tmp_path):
    src = make_full_bleed_artwork((600, 800))
    with pytest.raises(AppError) as excinfo:
        processor.process(
            _save(tmp_path, src),
            tmp_path / "out.png",
            PostProcessOptions(size_preset="3600x4800", canvas_padding=2400),
        )
    assert excinfo.value.code == "invalid_canvas_padding"
    assert excinfo.value.status_code == 422


def test_export_metadata_rgba_and_300dpi(processor, tmp_path):
    img, _ = make_thin_strokes_image()
    result, out = run_processor(processor, img, tmp_path, PostProcessOptions())

    with Image.open(out) as check:
        assert check.format == "PNG"
        assert check.mode == "RGBA"
        dpi = check.info.get("dpi")
        assert dpi is not None
        assert abs(float(dpi[0]) - 300.0) <= 0.5
        assert abs(float(dpi[1]) - 300.0) <= 0.5
    assert result.dpi_verified is True
    assert result.alpha_min == 0 and result.alpha_max == 255


# ---------------------------------------------------------------------------
# Engine — invalid input
# ---------------------------------------------------------------------------
def test_invalid_options_rejected(processor, tmp_path):
    img, _ = make_thin_strokes_image()
    src = _save(tmp_path, img)
    cases = [
        PostProcessOptions(padding=-1),
        PostProcessOptions(size_preset="A0"),
        PostProcessOptions(size_preset="custom"),
        PostProcessOptions(canvas_padding=-3),
    ]
    for opts in cases:
        with pytest.raises(AppError) as excinfo:
            processor.process(src, tmp_path / "out.png", opts)
        assert excinfo.value.status_code == 422
        assert excinfo.value.code == "invalid_postprocess_options"


def test_rgb_image_rejected(processor, tmp_path):
    img = Image.new("RGB", (64, 64), (200, 10, 10))
    with pytest.raises(AppError) as excinfo:
        processor.process(_save(tmp_path, img), tmp_path / "out.png", PostProcessOptions())
    assert excinfo.value.code == "missing_alpha"
    assert excinfo.value.status_code == 422


def test_corrupt_source_rejected(processor, tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"\x89PNG\r\n\x1a\nthis-is-not-a-png")
    with pytest.raises(AppError) as excinfo:
        processor.process(bad, tmp_path / "out.png", PostProcessOptions())
    assert excinfo.value.code == "invalid_image"
    assert excinfo.value.status_code == 400


def test_edge_refine_never_moves_a_pixel_across_50_percent(processor, tmp_path):
    """Anti-aliased 2-3 px diagonal strokes, stroke ends and narrow gaps:
    smoothing may soften the contour but no stroke pixel (alpha >= 128) is
    lost and no gap pixel is filled, so strokes cannot break into dashes."""
    big = Image.new("L", (1280, 1280), 0)
    d = ImageDraw.Draw(big)
    for i, width in enumerate((8, 10, 12)):  # 2, 2.5, 3 px after the 4x downsample
        d.line([(80 + i * 300, 80), (300 + i * 300, 1180)], fill=255, width=width)
    d.line([(100, 1220), (1200, 1180)], fill=255, width=9)
    alpha = big.resize((320, 320), Image.LANCZOS)
    img = Image.new("RGBA", alpha.size, (200, 30, 30, 0))
    img.putalpha(alpha)
    _, out = run_processor(processor, img, tmp_path, PostProcessOptions(auto_crop=False))
    before = np.asarray(alpha) >= 128
    after = np.asarray(Image.open(out))[..., 3] >= 128
    assert (before == after).all()


# ---------------------------------------------------------------------------
# Key-aware edge cleanup (chroma cutouts: matte_key)
# ---------------------------------------------------------------------------
KEY = (255, 0, 255)
PALETTE = [
    (30, 30, 40),     # dark outline
    (250, 200, 40),   # yellow fill
    (220, 30, 30),    # red
    (30, 60, 200),    # blue (red|blue max-filter → invented magenta)
    (245, 230, 200),  # cream hairline
]


def _chroma_drawing(path: Path, scale: int = 4) -> None:
    """A design as ChatGPT draws it: anti-aliased shapes on a flat #FF00FF key."""
    w, h = 320, 240
    big = Image.new("RGB", (w * scale, h * scale), KEY)
    d = ImageDraw.Draw(big)
    s = scale
    # light fill with a dark outline (light-on-dark rim) and a hole in it
    d.ellipse([20 * s, 20 * s, 130 * s, 130 * s], fill=PALETTE[1], outline=PALETTE[0], width=3 * s)
    d.ellipse([60 * s, 60 * s, 90 * s, 90 * s], fill=KEY, outline=PALETTE[0], width=2 * s)
    # two colours touching
    d.rectangle([160 * s, 20 * s, 220 * s, 100 * s], fill=PALETTE[2])
    d.rectangle([220 * s, 20 * s, 290 * s, 100 * s], fill=PALETTE[3])
    # thin ornament: 1.5 px and 2 px cream hairlines + small "O"-shaped rings
    d.line([(20 * s, 170 * s), (300 * s, 150 * s)], fill=PALETTE[4], width=int(1.5 * s))
    d.line([(20 * s, 200 * s), (300 * s, 185 * s)], fill=PALETTE[4], width=2 * s)
    for i in range(5):
        x = 170 + i * 26
        d.ellipse([x * s, 120 * s, (x + 14) * s, 140 * s], outline=PALETTE[4], width=2 * s)
    big.resize((w, h), Image.Resampling.BOX).save(path)


@pytest.fixture(scope="module")
def chroma_cutout(tmp_path_factory):
    from pod_studio.services.chroma_cutout import remove_chroma_background

    folder = tmp_path_factory.mktemp("chroma")
    drawn, cut = folder / "drawn.png", folder / "cut.png"
    _chroma_drawing(drawn)
    info = remove_chroma_background(drawn, cut)
    assert info.chroma_key is not None
    return np.asarray(Image.open(cut).convert("RGBA")).copy(), info.chroma_key


def _run(processor, rgba, **kw):
    out, result = processor.process_image(
        Image.fromarray(rgba.copy()), PostProcessOptions(auto_crop=False, **kw)
    )
    return np.asarray(out.convert("RGBA")), result


def _off_palette(rgb: np.ndarray) -> np.ndarray:
    """Distance of each colour to the nearest palette colour or blend of two."""
    cols = np.array(PALETTE, np.float32)
    best = np.full(rgb.shape[0], np.inf, np.float32)
    for i in range(len(cols)):
        for j in range(i, len(cols)):
            a, b = cols[i], cols[j]
            d = b - a
            t = np.clip(((rgb - a) @ d) / max(float(d @ d), 1.0), 0, 1)
            best = np.minimum(best, np.linalg.norm(rgb - (a + t[:, None] * d), axis=1))
    return best


def _rim(rgba: np.ndarray) -> np.ndarray:
    import cv2

    clear = (rgba[..., 3] < 128).astype(np.uint8)
    near = cv2.dilate(clear, np.ones((7, 7), np.uint8)) > 0
    return near & (rgba[..., 3] >= 24)


def test_key_cleanup_invents_no_colours_and_no_key_tint(processor, chroma_cutout):
    cut, key = chroma_cutout
    new, result = _run(processor, cut, matte_key=key)
    legacy, _ = _run(processor, cut)
    assert result.edge_mode == "key_unmatte"
    assert result.edge_refined is False and result.edge_cleanup["unmatted_px"] > 0

    rim_new = _rim(new)
    off_new = _off_palette(new[rim_new][:, :3].astype(np.float32))
    off_legacy = _off_palette(legacy[_rim(legacy)][:, :3].astype(np.float32))
    # no specks of colours that are not in the design along the edges
    assert (off_new > 40).mean() < 0.0005
    assert (off_new > 40).mean() <= (off_legacy > 40).mean()
    # and no magenta/key halo
    rgb = new[rim_new][:, :3].astype(np.int16)
    tint = np.minimum(rgb[:, 0], rgb[:, 2]) - rgb[:, 1]
    assert (tint > 0.25 * 255).mean() < 0.0005


def test_key_cleanup_keeps_alpha_holes_and_hairlines(processor, chroma_cutout):
    cut, key = chroma_cutout
    new, _ = _run(processor, cut, matte_key=key)
    # Alpha of the design is exactly the unmixed one: soft rims stay soft
    # (no on/off flicker), hairlines do not fade, holes stay open.
    visible = cut[..., 3] >= KEY_NOISE_MAX_ALPHA
    assert np.array_equal(new[..., 3][visible], cut[..., 3][visible])
    assert new[75, 75, 3] == 0  # hole in the big ring
    for i in range(5):  # holes of the small "O" rings
        assert new[130, 170 + i * 26 + 7, 3] == 0
    # the 1.5 px and 2 px hairlines keep their full coverage
    for y0, y1 in ((150, 175), (180, 205)):
        band = (slice(y0, y1), slice(40, 280))
        assert new[band][..., 3].astype(int).sum() == cut[band][..., 3].astype(int).sum()


def test_key_cleanup_removes_spill_dust_and_ghost_specks_only(processor, chroma_cutout):
    cut, key = chroma_cutout
    noisy = cut.copy()
    noisy[225, 20] = (0, 200, 0, 60)            # green spill speck (magenta key)
    noisy[10:12, 300:302] = (240, 200, 60, 70)  # faint isolated 2x2 ghost
    noisy[228:231, 300:303] = (30, 30, 40, 255)  # tiny but solid dot: real design
    new, result = _run(processor, noisy, matte_key=key)
    assert new[225, 20, 3] == 0
    assert (new[10:12, 300:302, 3] == 0).all()
    assert (new[228:231, 300:303, 3] == 255).all()
    assert result.edge_cleanup["spill_px"] >= 1 and result.edge_cleanup["ghost_px"] >= 4


def test_key_cleanup_bleeds_hidden_pixels_away_from_key(processor, chroma_cutout):
    cut, key = chroma_cutout
    new, _ = _run(processor, cut, matte_key=key)
    hidden = new[..., 3] == 0
    rgb = new[hidden][:, :3].astype(np.int16)
    # an invisible pixel must never carry the key colour into a resize/upscale
    assert (np.abs(rgb - np.array(KEY)).sum(axis=1) < 60).mean() < 0.001


@pytest.mark.parametrize("size", [(4500, 5100), (4200, 4800)])
def test_key_cleanup_keeps_provider_export_size(processor, chroma_cutout, tmp_path, size):
    cut, key = chroma_cutout
    src = tmp_path / "cut.png"
    Image.fromarray(cut).save(src)
    result = processor.process(
        src, tmp_path / "out.png",
        PostProcessOptions(matte_key=key, size_preset="custom", width=size[0], height=size[1]),
    )
    with Image.open(tmp_path / "out.png") as out:
        assert out.size == size and out.mode == "RGBA"
    assert result.edge_mode == "key_unmatte"


def test_key_cleanup_option_validation_and_legacy_default(processor, chroma_cutout):
    cut, _ = chroma_cutout
    with pytest.raises(AppError) as err:
        PostProcessOptions(matte_key="magenta").validated()
    assert err.value.status_code == 422
    _, result = _run(processor, cut)
    assert result.edge_mode == "legacy" and result.edge_cleanup is None


# ---------------------------------------------------------------------------
# Key spill inside the design: distress / grunge, pale-pink specks
# ---------------------------------------------------------------------------
MAGENTA = (252, 2, 251)
CREAM = (240, 228, 196)
GREEN_DARK = (24, 70, 40)


def _mix(colour, share, key=MAGENTA):
    return tuple(int(round((1 - share) * c + share * k)) for c, k in zip(colour, key))


def _grunge(size=(160, 160)) -> np.ndarray:
    """Cream panel with a dark-green distressed band, as a chroma cutout
    leaves it: pale-pink scratches (cream + 20-30 % magenta), pink dots that
    were cream dots in the dark texture, a key pinhole in the cream, real
    red / navy / violet details and a few pink grains in the transparent
    area around it."""
    h, w = size
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[20:140, 20:140] = (*CREAM, 255)
    rgba[60:100, 20:140] = (*GREEN_DARK, 255)
    rng = np.random.default_rng(3)
    # scratches in the cream: 1 px lines of cream + 25 % key
    for y in (30, 34, 110, 118):
        rgba[y, 30:120, :3] = _mix(CREAM, 0.25)
    # dots in the dark band: 2x2 pink dots (cream dots mixed with key)
    for _ in range(40):
        y, x = rng.integers(62, 96), rng.integers(24, 134)
        rgba[y:y + 2, x:x + 2, :3] = _mix(CREAM, 0.3)
    # a key pinhole in the cream (mostly key)
    rgba[125, 70, :3] = _mix(CREAM, 0.8)
    # real artwork that must stay: red, navy outline, violet star
    rgba[40:48, 40:60, :3] = (220, 30, 40)
    rgba[124:126, 90:130, :3] = (35, 25, 60)
    rgba[40:44, 100:104, :3] = (120, 50, 200)
    # pink grains in the transparent margin
    rgba[5, 5] = (*_mix(CREAM, 0.5), 200)
    rgba[150:152, 150] = (*_mix(CREAM, 0.4), 255)
    return rgba


def _pink(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.int16)
    tint = np.minimum(rgb[..., 0], rgb[..., 2]) - rgb[..., 1]
    return (tint >= 12) & (np.abs(rgb[..., 0] - rgb[..., 2]) <= tint // 2 + 35)


@pytest.mark.parametrize("key_areas", [False, True])
def test_key_spill_cleans_grunge_specks_and_keeps_real_colours(processor, key_areas):
    src = _grunge()
    new, result = _run(processor, src, matte_key="#FC02FB", key_areas=key_areas)
    visible = new[..., 3] > 0
    assert not (_pink(new[..., :3]) & visible).any()
    stats = result.edge_cleanup
    assert stats["despilled_px"] > 0 and stats["speck_px"] >= 1
    # scratches and dots went back to (about) cream
    for y in (30, 34, 110, 118):
        assert np.abs(new[y, 30:120, :3].astype(int) - CREAM).max() <= 24
    # the pinhole is see-through now, not a pink dot
    assert new[125, 70, 3] < 128
    # real artwork untouched: red, navy, violet
    assert (new[40:48, 40:60, :3] == (220, 30, 40)).all()
    assert (new[124:126, 90:130, :3] == (35, 25, 60)).all()
    assert (new[40:44, 100:104, :3] == (120, 50, 200)).all()
    # pink grains in the margin are gone
    assert new[5, 5, 3] == 0 and (new[150:152, 150, 3] == 0).all()
    # the cream and green areas keep their colour and stay opaque
    assert (new[22:28, 22:138, 3] == 255).all() and (new[22:28, 22:138, :3] == CREAM).all()
    assert (new[70:72, 22:24, :3] == GREEN_DARK).all()


def test_key_spill_pink_area_kept_unless_photo_has_no_pink(processor):
    """A large pale-pink area is real artwork by default; when the shirt
    photo holds no pink at all (key_areas) it is a see-through white panel."""
    rgba = np.zeros((120, 120, 4), np.uint8)
    rgba[10:110, 10:110] = (250, 250, 246, 255)
    rgba[30:90, 30:90, :3] = _mix((250, 250, 246), 0.2)
    kept, _ = _run(processor, rgba, matte_key="#FC02FB")
    assert _pink(kept[40:80, 40:80, :3]).all()
    cleaned, _ = _run(processor, rgba, matte_key="#FC02FB", key_areas=True)
    assert not _pink(cleaned[30:90, 30:90, :3]).any()
    assert np.abs(cleaned[40:80, 40:80, :3].astype(int) - (250, 250, 246)).max() <= 12


def test_upscale_guard_fixes_only_pink_the_upscale_created():
    from pod_studio.services.post_processor import suppress_upscale_key_tint

    small = np.zeros((40, 40, 4), np.uint8)
    small[..., 3] = 255
    small[...] = (240, 240, 240, 255)
    small[30:36, 30:36, :3] = (230, 120, 220)          # real pink detail
    big = np.repeat(np.repeat(small, 4, 0), 4, 1).copy()
    big[20, 20, :3] = (255, 200, 235)                  # ringing pixel
    big[60:62, 100:102, :3] = (250, 190, 240)
    fixed = suppress_upscale_key_tint(big, small, "#FC02FB")
    assert fixed == 5
    assert not _pink(big[:100, :100, :3]).any()
    assert (big[124:140, 124:140, :3] == (230, 120, 220)).all()
    assert suppress_upscale_key_tint(big.copy(), small, None) == 0


def test_key_hue_share_of_photo(tmp_path):
    from pod_studio.services.chroma_cutout import KEY_HUE_MAX_SHARE, key_hue_share

    plain = Image.new("RGB", (300, 300), (20, 20, 25))
    ImageDraw.Draw(plain).rectangle([80, 80, 220, 220], fill=(240, 228, 196))
    plain.save(tmp_path / "plain.jpg")
    pink = plain.copy()
    ImageDraw.Draw(pink).ellipse([110, 110, 190, 190], fill=(235, 120, 210))
    pink.save(tmp_path / "pink.jpg")
    assert key_hue_share(tmp_path / "plain.jpg", "#FF00FF") < KEY_HUE_MAX_SHARE
    assert key_hue_share(tmp_path / "pink.jpg", "#FF00FF") > KEY_HUE_MAX_SHARE


def test_key_spill_green_key_unchanged(processor):
    """Green key: olive / khaki artwork is common, a green tint proves
    nothing — the in-design spill step stays off (rim cleanup only)."""
    rgba = np.zeros((80, 80, 4), np.uint8)
    rgba[10:70, 10:70] = (114, 127, 81, 255)
    rgba[30:32, 20:60, :3] = (51, 63, 26)
    new, result = _run(processor, rgba, matte_key="#02FA03", key_areas=True)
    assert np.array_equal(new[10:70, 10:70], rgba[10:70, 10:70])
    assert result.edge_cleanup["despilled_px"] == 0
