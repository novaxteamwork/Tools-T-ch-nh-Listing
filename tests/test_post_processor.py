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
