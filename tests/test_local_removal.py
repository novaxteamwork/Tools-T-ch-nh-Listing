"""Local background removal engine (rembg / ONNX) — used by the ChatGPT batch
flow ("AI" cut-out method) and by the Celery worker.

The first run downloads the isnet-general-use ONNX model (~170 MB) into
storage/models. Set POD_TEST_BIREFNET=1 to also exercise birefnet-general,
or POD_TEST_BIREFNET_LITE=1 for birefnet-general-lite (~215 MB download).
Decontaminate-gate, fallback and LRU-eviction tests run the engine directly
with rembg's remove()/new_session() monkeypatched, so they never download
or run a model.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from pod_studio.core.config import Settings
from pod_studio.core.errors import AppError
from pod_studio.services.local_remover import MAX_CACHED_SESSIONS, LocalRemovalEngine
from tests.conftest import (
    make_complex_background,
    make_detailed_artwork,
    make_plain_background,
)


def remove(engine: LocalRemovalEngine, tmp_path, source: Image.Image, fmt="PNG", model="isnet-general-use"):
    """Run the engine on ``source`` saved as ``fmt``; returns (result, cutout image)."""
    src = tmp_path / f"in.{fmt.lower()}"
    source.save(src, format=fmt)
    dst = tmp_path / "out.png"
    result = engine.remove(src, dst, model)
    cutout = Image.open(dst)
    cutout.load()
    return result, cutout


def assert_valid_cutout(result, cutout: Image.Image, source: Image.Image) -> None:
    assert (result.output_width, result.output_height) == source.size == cutout.size
    assert (result.input_width, result.input_height) == source.size
    assert result.processing_time_ms >= 0 and result.device in {"cpu", "cuda"}
    assert 0 <= result.alpha_min < 255 and result.alpha_max <= 255
    assert 0.0 < result.transparent_ratio <= 1.0
    assert cutout.format == "PNG" and cutout.mode == "RGBA"


@pytest.fixture(scope="module")
def engine(settings: Settings) -> LocalRemovalEngine:
    return LocalRemovalEngine(settings)


def test_health_still_ok(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["storage"]["model_cache_dir"] is True


def test_supported_models(engine):
    models = {item["id"]: item for item in engine.describe_models()}
    assert set(models) == {"isnet-general-use", "birefnet-general-lite", "birefnet-general"}
    assert all(item["available"] for item in models.values())
    assert [m for m, item in models.items() if item["default"]] == ["isnet-general-use"]
    assert "CPUExecutionProvider" in engine.provider_info()["available"]


def test_plain_background(engine, tmp_path):
    source = make_plain_background()
    result, cutout = remove(engine, tmp_path, source)
    assert_valid_cutout(result, cutout, source)
    assert result.alpha_min < 50 and result.transparent_ratio > 0.2
    alpha = cutout.getchannel("A")
    assert alpha.getextrema()[0] < 50 and alpha.getextrema()[1] == 255
    center = (source.width // 2, source.height // 2)
    original = source.convert("RGB").getpixel(center)
    extracted = cutout.getpixel(center)
    # The model interpolates the mask, so interior colors may shift slightly.
    assert all(abs(e - o) <= 5 for e, o in zip(extracted[:3], original))
    assert extracted[3] >= 250


@pytest.mark.parametrize("make", [make_complex_background, make_detailed_artwork])
def test_complex_and_detailed_sources(engine, tmp_path, make):
    source = make()
    result, cutout = remove(engine, tmp_path, source)
    assert_valid_cutout(result, cutout, source)
    assert cutout.getchannel("A").getextrema()[0] < 250


@pytest.mark.parametrize("fmt", ["JPEG", "WEBP"])
def test_supported_formats(engine, tmp_path, fmt):
    source = make_plain_background(256)
    result, cutout = remove(engine, tmp_path, source, fmt=fmt)
    assert_valid_cutout(result, cutout, source)
    assert result.input_format == fmt


def test_invalid_corrupt_image(engine, tmp_path):
    src = tmp_path / "bad.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\nthis-is-not-a-png")
    with pytest.raises(AppError) as err:
        engine.remove(src, tmp_path / "out.png", "isnet-general-use")
    assert err.value.code == "invalid_image"


@pytest.mark.parametrize(
    "size,code", [((2200, 120), "image_dimensions_exceeded"), ((8, 8), "image_too_small")]
)
def test_image_size_limits(engine, tmp_path, size, code):
    with pytest.raises(AppError) as err:
        remove(engine, tmp_path, Image.new("RGB", size, (255, 255, 255)))
    assert err.value.code == code


def test_unsupported_model(engine):
    with pytest.raises(AppError) as err:
        engine.validate_model("u2net")
    assert err.value.code == "unsupported_model"


def test_birefnet_lite_model_accepted(engine):
    """birefnet-general-lite must pass validation without any download."""
    engine.validate_model("birefnet-general-lite")  # must not raise
    assert "birefnet-general-lite" in engine.supported_models()


def test_result_download_endpoints_guard_ids(client):
    """The batch flow's image links (cutout / final design) stay on these routes."""
    for route in ("/api/extract/local", "/api/process/post"):
        assert client.get(f"{route}/not-a-job/result").status_code == 400
        assert client.get(f"{route}/{'0' * 32}/result").status_code == 404


def test_removed_mode_a_b_endpoints_are_gone(client):
    assert client.get("/api/modes").status_code == 404
    assert client.get("/api/models/local").status_code == 404
    for route in ("/api/extract", "/api/extract/local", "/api/extract/mode-b", "/api/process/post"):
        assert client.post(route).status_code in (404, 405), route


def test_session_reused(engine, tmp_path):
    remove(engine, tmp_path, make_plain_background(128))
    count = engine.session_count()
    remove(engine, tmp_path, make_plain_background(128))
    assert engine.session_count() == count == 1


@pytest.mark.slow
@pytest.mark.skipif(
    os.getenv("POD_TEST_BIREFNET") != "1",
    reason="birefnet-general is a large download; set POD_TEST_BIREFNET=1 to run",
)
def test_birefnet_general_model(engine, tmp_path):
    source = make_plain_background(256)
    # On machines with < 4 GB free RAM the ONNX Runtime fails to allocate;
    # the engine must surface that as a clear error instead of crashing.
    try:
        result, cutout = remove(engine, tmp_path, source, model="birefnet-general")
    except AppError as exc:
        if exc.code == "insufficient_memory":
            pytest.skip(f"Machine lacks RAM for birefnet-general: {exc.message}")
        raise
    assert_valid_cutout(result, cutout, source)
    assert result.model == "birefnet-general"


@pytest.mark.slow
@pytest.mark.skipif(
    os.getenv("POD_TEST_BIREFNET_LITE") != "1",
    reason="birefnet-general-lite is a ~215 MB download; set POD_TEST_BIREFNET_LITE=1 to run",
)
def test_birefnet_lite_general_model(engine, tmp_path):
    source = make_plain_background(256)
    result, cutout = remove(engine, tmp_path, source, model="birefnet-general-lite")
    assert_valid_cutout(result, cutout, source)
    assert result.model == "birefnet-general-lite"


# ---------------------------------------------------------------------------
# Engine — decontaminate pixel-budget gate (rembg.remove monkeypatched)
# ---------------------------------------------------------------------------
def _fake_session() -> SimpleNamespace:
    """Session stand-in good enough for the engine's non-inference paths."""
    return SimpleNamespace(
        inner_session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    )


def _fake_cutout(size: int = 512) -> Image.Image:
    """RGBA cutout with a transparent margin, as rembg.remove would return."""
    img = Image.new("RGBA", (size, size), (12, 34, 56, 0))
    ImageDraw.Draw(img).ellipse(
        [size // 4, size // 4, size - size // 4, size - size // 4],
        fill=(12, 34, 56, 255),
    )
    return img


def _engine_with_fake_session(settings: Settings) -> LocalRemovalEngine:
    engine = LocalRemovalEngine(settings)
    engine._sessions["isnet-general-use"] = _fake_session()
    engine._session_devices["isnet-general-use"] = "cpu"
    return engine


def _write_source(tmp_path, size: int = 512) -> tuple:
    source = make_plain_background(size)
    src = tmp_path / "src.png"
    source.save(src)
    return src, tmp_path / "out.png"


def test_decontaminate_enabled_within_budget(tmp_path, monkeypatch):
    settings = Settings(decontaminate_max_pixels=1_000_000)
    engine = _engine_with_fake_session(settings)
    src, dst = _write_source(tmp_path, 512)  # 512*512 = 262,144 px ≤ 1 MP

    captured = []

    def fake_remove(image, session=None, **kwargs):
        captured.append(kwargs.get("decontaminate"))
        return _fake_cutout(512)

    monkeypatch.setattr("rembg.remove", fake_remove)
    result = engine.remove(src, dst, "isnet-general-use")

    assert captured == [True]
    assert dst.is_file()
    assert result.output_width == 512 and result.output_height == 512
    assert result.output_path == dst


def test_decontaminate_disabled_over_budget(tmp_path, monkeypatch):
    settings = Settings(decontaminate_max_pixels=100_000)
    engine = _engine_with_fake_session(settings)
    src, dst = _write_source(tmp_path, 512)  # 262,144 px > 100k

    captured = []

    def fake_remove(image, session=None, **kwargs):
        captured.append(kwargs.get("decontaminate"))
        return _fake_cutout(512)

    monkeypatch.setattr("rembg.remove", fake_remove)
    engine.remove(src, dst, "isnet-general-use")

    assert captured == [False]
    assert dst.is_file()


def test_decontaminate_disabled_by_zero_budget(tmp_path, monkeypatch):
    settings = Settings(decontaminate_max_pixels=0)
    engine = _engine_with_fake_session(settings)
    src, dst = _write_source(tmp_path, 64)

    captured = []

    def fake_remove(image, session=None, **kwargs):
        captured.append(kwargs.get("decontaminate"))
        return _fake_cutout(64)

    monkeypatch.setattr("rembg.remove", fake_remove)
    engine.remove(src, dst, "isnet-general-use")

    assert captured == [False]


def test_decontaminate_failure_falls_back_to_plain_cutout(tmp_path, monkeypatch):
    """A pymatting failure must degrade to the plain cutout, not a 500."""
    settings = Settings()  # default budget; 512x512 comfortably within
    engine = _engine_with_fake_session(settings)
    src, dst = _write_source(tmp_path, 512)

    calls = []

    def flaky_remove(image, session=None, **kwargs):
        calls.append(kwargs.get("decontaminate"))
        if kwargs.get("decontaminate"):
            raise RuntimeError("pymatting exploded")
        return _fake_cutout(512)

    monkeypatch.setattr("rembg.remove", flaky_remove)
    result = engine.remove(src, dst, "isnet-general-use")

    assert calls == [True, False]
    assert dst.is_file()
    assert result.output_path == dst


def test_plain_removal_failure_maps_to_processing_error(tmp_path, monkeypatch):
    settings = Settings(decontaminate_max_pixels=0)
    engine = _engine_with_fake_session(settings)
    src, dst = _write_source(tmp_path, 64)

    def broken_remove(image, session=None, **kwargs):
        raise RuntimeError("inference boom")

    monkeypatch.setattr("rembg.remove", broken_remove)
    from pod_studio.core.errors import AppError

    with pytest.raises(AppError) as excinfo:
        engine.remove(src, dst, "isnet-general-use")
    assert excinfo.value.code == "processing_failed"


# ---------------------------------------------------------------------------
# Engine — LRU session eviction (rembg.new_session monkeypatched)
# ---------------------------------------------------------------------------
def _patch_new_session(monkeypatch, created: list):
    def fake_new_session(model_name, *args, **kwargs):
        created.append(model_name)
        return _fake_session()

    monkeypatch.setattr("rembg.new_session", fake_new_session)


def test_lru_eviction_caps_resident_sessions(monkeypatch):
    created: list = []
    _patch_new_session(monkeypatch, created)
    engine = LocalRemovalEngine(Settings())

    for model in ("isnet-general-use", "birefnet-general-lite", "birefnet-general"):
        engine._ensure_session(model)

    assert engine.session_count() == MAX_CACHED_SESSIONS == 2
    assert created == ["isnet-general-use", "birefnet-general-lite", "birefnet-general"]

    # The least recently used (isnet) was evicted; requesting it reloads.
    engine._ensure_session("isnet-general-use")
    assert created.count("isnet-general-use") == 2
    assert engine.session_count() == 2


def test_lru_cache_hit_touches_recency(monkeypatch):
    created: list = []
    _patch_new_session(monkeypatch, created)
    engine = LocalRemovalEngine(Settings())

    engine._ensure_session("isnet-general-use")  # A
    engine._ensure_session("birefnet-general")  # B
    engine._ensure_session("isnet-general-use")  # touch A → A becomes MRU
    engine._ensure_session("birefnet-general-lite")  # C → evicts B, not A

    assert created.count("birefnet-general") == 1  # B was loaded only once
    # B was the evicted session: requesting it again must load it anew.
    engine._ensure_session("birefnet-general")
    assert created.count("birefnet-general") == 2
    assert engine.session_count() == 2


def test_settings_reject_invalid_quality_knobs():
    with pytest.raises(ValidationError):
        Settings(alpha_visibility_floor=300)
    with pytest.raises(ValidationError):
        Settings(alpha_visibility_floor=-1)
    with pytest.raises(ValidationError):
        Settings(decontaminate_max_pixels=-1)
    assert Settings(alpha_visibility_floor=0).alpha_visibility_floor == 0
    assert Settings(decontaminate_max_pixels=0).decontaminate_max_pixels == 0
