"""AI upscale 4x: the ONNX written by hand, the safe checkpoint reader, alpha rules."""
from __future__ import annotations

import io
import pickle
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
from PIL import Image, ImageDraw

from pod_studio.services.upscaler import (
    MODEL_NAME,
    AIUpscaler,
    build_srvgg_onnx,
    load_pth_state_dict,
    srvgg_reference,
)

MODEL_DIR = Path(__file__).resolve().parents[1] / "storage" / "models" / "realesrgan"


def _small_net(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    net = {
        "body.0.weight": rng.normal(0, 0.2, (8, 3, 3, 3)), "body.0.bias": rng.normal(0, 0.1, 8),
        "body.1.weight": rng.uniform(0, 0.3, 8),
        "body.2.weight": rng.normal(0, 0.2, (8, 8, 3, 3)), "body.2.bias": rng.normal(0, 0.1, 8),
        "body.3.weight": rng.uniform(0, 0.3, 8),
        "body.4.weight": rng.normal(0, 0.2, (48, 8, 3, 3)), "body.4.bias": rng.normal(0, 0.1, 48),
    }
    return {k: v.astype(np.float32) for k, v in net.items()}


def _design(w: int = 90, h: int = 70) -> np.ndarray:
    im = Image.new("RGBA", (w, h), (255, 0, 255, 0))  # chroma magenta hidden under alpha 0
    draw = ImageDraw.Draw(im)
    draw.ellipse([10, 8, w - 10, h - 8], fill=(20, 40, 160, 255))
    draw.line([15, h // 2, w - 15, h // 2], fill=(255, 255, 255, 255), width=1)  # thin white stroke
    return np.asarray(im)


def test_handwritten_onnx_matches_the_numpy_reference():
    net = _small_net()
    session = ort.InferenceSession(build_srvgg_onnx(net), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(1).uniform(0, 1, (1, 3, 11, 15)).astype(np.float32)
    got = session.run(None, {"x": x})[0]
    assert got.shape == (1, 3, 44, 60)
    assert np.abs(got - srvgg_reference(net, x)).max() < 1e-4


def test_checkpoint_reader_refuses_code_in_the_pickle(tmp_path):
    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))

    path = tmp_path / "evil.pth"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps({"params": Evil()}))
    with pytest.raises(pickle.UnpicklingError):
        load_pth_state_dict(path)


def test_tiles_are_seamless_and_alpha_rules_hold(tmp_path, monkeypatch):
    import pod_studio.services.upscaler as up

    net = _small_net(2)
    upscaler = AIUpscaler(tmp_path)
    upscaler._session = ort.InferenceSession(build_srvgg_onnx(net), providers=["CPUExecutionProvider"])
    rgba = _design()
    monkeypatch.setattr(up, "TILE", 1000)
    whole, method = upscaler.upscale_rgba(rgba)
    monkeypatch.setattr(up, "TILE", 32)  # many tiles, same picture (pad > receptive field)
    tiled, _ = upscaler.upscale_rgba(rgba)
    assert method == "ai" and whole.shape == (280, 360, 4)
    assert np.abs(whole.astype(int) - tiled.astype(int)).max() <= 1
    alpha = whole[..., 3]
    assert alpha[0, 0] == 0 and alpha[-1, -1] == 0 and not ((alpha > 0) & (alpha < 3)).any()


def test_hidden_chroma_colour_never_reaches_the_network_or_the_edges(tmp_path):
    # A network that adds nothing: the output is exactly what the network was fed.
    net = {k: np.zeros_like(v) for k, v in _small_net().items()}
    upscaler = AIUpscaler(tmp_path)
    upscaler._session = ort.InferenceSession(build_srvgg_onnx(net), providers=["CPUExecutionProvider"])
    out, method = upscaler.upscale_rgba(_design())
    assert method == "ai"
    rgb, alpha = out[..., :3].astype(int), out[..., 3]
    magenta = (rgb[..., 0] > 200) & (rgb[..., 2] > 200) & (rgb[..., 1] < 80)
    assert not magenta.any()  # neither under the transparency nor on the soft edge
    assert alpha[0, 0] == 0


def test_model_failure_falls_back_to_lanczos(tmp_path, monkeypatch):
    upscaler = AIUpscaler(tmp_path)
    monkeypatch.setattr(upscaler, "_verified_pth", lambda: (_ for _ in ()).throw(OSError("no internet")))
    out, method = upscaler.upscale_rgba(_design())
    assert method == "lanczos" and out.shape == (280, 360, 4)
    assert "no internet" in upscaler.status()["lastError"]


@pytest.mark.skipif(not (MODEL_DIR / f"{MODEL_NAME}.pth").is_file(), reason="Real-ESRGAN model not downloaded yet")
def test_real_model_upscales_4x(tmp_path):
    import shutil

    shutil.copy(MODEL_DIR / f"{MODEL_NAME}.pth", tmp_path / f"{MODEL_NAME}.pth")
    upscaler = AIUpscaler(tmp_path)
    out, method = upscaler.upscale_rgba(_design(120, 96))
    assert method == "ai" and out.shape == (384, 480, 4)
    assert out[0, 0, 3] == 0 and out[192, 240, 3] == 255
    buf = io.BytesIO()
    Image.fromarray(out, "RGBA").save(buf, "PNG", dpi=(300, 300))
    assert round(Image.open(io.BytesIO(buf.getvalue())).info["dpi"][0]) == 300


def test_alpha_contour_is_upscaled_by_the_network(tmp_path):
    # Zero network = nearest ×4 for colour AND alpha: proves alpha takes the
    # network path (a Lanczos alpha would have values between 0 and 255).
    net = {k: np.zeros_like(v) for k, v in _small_net().items()}
    upscaler = AIUpscaler(tmp_path)
    upscaler._session = ort.InferenceSession(build_srvgg_onnx(net), providers=["CPUExecutionProvider"])
    rgba = _design()
    out, method = upscaler.upscale_rgba(rgba)
    assert method == "ai"
    expected = np.repeat(np.repeat(rgba[..., 3], 4, axis=0), 4, axis=1)
    assert (out[..., 3] == expected).all()


def test_lanczos_fallback_alpha_is_crisp_and_keeps_the_silhouette(tmp_path):
    upscaler = AIUpscaler(tmp_path, engine="lanczos")
    rgba = _design()
    out, method = upscaler.upscale_rgba(rgba)
    assert method == "lanczos"
    alpha = out[..., 3].astype(int)
    semi = ((alpha > 0) & (alpha < 255)).mean()
    lanczos = np.asarray(Image.fromarray(rgba[..., 3]).resize((360, 280), Image.LANCZOS)).astype(int)
    assert semi < ((lanczos > 0) & (lanczos < 255)).mean()  # narrower soft ramp
    assert ((alpha >= 128) == (lanczos >= 128)).mean() > 0.999  # same contour


@pytest.mark.skipif(not (MODEL_DIR / f"{MODEL_NAME}.pth").is_file(), reason="Real-ESRGAN model not downloaded yet")
def test_real_model_keeps_thin_diagonal_strokes_continuous(tmp_path):
    import shutil

    import cv2

    shutil.copy(MODEL_DIR / f"{MODEL_NAME}.pth", tmp_path / f"{MODEL_NAME}.pth")
    big = Image.new("RGBA", (640, 480), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    for i in range(5):
        d.line([(40 + i * 110, 30), (120 + i * 110, 450)], fill=(20, 20, 20, 255), width=6)  # ~1.5 px
    rgba = np.asarray(big.resize((160, 120), Image.LANCZOS))
    out, method = AIUpscaler(tmp_path).upscale_rgba(rgba)
    assert method == "ai"
    count, _ = cv2.connectedComponents((out[..., 3] >= 128).astype(np.uint8), connectivity=8)
    assert count - 1 == 5  # five strokes, none broken
    assert out[0, 0, 3] == 0 and out[-1, -1, 3] == 0
