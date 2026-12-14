"""AI Super-Resolution 4x for finished designs (Real-ESRGAN, ONNX Runtime, CPU).

Model: ``realesr-animevideov3`` (Real-ESRGAN, BSD-3-Clause, xinntao/Real-ESRGAN),
trained on drawn / flat artwork (clean continuous outlines, no photo-style
halos), a compact SRVGGNet: conv 3→64 + PReLU, 16 × (conv 64→64 + PReLU), conv 64→48,
PixelShuffle ×4, plus the input upscaled ×4 (nearest).

No PyTorch and no ``onnx`` package are needed, on Windows or macOS:
1. the official ``.pth`` is downloaded once (SHA-256 checked) into
   ``storage/models/realesrgan/``;
2. its weights are read with numpy through a restricted unpickler (only the
   tensor-rebuild functions are allowed: no code from the file ever runs);
3. the network is written as an ONNX file by the small protobuf writer below
   and cached next to it; ONNX Runtime (already used by rembg) runs it.

Any failure (no internet, bad file, runtime error) falls back to Lanczos for
that image, so a download is never blocked; the model is tried again later.

Alpha (RGBA) is handled apart from the colours:
- hidden pixels (alpha 0) first take the colour of the nearest visible pixel,
  so the network never sees chroma green / magenta or black under the
  transparency: no grey / black / coloured ring around strokes and small text;
- the colours AND the alpha channel (as a grey image) go through the
  network, so the contour is as sharp and continuous as the colours and
  sits exactly on them (Lanczos fallback: Lanczos alpha with its ramp
  narrowed around 50 %, same silhouette, crisp);
- alpha below 3/255 is cleared and everything farther than ``ALPHA_REACH``
  output pixels from the design (a smooth band computed at output size) is
  forced to alpha 0: the background stays 0, no ring, no 4×4 blocks.
"""
from __future__ import annotations

import collections
import hashlib
import logging
import pickle
import threading
import time
import zipfile
from pathlib import Path

import numpy as np

logger = logging.getLogger("pod_extractor.upscaler")

SCALE = 4
# realesr-animevideov3: the SRVGG model Real-ESRGAN trained on drawn / flat
# artwork. On real designs it keeps outlines continuous and clean where
# general-x4v3 (photos) added halos and speckle around strokes, and it is
# about 2.5x faster (16 instead of 32 body convs).
MODEL_NAME = "realesr-animevideov3"
MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth"
MODEL_SHA256 = "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d"
ONNX_VERSION = 1            # bump when the graph written below changes
TILE = 256                  # input pixels per tile side (bounded RAM on 8 GB machines)
TILE_PAD = 20               # > receptive field radius (18 convs 3x3): seamless tiles
RETRY_AFTER_SECONDS = 600   # after a failed model load, Lanczos for 10 min, then try again
ALPHA_FLOOR = 3             # output alpha below this (of 255) is noise: 0
ALPHA_REACH = 3             # output pixels may be visible this far (×4 px) beyond the source design
ALPHA_SOLID = 248           # AI alpha at or above this is fully opaque (network output ≈ 0.98-0.99)
FALLBACK_EDGE_GAIN = 2.0    # Lanczos alpha: ramp narrowed around 50 % (crisp, same silhouette)


# ---------------------------------------------------------------------------
# 1. reading the PyTorch checkpoint without PyTorch
# ---------------------------------------------------------------------------
_STORAGE_DTYPES = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64}


def _rebuild_tensor(storage, offset, size, stride, *_):
    if not size:
        return np.array(storage[offset], dtype=np.float32)
    view = np.lib.stride_tricks.as_strided(
        storage[offset:], shape=tuple(size), strides=tuple(s * storage.itemsize for s in stride))
    return np.ascontiguousarray(view, dtype=np.float32)


def load_pth_state_dict(path: Path) -> dict[str, np.ndarray]:
    """``params`` (or ``params_ema``) of a Real-ESRGAN checkpoint as numpy arrays."""
    with zipfile.ZipFile(path) as archive:
        pkl = next(n for n in archive.namelist() if n.endswith("/data.pkl"))
        prefix = pkl[: -len("data.pkl")]

        class _Restricted(pickle.Unpickler):
            def find_class(self, module, name):
                if (module, name) == ("collections", "OrderedDict"):
                    return collections.OrderedDict
                if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return _rebuild_tensor
                if module == "torch" and name in _STORAGE_DTYPES:
                    return name
                raise pickle.UnpicklingError(f"checkpoint refers to {module}.{name}: not allowed")

            def persistent_load(self, pid):
                _, kind, key, _location, _numel = pid
                return np.frombuffer(archive.read(f"{prefix}data/{key}"), dtype=_STORAGE_DTYPES[kind])

        with archive.open(pkl) as handle:
            data = _Restricted(handle).load()
    state = data.get("params_ema") or data.get("params") or data
    return {k: np.asarray(v, dtype=np.float32) for k, v in state.items()}


# ---------------------------------------------------------------------------
# 2. writing the ONNX file (protobuf, no ``onnx`` package)
# ---------------------------------------------------------------------------
def _varint(value: int) -> bytes:
    value &= (1 << 64) - 1  # negative int64 → two's complement, like protobuf
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _int(field: int, value: int) -> bytes:
    return _key(field, 0) + _varint(value)


def _bytes(field: int, value: bytes | str) -> bytes:
    data = value.encode() if isinstance(value, str) else value
    return _key(field, 2) + _varint(len(data)) + data


def _tensor(name: str, array: np.ndarray) -> bytes:  # TensorProto, FLOAT
    array = np.ascontiguousarray(array, dtype="<f4")
    return b"".join(_int(1, d) for d in array.shape) + _int(2, 1) + _bytes(8, name) + _bytes(9, array.tobytes())


def _attr_int(name: str, value: int) -> bytes:  # AttributeProto INT
    return _bytes(1, name) + _int(3, value) + _int(20, 2)


def _attr_ints(name: str, values: list[int]) -> bytes:  # AttributeProto INTS
    return _bytes(1, name) + b"".join(_int(8, v) for v in values) + _int(20, 7)


def _attr_str(name: str, value: str) -> bytes:  # AttributeProto STRING
    return _bytes(1, name) + _bytes(4, value) + _int(20, 3)


def _node(op: str, inputs: list[str], outputs: list[str], name: str, attrs: list[bytes] = ()) -> bytes:
    return (b"".join(_bytes(1, i) for i in inputs) + b"".join(_bytes(2, o) for o in outputs)
            + _bytes(3, name) + _bytes(4, op) + b"".join(_bytes(5, a) for a in attrs))


def _value_info(name: str, channels: int) -> bytes:  # float tensor [N, C, H, W], N/H/W dynamic
    dims = [_bytes(2, "N"), _int(1, channels), _bytes(2, "H"), _bytes(2, "W")]
    shape = b"".join(_bytes(1, d) for d in dims)
    tensor_type = _int(1, 1) + _bytes(2, shape)
    return _bytes(1, name) + _bytes(2, _bytes(1, tensor_type))


def build_srvgg_onnx(state: dict[str, np.ndarray], scale: int = SCALE) -> bytes:
    """ONNX model of an SRVGGNetCompact checkpoint (``body.N.weight``...).
    Input ``x``: float32 RGB in [0, 1], NCHW. Output ``residual``: the network
    output after PixelShuffle; the caller adds the nearest-upscaled input."""
    layers = sorted({int(k.split(".")[1]) for k in state if k.startswith("body.")})
    nodes, inits = [], []
    current = "x"
    for index in layers:
        weight = state[f"body.{index}.weight"]
        out = f"t{index}"
        if weight.ndim == 4:  # Conv 3x3, padding 1
            inits += [_tensor(f"w{index}", weight), _tensor(f"b{index}", state[f"body.{index}.bias"])]
            nodes.append(_node("Conv", [current, f"w{index}", f"b{index}"], [out], f"conv{index}",
                               [_attr_ints("kernel_shape", list(weight.shape[2:])), _attr_ints("pads", [1, 1, 1, 1])]))
        else:  # PReLU, one slope per channel
            inits.append(_tensor(f"a{index}", weight.reshape(-1, 1, 1)))
            nodes.append(_node("PRelu", [current, f"a{index}"], [out], f"prelu{index}"))
        current = out
    # PixelShuffle(scale) == DepthToSpace(blocksize=scale, mode="CRD").
    nodes.append(_node("DepthToSpace", [current], ["residual"], "pixel_shuffle",
                       [_attr_int("blocksize", scale), _attr_str("mode", "CRD")]))
    graph = (b"".join(_bytes(1, n) for n in nodes) + _bytes(2, f"{MODEL_NAME}-x{scale}")
             + b"".join(_bytes(5, t) for t in inits) + _bytes(11, _value_info("x", 3))
             + _bytes(12, _value_info("residual", 3)))
    opset = _bytes(1, "") + _int(2, 13)
    return _int(1, 8) + _bytes(2, "pod-design-extractor") + _bytes(7, graph) + _bytes(8, opset)


def srvgg_reference(state: dict[str, np.ndarray], x: np.ndarray, scale: int = SCALE) -> np.ndarray:
    """Slow pure-numpy forward pass (tests only): residual for NCHW ``x``."""
    layers = sorted({int(k.split(".")[1]) for k in state if k.startswith("body.")})
    for index in layers:
        weight = state[f"body.{index}.weight"]
        if weight.ndim == 4:
            n, c, h, w = x.shape
            padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
            cols = np.stack([padded[:, :, i:i + h, j:j + w] for i in range(3) for j in range(3)], axis=2)
            x = np.einsum("nckhw,ock->nohw", cols, weight.reshape(weight.shape[0], c, 9)) \
                + state[f"body.{index}.bias"][None, :, None, None]
        else:
            x = np.where(x >= 0, x, x * weight[None, :, None, None])
    n, c, h, w = x.shape
    out = x.reshape(n, c // scale**2, scale, scale, h, w).transpose(0, 1, 4, 2, 5, 3)
    return out.reshape(n, c // scale**2, h * scale, w * scale)


# ---------------------------------------------------------------------------
# 3. the upscaler
# ---------------------------------------------------------------------------
def bleed_hidden_colour(rgba: np.ndarray) -> np.ndarray:
    """Fully transparent pixels take the colour of the nearest visible pixel
    (alpha stays 0); visible pixels are not touched."""
    import cv2

    arr = rgba.copy()
    hidden = arr[..., 3] == 0
    if not hidden.any() or hidden.all():
        return arr
    _, labels = cv2.distanceTransformWithLabels(hidden.astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros((int(labels.max()) + 1, 3), dtype=np.uint8)
    lut[labels[~hidden]] = arr[~hidden][:, :3]
    arr[hidden, :3] = lut[labels[hidden]]
    return arr


def _uniform_blocks(alpha: np.ndarray) -> np.ndarray:
    """True where the pixel and its 8 neighbours share one alpha value: with
    ``flat`` this marks areas that are all 0 or all 255."""
    import cv2

    kernel = np.ones((3, 3), np.uint8)
    return cv2.dilate(alpha, kernel) == cv2.erode(alpha, kernel)


class AIUpscaler:
    """Thread-safe, lazily loaded Real-ESRGAN ×4 (``engine="lanczos"``: never loads the model)."""

    def __init__(self, model_dir: Path, engine: str = "ai", threads: int = 0) -> None:
        self.model_dir = Path(model_dir)
        self.engine = engine
        self.threads = threads
        self._session = None
        self._failed_at = 0.0
        self.last_error: str | None = None
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()   # one image at a time: CPU / RAM stay bounded

    # -- model ---------------------------------------------------------------
    @property
    def pth_path(self) -> Path:
        return self.model_dir / f"{MODEL_NAME}.pth"

    @property
    def onnx_path(self) -> Path:
        return self.model_dir / f"{MODEL_NAME}.v{ONNX_VERSION}.onnx"

    def status(self) -> dict:
        return {
            "engine": self.engine,
            "model": MODEL_NAME,
            "ready": self._session is not None,
            "downloaded": self.pth_path.is_file(),
            "lastError": self.last_error,
        }

    def _download(self) -> None:
        import httpx

        self.model_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.pth_path.with_suffix(".part")
        logger.info("downloading %s (once) from %s", MODEL_NAME, MODEL_URL)
        digest = hashlib.sha256()
        with httpx.stream("GET", MODEL_URL, follow_redirects=True, timeout=60) as response:
            response.raise_for_status()
            with open(tmp, "wb") as handle:
                for chunk in response.iter_bytes(1 << 16):
                    digest.update(chunk)
                    handle.write(chunk)
        if digest.hexdigest() != MODEL_SHA256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"model checksum mismatch ({digest.hexdigest()[:12]}…)")
        tmp.replace(self.pth_path)

    def _verified_pth(self) -> Path:
        if self.pth_path.is_file():
            digest = hashlib.sha256(self.pth_path.read_bytes()).hexdigest()
            if digest == MODEL_SHA256:
                return self.pth_path
            logger.warning("cached %s has a wrong checksum: downloading again", self.pth_path.name)
            self.pth_path.unlink()
        self._download()
        return self.pth_path

    def _ensure_session(self):
        if self._session is not None:
            return self._session
        if self.engine != "ai":
            return None
        if self._failed_at and time.time() - self._failed_at < RETRY_AFTER_SECONDS:
            return None
        with self._load_lock:
            if self._session is not None:
                return self._session
            try:
                import onnxruntime as ort

                if not self.onnx_path.is_file():
                    state = load_pth_state_dict(self._verified_pth())
                    tmp = self.onnx_path.with_suffix(".part")
                    tmp.write_bytes(build_srvgg_onnx(state))
                    tmp.replace(self.onnx_path)
                options = ort.SessionOptions()
                if self.threads:
                    options.intra_op_num_threads = self.threads
                self._session = ort.InferenceSession(str(self.onnx_path), options, providers=["CPUExecutionProvider"])
                self.last_error = None
                logger.info("AI upscaler ready | %s x%d | %s", MODEL_NAME, SCALE, self.onnx_path)
            except Exception as exc:  # never block a download over the model
                self._failed_at = time.time()
                self.last_error = f"{type(exc).__name__}: {exc}"
                self.onnx_path.unlink(missing_ok=True)
                logger.exception("AI upscaler unavailable — Lanczos fallback for %d s", RETRY_AFTER_SECONDS)
                return None
        return self._session

    # -- inference -------------------------------------------------------------
    def _upscale_rgb_ai(self, session, rgb: np.ndarray, skip: np.ndarray | None = None) -> np.ndarray:
        """Tiled ×4. A tile whose padded area is all True in ``skip`` (nothing
        visible there, or a flat alpha) is not run: nearest ×4 is exact for a
        flat area and invisible under alpha 0, and it saves most of the time
        on designs with a large transparent margin."""
        h, w = rgb.shape[:2]
        x = rgb.astype(np.float32) / 255.0
        out = np.empty((h * SCALE, w * SCALE, 3), dtype=np.uint8)
        for top in range(0, h, TILE):
            for left in range(0, w, TILE):
                bottom, right = min(top + TILE, h), min(left + TILE, w)
                t0, l0 = max(top - TILE_PAD, 0), max(left - TILE_PAD, 0)
                b0, r0 = min(bottom + TILE_PAD, h), min(right + TILE_PAD, w)
                tile = x[t0:b0, l0:r0]
                if skip is not None and skip[t0:b0, l0:r0].all():
                    core = rgb[top:bottom, left:right]
                    out[top * SCALE:bottom * SCALE, left * SCALE:right * SCALE] = np.repeat(
                        np.repeat(core, SCALE, axis=0), SCALE, axis=1)
                    continue
                inp = np.ascontiguousarray(tile.transpose(2, 0, 1)[None])
                residual = session.run(None, {"x": inp})[0][0].transpose(1, 2, 0)
                base = np.repeat(np.repeat(tile, SCALE, axis=0), SCALE, axis=1)
                result = np.clip(residual + base, 0.0, 1.0)
                crop = result[(top - t0) * SCALE:(bottom - t0) * SCALE, (left - l0) * SCALE:(right - l0) * SCALE]
                out[top * SCALE:bottom * SCALE, left * SCALE:right * SCALE] = np.rint(crop * 255.0).astype(np.uint8)
        return out

    @staticmethod
    def _lanczos(channels: np.ndarray) -> np.ndarray:
        import cv2

        h, w = channels.shape[:2]
        return cv2.resize(channels, (w * SCALE, h * SCALE), interpolation=cv2.INTER_LANCZOS4)

    def upscale_rgba(self, rgba: np.ndarray) -> tuple[np.ndarray, str]:
        """×4 of an RGBA uint8 array. Returns (array, "ai" | "lanczos").

        Colour and alpha go through the same model: the alpha channel is
        upscaled as a grey image, so the silhouette gets the same sharp,
        continuous, anti-aliased contour the model draws for the colours
        (a Lanczos alpha under AI colours was soft and wobbly: the dirty,
        jagged rims seen in Photoshop). The transparent area is limited to a
        smooth band around the source design, computed at output size."""
        import cv2

        src = bleed_hidden_colour(rgba)
        alpha = np.ascontiguousarray(src[..., 3])
        method = "lanczos"
        rgb = big_alpha = None
        session = self._ensure_session()
        if session is not None:
            try:
                hidden = alpha == 0
                flat = hidden | (alpha == 255)
                with self._run_lock:
                    rgb = self._upscale_rgb_ai(session, np.ascontiguousarray(src[..., :3]), skip=hidden)
                    grey = self._upscale_rgb_ai(session, np.ascontiguousarray(np.dstack([alpha] * 3)),
                                                skip=flat & _uniform_blocks(alpha))
                big_alpha = np.rint(grey.astype(np.float32).mean(axis=2)).astype(np.uint8)
                del grey
                # The network lands a hair under 1.0 on flat opaque areas
                # (250-254): those are opaque, not 98 % see-through.
                big_alpha[big_alpha >= ALPHA_SOLID] = 255
                method = "ai"
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                logger.exception("AI upscale failed for this image — Lanczos fallback")
                rgb = big_alpha = None
        if rgb is None:
            rgb = self._lanczos(np.ascontiguousarray(src[..., :3]))
            soft = self._lanczos(alpha).astype(np.float32)
            big_alpha = np.clip((soft - 127.5) * FALLBACK_EDGE_GAIN + 127.5, 0, 255).round().astype(np.uint8)
        big_alpha[big_alpha < ALPHA_FLOOR] = 0
        # Nothing visible farther than ALPHA_REACH output px from the design:
        # a smooth, round band (no 4×4 blocks), so no stray ringing / halo.
        h, w = alpha.shape
        present = cv2.resize((alpha > 0).astype(np.uint8) * 255, (w * SCALE, h * SCALE),
                             interpolation=cv2.INTER_LINEAR) > 0
        reach = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ALPHA_REACH + 1, 2 * ALPHA_REACH + 1))
        near = cv2.dilate(present.astype(np.uint8), reach).astype(bool)
        big_alpha[~near] = 0
        out = np.dstack([rgb, big_alpha])
        return bleed_hidden_colour(out), method


__all__ = ["SCALE", "AIUpscaler", "bleed_hidden_colour", "build_srvgg_onnx", "load_pth_state_dict",
           "srvgg_reference"]
