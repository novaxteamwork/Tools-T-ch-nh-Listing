"""Local background removal engine (Phase 2, Mode A quality pass).

Uses rembg with ONNX Runtime only — PyTorch is never imported. Sessions are
created once per model and reused; model files are cached under
``storage/models`` via rembg's ``U2NET_HOME`` setting. At most
``MAX_CACHED_SESSIONS`` sessions stay resident (LRU): loading a third model
evicts the least-recently-used one and frees its ONNX arena, which matters
on 8 GB RAM machines.

Foreground decontamination: images within ``decontaminate_max_pixels`` are
removed with rembg's ``decontaminate=True`` (pymatting estimates the true
foreground colour for semi-transparent pixels, un-mixing the background
colour that causes halos at the source). Larger images skip it, and any
decontamination failure falls back to the plain cutout instead of failing
the request.

Compatibility note (verified against rembg 2.0.89):
- ``birefnet-general-lite`` → BiRefNetSessionGeneralLite (Swin-Tiny, ~215 MB)
- ``birefnet-general``      → BiRefNetSessionGeneral (927 MB, heavy RAM)
- ``isnet-general-use``     → ISNet (registered as DisSessionGeneralUse)
All names are resolved from rembg's live registry at runtime, so an
unsupported name fails with a clear error instead of being assumed present.
"""
from __future__ import annotations

import gc
import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from pod_studio.core.config import Settings
from pod_studio.core.errors import AppError

logger = logging.getLogger("pod_extractor.local_remover")

ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}
MODEL_FALLBACK = "CPUExecutionProvider"
#: Resident session cap (LRU). Two cover the usual default + quality pick;
#: a third load evicts the oldest to keep 8 GB RAM machines safe.
MAX_CACHED_SESSIONS = 2


def processing_error(exc: Exception, model: str) -> AppError:
    """Map inference failures to stable API errors."""
    message = str(exc)
    lowered = message.lower()
    if "bad allocation" in lowered or "out of memory" in lowered:
        return AppError(
            "insufficient_memory",
            f"Model '{model}' cần nhiều RAM hơn máy hiện có. "
            "Hãy dùng model isnet-general-use hoặc giảm kích thước ảnh.",
            507,
            detail={"model": model, "reason": message},
        )
    return AppError(
        "processing_failed",
        f"Tách nền thất bại: {message}",
        500,
        detail={"model": model},
    )


@dataclass
class RemovalResult:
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

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["output_path"] = str(self.output_path)
        return data


class LocalRemovalEngine:
    """Owns ONNX sessions and runs foreground/background separation."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._sessions: OrderedDict[str, Any] = OrderedDict()
        self._session_devices: dict[str, str] = {}
        self._lock = threading.Lock()

        # rembg stores models under <U2NET_HOME>/models/<name>; pointing the
        # home at the storage root yields storage/models/<name>.
        os.environ.setdefault("U2NET_HOME", str(settings.storage_dir))

    # ------------------------------------------------------------------
    # Registry helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _registry() -> dict[str, type]:
        from rembg.sessions import sessions

        return sessions

    def supported_models(self) -> list[str]:
        registry = self._registry()
        return [name for name in self._settings.local_model_choices if name in registry]

    def describe_models(self) -> list[dict[str, Any]]:
        registry = self._registry()
        return [
            {
                "id": name,
                "available": name in registry,
                "reason": None
                if name in registry
                else "Model không có trong registry của rembg đã cài.",
                "cached": self._model_file_exists(name) if name in registry else False,
                "default": name == self._settings.default_local_model,
            }
            for name in self._settings.local_model_choices
        ]

    def _assert_supported(self, model: str) -> None:
        registry = self._registry()
        if model not in self._settings.local_model_choices:
            raise AppError(
                "unsupported_model",
                f"Model '{model}' không nằm trong danh sách hỗ trợ.",
                422,
                detail={"allowed": list(self._settings.local_model_choices)},
            )
        if model not in registry:
            raise AppError(
                "model_unavailable",
                f"rembg đã cài không đăng ký model '{model}'.",
                501,
                detail={"registered": sorted(registry.keys())},
            )

    def validate_model(self, model: str) -> None:
        self._assert_supported(model)

    def _model_file_exists(self, model: str) -> bool:
        try:
            class_ = self._registry()[model]
            return class_.resolve_existing(f"{model}.onnx") is not None
        except Exception:  # registry lookups must never break health checks
            return False

    # ------------------------------------------------------------------
    # Providers / sessions
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_providers() -> list[str]:
        import onnxruntime as ort

        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", MODEL_FALLBACK]
        return [MODEL_FALLBACK]

    def _ensure_session(self, model: str) -> tuple[Any, bool, int]:
        """Return (session, was_cached, load_ms). Sessions are reused (LRU)."""
        with self._lock:
            if model in self._sessions:
                self._sessions.move_to_end(model)  # mark as most recently used
                return self._sessions[model], True, 0

            import onnxruntime as ort
            from rembg import new_session

            cached = self._model_file_exists(model)
            logger.info(
                "Loading model '%s' (%s) | providers=%s",
                model,
                "cached" if cached else "will download",
                self._resolve_providers(),
            )

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            started = time.perf_counter()
            try:
                session = new_session(
                    model,
                    sess_opts=opts,
                    providers=self._resolve_providers(),
                )
            except Exception as exc:  # download / CUDA / corrupt model file
                logger.exception("Failed to load model '%s'", model)
                raise AppError(
                    "model_load_failed",
                    f"Không nạp được model '{model}': {exc}",
                    500,
                    detail={"model": model},
                ) from exc
            load_ms = int((time.perf_counter() - started) * 1000)

            actual = list(session.inner_session.get_providers())
            device = "cuda" if "CUDAExecutionProvider" in actual else "cpu"
            if device == "cpu" and "CUDAExecutionProvider" in self._resolve_providers():
                logger.warning(
                    "CUDA provider requested but session fell back to CPU "
                    "(CUDA/cuDNN libraries likely missing)."
                )

            self._evict_lru_sessions()
            self._sessions[model] = session
            self._session_devices[model] = device
            logger.info(
                "Model '%s' ready | device=%s | providers=%s | load=%d ms | cached=%s",
                model,
                device,
                actual,
                load_ms,
                cached,
            )
            return session, cached, load_ms

    def _evict_lru_sessions(self) -> None:
        """Drop least-recently-used sessions so at most MAX stay resident.

        Must be called while holding ``self._lock`` and before inserting the
        incoming session. Dropping the rembg session releases the ONNX
        Runtime arena that dominates the engine's memory footprint.
        """
        while len(self._sessions) >= MAX_CACHED_SESSIONS:
            evicted_model, evicted_session = self._sessions.popitem(last=False)
            self._session_devices.pop(evicted_model, None)
            del evicted_session
            gc.collect()
            logger.info(
                "Evicted session '%s' (LRU cap %d) to free RAM",
                evicted_model,
                MAX_CACHED_SESSIONS,
            )

    def session_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def provider_info(self) -> dict[str, Any]:
        import onnxruntime as ort

        available = ort.get_available_providers()
        return {
            "onnxruntime": ort.__version__,
            "available": available,
            "selected": self._resolve_providers(),
        }

    # ------------------------------------------------------------------
    # Image validation
    # ------------------------------------------------------------------
    def _load_image(self, source: Path) -> tuple[Image.Image, str]:
        try:
            with Image.open(source) as probe:
                fmt = (probe.format or "").upper()
                width, height = probe.size
                probe.verify()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise AppError(
                "invalid_image",
                "File không phải ảnh hợp lệ hoặc đã bị hỏng.",
                400,
                detail={"file": source.name},
            ) from exc

        if fmt not in ALLOWED_FORMATS:
            raise AppError(
                "unsupported_image_format",
                f"Định dạng ảnh '{fmt or 'không rõ'}' không hỗ trợ.",
                415,
                detail={"allowed": sorted(ALLOWED_FORMATS)},
            )

        min_dim = self._settings.min_image_dimension
        max_dim = self._settings.max_image_dimension
        if width < min_dim or height < min_dim:
            raise AppError(
                "image_too_small",
                f"Ảnh quá nhỏ ({width}x{height}); tối thiểu {min_dim}px mỗi cạnh.",
                422,
            )
        if width > max_dim or height > max_dim:
            raise AppError(
                "image_dimensions_exceeded",
                f"Ảnh vượt giới hạn kích thước ({width}x{height} > {max_dim}px).",
                413,
            )
        if width * height > self._settings.max_image_pixels:
            raise AppError(
                "image_too_large",
                f"Ảnh vượt giới hạn {self._settings.max_image_pixels:,} pixel.",
                413,
            )

        try:
            image = Image.open(source)
            image.load()
            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")
        except Exception as exc:
            raise AppError(
                "invalid_image",
                "Không giải mã được dữ liệu ảnh.",
                400,
            ) from exc

        if image.size != (width, height):
            # EXIF rotation swaps dimensions; limits were checked on the
            # stored size, so re-check the oriented size too.
            oriented_w, oriented_h = image.size
            if (
                oriented_w > max_dim
                or oriented_h > max_dim
                or oriented_w * oriented_h > self._settings.max_image_pixels
            ):
                raise AppError(
                    "image_dimensions_exceeded",
                    f"Ảnh sau khi xoay vượt giới hạn ({oriented_w}x{oriented_h}).",
                    413,
                )

        return image, fmt

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _decontaminate_for(self, width: int, height: int) -> bool:
        """Decontaminate only within the configured pixel budget.

        pymatting's foreground estimation allocates several full-resolution
        float arrays, so images above ``decontaminate_max_pixels`` fall back
        to the plain cutout (the post-processor defringe still cleans the
        edge afterwards). A budget of 0 disables decontamination entirely.
        """
        budget = self._settings.decontaminate_max_pixels
        if budget <= 0:
            return False
        enabled = width * height <= budget
        if not enabled:
            logger.info(
                "Decontaminate skipped: %dx%d exceeds budget of %d px",
                width,
                height,
                budget,
            )
        return enabled

    def remove(self, source: Path, destination: Path, model: str) -> RemovalResult:
        self._assert_supported(model)
        image, fmt = self._load_image(source)
        input_width, input_height = image.size

        session, cached, load_ms = self._ensure_session(model)

        import numpy as np
        from rembg import remove as rembg_remove

        started = time.perf_counter()
        decontaminate = self._decontaminate_for(input_width, input_height)
        try:
            cutout = rembg_remove(image, session=session, decontaminate=decontaminate)
        except Exception as exc:
            if not decontaminate:
                logger.exception(
                    "Background removal failed | model=%s | file=%s",
                    model,
                    source.name,
                )
                raise processing_error(exc, model) from exc
            # Decontamination (pymatting) failed — retry the plain cutout so
            # the request still succeeds; the post-processor defringe cleans
            # the edges instead.
            logger.warning(
                "Decontaminated removal failed (%s); retrying without it "
                "| model=%s | file=%s",
                exc,
                model,
                source.name,
            )
            try:
                cutout = rembg_remove(image, session=session, decontaminate=False)
            except Exception as retry_exc:
                logger.exception(
                    "Background removal failed | model=%s | file=%s",
                    model,
                    source.name,
                )
                raise processing_error(retry_exc, model) from retry_exc
            decontaminate = False
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        if not isinstance(cutout, Image.Image):
            raise AppError("processing_failed", "rembg trả về dữ liệu không hợp lệ.", 500)
        if cutout.mode != "RGBA":
            cutout = cutout.convert("RGBA")

        if cutout.size != (input_width, input_height):
            logger.warning(
                "Model returned %s, resizing alpha back to input %s",
                cutout.size,
                (input_width, input_height),
            )
            cutout = cutout.resize((input_width, input_height), Image.Resampling.LANCZOS)

        alpha = np.asarray(cutout.getchannel("A"), dtype=np.uint8)
        alpha_min = int(alpha.min())
        alpha_max = int(alpha.max())
        transparent_ratio = round(float((alpha < 255).mean()), 4)

        if alpha_min == 255:
            logger.warning(
                "Output has no transparent pixels | model=%s | file=%s",
                model,
                source.name,
            )

        try:
            cutout.save(destination, format="PNG", optimize=True)
        except OSError as exc:
            raise AppError(
                "output_write_failed", "Không ghi được file kết quả.", 500
            ) from exc

        device = self._session_devices.get(model, "cpu")
        logger.info(
            "Removed background | model=%s | device=%s | input=%dx%d | "
            "output=%dx%d | alpha=[%d,%d] | transparent=%.2f%% | "
            "decontaminate=%s | inference=%d ms",
            model,
            device,
            input_width,
            input_height,
            cutout.width,
            cutout.height,
            alpha_min,
            alpha_max,
            transparent_ratio * 100,
            decontaminate,
            elapsed_ms,
        )

        return RemovalResult(
            output_path=destination,
            model=model,
            device=device,
            providers=list(session.inner_session.get_providers()),
            model_cached=cached,
            model_load_ms=load_ms,
            processing_time_ms=elapsed_ms,
            input_format=fmt,
            input_width=input_width,
            input_height=input_height,
            output_width=cutout.width,
            output_height=cutout.height,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            transparent_ratio=transparent_ratio,
        )
