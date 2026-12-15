"""Centralized configuration for POD Extractor AI.

All tunable values and filesystem locations live here so that every
module reads from a single source of truth. Paths are resolved relative
to the project root (the folder that contains ``pod_studio/``), which keeps
the app portable on Windows regardless of the current working directory.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR: Path = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="POD_",
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "POD Design Extractor"
    app_version: str = "1.0.0"
    phase: int = 4
    host: str = "127.0.0.1"
    # Cổng mặc định 8100 (đổi bằng POD_PORT trong .env).
    port: int = 8100
    reload: bool = False

    log_level: str = "INFO"
    log_max_bytes: int = 5 * 1024 * 1024
    log_backup_count: int = 3

    max_upload_mb: int = 25
    allowed_extensions: tuple[str, ...] = (
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".bmp",
    )

    default_local_model: str = "isnet-general-use"
    local_model_choices: tuple[str, ...] = (
        "isnet-general-use",
        "birefnet-general-lite",
        "birefnet-general",
    )

    # Mode A quality knobs.
    # decontaminate_max_pixels: images up to this many pixels are removed with
    # rembg's foreground decontamination (un-mixes background colour out of the
    # soft edges at the source). 0 disables it entirely; larger images fall
    # back to the plain cutout so 8 GB RAM machines stay safe.
    # alpha_visibility_floor: post-processor edge-refinement zeroes alpha below
    # this value (0-255), killing ghost speckle amplified by the model's
    # per-image min-max mask stretch while keeping visible thin strokes.
    decontaminate_max_pixels: int = 4_000_000
    alpha_visibility_floor: int = 16
    min_image_dimension: int = 16
    max_image_dimension: int = 8000
    max_image_pixels: int = 36_000_000

    # Extra hint appended to the ChatGPT design-extraction prompt (batch flow).
    max_prompt_hint_chars: int = 500

    # "Tách Design qua ChatGPT" (batch job queue worked by the Chrome
    # extension's pool of ChatGPT tabs). Uploads are resized before queueing:
    # long edge 1500 px, JPEG 88% — small enough for 100 photos in the
    # browser, sharp enough for ChatGPT to read small text.
    design_input_max_side: int = 1500
    design_input_jpeg_quality: int = 88
    # A PROCESSING job with no result after this long is handed back to the
    # queue (PENDING) for another tab, at most ``design_job_max_retries``
    # times; then it is FAILED. The extension gives up on a job a little
    # earlier (175 s) and reports it, so this only catches dead tabs.
    design_job_timeout_seconds: int = 330  # two ChatGPT messages: tailored prompt, then the image
    design_job_max_retries: int = 2
    # A design an extension (≥ 3.3) no longer lists in its heartbeat goes back
    # to the queue after this long (its tab moved on / reloaded): no 5.5 min wait.
    # An extension profile silent this long (Chrome profile / web app tab
    # closed, extension removed): the designs it held go back to the queue.
    design_dead_profile_seconds: int = 60
    design_orphan_grace_seconds: int = 30
    # Background removal + post-processing of finished designs running at
    # the same time (limits RAM when many results arrive together).
    design_processing_workers: int = 2
    max_batch_size: int = 100

    # Xuất file: luôn phóng cố định 4x (rộng x4, cao x4, giữ tỷ lệ), PNG RGBA 300 DPI.
    # upscale_engine: "ai" = Real-ESRGAN x4 (ONNX Runtime, tự tải model ~5 MB lần đầu
    # vào storage/models/realesrgan/; lỗi model thì tự dùng Lanczos), "lanczos" = không dùng AI.
    # upscale_threads: số luồng CPU cho AI (0 = tự động).
    # upscale_prewarm: upscale sẵn ngay sau khi tách nền xong, bấm tải là có file ngay.
    upscale_engine: str = "ai"
    upscale_threads: int = 0
    upscale_prewarm: bool = True

    # Bài học chung (services/shared_lessons.py): lỗi Gemini QA lặp lại nhiều
    # trong cửa sổ trượt ``lessons_window`` lượt chấm gần nhất (>= ``lessons_threshold``
    # lượt có lỗi nhóm đó) → câu nhắc viết sẵn của nhóm được gắn vào prompt
    # lượt đầu của design mới; tối đa ``lessons_max_active`` câu. Chỉ đếm lỗi có
    # mức độ trong ``lessons_count_severities``. Bật/tắt và chỉnh lại trên Web.
    lessons_enabled: bool = True
    lessons_window: int = 50
    lessons_threshold: int = 5
    lessons_max_active: int = 5
    lessons_count_severities: tuple[str, ...] = ("critical", "major")

    # Luồng 2 (services/flow2_preprocess.py): ảnh được cắt đúng vùng design,
    # phóng to (cạnh dài ``flow2_target_side``), làm nét rồi mới gửi ChatGPT;
    # lô Luồng 2 chạy tối đa ``flow2_max_runs`` lượt (1 chính + 1 chạy lại).
    flow2_max_runs: int = 2
    flow2_target_side: int = 2048
    flow2_crop_padding: float = 0.08
    flow2_sharpen_percent: int = 120
    flow2_jpeg_quality: int = 92

    storage_dir: Path = Field(default=BASE_DIR / "storage")
    frontend_dir: Path = Field(default=BASE_DIR / "frontend")

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"Unsupported log level: {value}")
        return level

    @field_validator("decontaminate_max_pixels")
    @classmethod
    def _validate_decontaminate_budget(cls, value: int) -> int:
        if value < 0:
            raise ValueError("decontaminate_max_pixels must be >= 0 (0 disables it)")
        return value

    @field_validator("alpha_visibility_floor")
    @classmethod
    def _validate_alpha_visibility_floor(cls, value: int) -> int:
        if not 0 <= value <= 255:
            raise ValueError("alpha_visibility_floor must be within 0-255")
        return value

    @field_validator("upscale_engine")
    @classmethod
    def _validate_upscale_engine(cls, value: str) -> str:
        value = (value or "ai").strip().lower()
        if value not in ("ai", "lanczos"):
            raise ValueError("POD_UPSCALE_ENGINE phải là 'ai' hoặc 'lanczos'")
        return value

    @property
    def temp_dir(self) -> Path:
        return self.storage_dir / "temp"

    @property
    def output_dir(self) -> Path:
        return self.storage_dir / "output"

    @property
    def model_cache_dir(self) -> Path:
        return self.storage_dir / "models"

    @property
    def log_dir(self) -> Path:
        return self.storage_dir / "logs"

    @property
    def jobs_dir(self) -> Path:
        return self.storage_dir / "jobs"

    @property
    def batches_dir(self) -> Path:
        return self.storage_dir / "batches"

    @property
    def lessons_file(self) -> Path:
        return self.storage_dir / "lessons" / "shared_lessons.json"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def index_file(self) -> Path:
        return self.frontend_dir / "index.html"

    def ensure_directories(self) -> None:
        for path in (
            self.storage_dir,
            self.temp_dir,
            self.output_dir,
            self.model_cache_dir,
            self.log_dir,
            self.jobs_dir,
            self.batches_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
