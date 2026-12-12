"""POD Design Extractor — tách Design hàng loạt qua ChatGPT, chấm QA bằng Gemini, tải hàng loạt cho Designer."""
from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import nullcontext
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import base64
import io
import json
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask as StarletteBackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from pod_studio.core.config import Settings, get_settings
from pod_studio.core.errors import (
    AppError,
    app_error_handler,
    http_error_handler,
    validation_error_handler,
)
from pod_studio.core.logging_config import configure_logging
from pod_studio.core.schemas import HealthResponse
from pod_studio.services.design_jobs import (
    QA_MAX_RETRIES,
    CUTOUT_DONE,
    CUTOUT_FAILED,
    CUTOUT_RUNNING,
    DEFAULT_OPTIONS,
    PROVIDER,
    QA_FOLLOWUP_PROMPT,
    find_qa_fields,
    QA_PROMPT,
    parse_text_verdict,
    WORKER_ID_RE,
    DesignJobStore,
    build_prompt,
    compress_for_chatgpt,
    decode_image_base64,
    normalize_options,
)
from pod_studio.services.chroma_cutout import pick_chroma_key, remove_chroma_background
from pod_studio.services.design_cutout import DEFAULT_TOLERANCE, remove_flat_background
from pod_studio.services.local_remover import LocalRemovalEngine
from pod_studio.services.upscaler import SCALE as UPSCALE, AIUpscaler
from pod_studio.services.post_processor import (
    PRESET_CUSTOM,
    PRESET_ORIGINAL,
    SIZE_PRESETS,
    PostProcessor,
    PostProcessOptions,
)

logger = logging.getLogger("pod_extractor")

ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/bmp",
}
CHUNK_SIZE = 1024 * 1024
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
POST_PRESETS = (PRESET_ORIGINAL, *SIZE_PRESETS, PRESET_CUSTOM)
# The Chrome extension (any extension id) and pages served from this machine.
CORS_ORIGIN_REGEX = r"^(chrome-extension://[a-z0-9]+|https?://(localhost|127\.0\.0\.1)(:\d+)?)$"


# Extension builds older than this (single tab, Gemini) get no jobs.
MIN_EXTENSION_VERSION = (2, 0, 0)
PROFILE_LOCK_TTL_SECONDS = 30   # the running profile's lock lapses after this long without contact


class CutoutOptions(BaseModel):
    """Background removal of one ChatGPT design (others keep their value).

    ``design``: colour-key + flood fill (keeps all text and fine detail).
    ``ai``: the isnet segmentation model (for photos).
    """

    method: str | None = None
    tolerance: int | None = None
    holes: str | None = None


class BatchCreateBody(BaseModel):
    total: int
    options: dict | None = None


class ReleaseProfileBody(BaseModel):
    profileInstanceId: str
    reason: str | None = None


class BatchQaSettingsBody(BaseModel):
    autoRetryQaFail: bool


class QaResultBody(BaseModel):
    """Posted by a Gemini QA tab: ``result`` (the JSON object) or ``raw``
    (Gemini's whole answer, JSON extracted here); ``error`` on failure;
    ``rateLimited`` gives the pair back without counting a retry."""

    jobId: str
    workerId: str | None = None
    result: dict | None = None
    raw: str | None = None
    error: str | None = None
    rateLimited: bool = False
    fatal: bool = False   # e.g. Gemini signed out: QA_ERROR at once, no retry


class BatchOptionsBody(BaseModel):
    options: dict


class SubmitResultBody(BaseModel):
    """Posted by a ChatGPT tab: ``image`` on success, ``error`` on failure."""

    jobId: str
    workerId: str | None = None
    image: str | None = None
    error: str | None = None


class HeartbeatBody(BaseModel):
    """Sent by every extension build ≥ 2.0 every few seconds, running or paused."""

    profileId: str
    profileInstanceId: str | None = None
    version: str | None = None
    running: bool = False
    tabCount: int = 0
    busyTabs: int = 0
    takeover: bool = False   # sent when the web app in this profile woke the extension up


class ReleaseBody(BaseModel):
    jobId: str
    workerId: str | None = None
    reason: str | None = None


def extract_json_object(text: str) -> dict | None:
    """The last {...} block of ``text`` that parses as a JSON object with a
    score, at the top or nested in Gemini's own schema (Gemini may wrap it
    in ```json fences or add words)."""
    text = (text or "").replace("```json", "```")
    candidates = []
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start:i + 1])
    for chunk in reversed(candidates):
        try:
            data = json.loads(chunk)
        except ValueError:
            continue
        if isinstance(data, dict):
            fields = data if "score" in data else find_qa_fields(data)
            if "score" in fields:
                return fields
    return None


def _safe_stem(filename: str) -> str:
    """File name without extension, safe inside a ZIP (no folders)."""
    stem = Path(filename.replace("\\", "/")).name
    stem = stem.rsplit(".", 1)[0] if "." in stem else stem
    stem = re.sub(r'[\x00-\x1f<>:"|?*]', "_", stem).strip(" .")
    return stem or "design"


def _normalize_result_png(data: bytes, settings: Settings) -> bytes:
    """Check the ChatGPT image really is an image and re-encode it as PNG (full size)."""
    try:
        with Image.open(io.BytesIO(data)) as probe:
            width, height = probe.size
            if width * height > settings.max_image_pixels:
                raise AppError("image_too_large", "Ảnh kết quả có quá nhiều điểm ảnh.", 413)
            image = probe.convert("RGBA" if "A" in probe.getbands() else "RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise AppError("invalid_image", "Dữ liệu kết quả không phải ảnh hợp lệ.", 400) from exc
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


# Downloads are sent exactly as they are: no type sniffing, no proxy re-encoding (PNG → JPG).
_NO_CONVERT = {"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store, no-transform"}


def _check_storage(settings: Settings) -> dict[str, bool]:
    return {
        "temp_dir": settings.temp_dir.is_dir(),
        "output_dir": settings.output_dir.is_dir(),
        "model_cache_dir": settings.model_cache_dir.is_dir(),
        "log_dir": settings.log_dir.is_dir(),
    }


async def _stream_upload(
    file: UploadFile,
    settings: Settings,
    target: Path | None = None,
) -> int:
    """Validate type/extension/size and optionally persist while streaming."""
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()

    if not filename:
        raise AppError("missing_filename", "Thiếu tên file tải lên.", 400)
    if suffix not in settings.allowed_extensions:
        raise AppError(
            "unsupported_extension",
            f"Định dạng '{suffix or 'không rõ'}' không được hỗ trợ.",
            415,
            detail={"allowed": list(settings.allowed_extensions)},
        )
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise AppError(
            "unsupported_content_type",
            f"Content-Type '{file.content_type}' không hợp lệ.",
            415,
        )

    total = 0
    try:
        with open(target, "wb") if target else nullcontext() as handle:
            while chunk := await file.read(CHUNK_SIZE):
                total += len(chunk)
                if total > settings.max_upload_bytes:
                    raise AppError(
                        "file_too_large",
                        f"File vượt quá giới hạn {settings.max_upload_mb} MB.",
                        413,
                    )
                if handle is not None:
                    handle.write(chunk)
        if total == 0:
            raise AppError("empty_file", "File tải lên rỗng.", 400)
    except Exception:
        if target is not None:
            target.unlink(missing_ok=True)
        raise
    finally:
        await file.seek(0)
    return total


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    settings.ensure_directories()
    configure_logging(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        logger.info(
            "Starting %s v%s (phase %s) | temp=%s | output=%s | models=%s | logs=%s",
            settings.app_name,
            settings.app_version,
            settings.phase,
            settings.temp_dir,
            settings.output_dir,
            settings.model_cache_dir,
            settings.log_dir,
        )
        yield
        logger.info("Shutting down %s", settings.app_name)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Tool tách Design hàng loạt cho Designer: ChatGPT tách Design, Gemini chấm QA (Đạt > 90, tối đa 3 lượt), chọn & tải PNG trong suốt 300 DPI.",
        lifespan=lifespan,
    )

    app.state.settings = settings
    app.state.local_engine = LocalRemovalEngine(settings)
    app.state.post_processor = PostProcessor(settings)
    app.state.design_jobs = DesignJobStore(settings)
    app.state.upscaler = AIUpscaler(settings.model_cache_dir / "realesrgan", settings.upscale_engine,
                                    settings.upscale_threads)
    # One background upscale at a time (≈25 s of CPU per design on an M1).
    upscale_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="upscale")
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=CORS_ORIGIN_REGEX,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_error_handler)

    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        storage = _check_storage(settings)
        ok = all(storage.values())
        return HealthResponse(
            status="ok" if ok else "degraded",
            app=settings.app_name,
            version=settings.app_version,
            phase=settings.phase,
            mode="hybrid",
            timestamp=datetime.now(timezone.utc),
            storage=storage,
        )

    # Download URLs of the batch flow's images (cutout / ChatGPT result / final design).
    @app.get("/api/extract/local/{job_id}/result", tags=["design-jobs"])
    async def extract_local_result(job_id: str):
        if not JOB_ID_RE.fullmatch(job_id):
            raise AppError("invalid_job_id", "job_id không hợp lệ.", 400)
        output_path = settings.output_dir / f"{job_id}.png"
        if not output_path.is_file():
            raise AppError("result_not_found", "Không tìm thấy kết quả cho job này.", 404)
        return FileResponse(
            output_path,
            media_type="image/png",
            filename=f"pod-{job_id[:8]}.png",
        )

    @app.get("/api/process/post/{job_id}/result", tags=["design-jobs"])
    async def process_post_result(job_id: str):
        if not JOB_ID_RE.fullmatch(job_id):
            raise AppError("invalid_job_id", "job_id không hợp lệ.", 400)
        output_path = settings.output_dir / f"{job_id}.png"
        if not output_path.is_file():
            raise AppError(
                "result_not_found", "Không tìm thấy kết quả post-process cho job này.", 404
            )
        return FileResponse(
            output_path,
            media_type="image/png",
            filename=f"pod-post-{job_id[:8]}.png",
        )

    # ------------------------------------------------------------------
    # Tách Design qua ChatGPT: batch queue worked by the extension's pool
    # of ChatGPT tabs (see pod_studio/services/design_jobs.py)
    # ------------------------------------------------------------------
    # Workers (one per ChatGPT tab, any Chrome profile) seen recently.
    app.state.extension_workers = {}
    app.state.qa_workers = {}
    app.state.extension_profiles = {}
    # Single-profile lock: only one Chrome profile runs the pool at a time.
    app.state.active_profile = None   # {"id", "ts"}
    profile_lock = threading.Lock()

    def _acquire_profile(pid: str) -> str | None:
        """Take or refresh the lock for ``pid``; the holder's id if another
        profile holds it."""
        with profile_lock:
            holder = app.state.active_profile
            now = time.time()
            if holder and holder["id"] != pid and now - holder["ts"] < PROFILE_LOCK_TTL_SECONDS:
                return holder["id"]
            app.state.active_profile = {"id": pid, "ts": now}
            return None

    def _take_profile(pid: str) -> None:
        with profile_lock:
            app.state.active_profile = {"id": pid, "ts": time.time()}

    def _release_profile(pid: str) -> None:
        with profile_lock:
            if app.state.active_profile and app.state.active_profile["id"] == pid:
                app.state.active_profile = None

    def _active_profile() -> str | None:
        holder = app.state.active_profile
        if holder and time.time() - holder["ts"] < PROFILE_LOCK_TTL_SECONDS:
            return holder["id"]
        return None

    def _pending_count(store) -> int:
        return store.counts().get("PENDING", 0)
    app.state.extension_legacy_seen = None
    processing_slots = threading.BoundedSemaphore(max(1, settings.design_processing_workers))

    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    def _process_design(store: DesignJobStore, job_id: str) -> dict:
        """Background removal + post-processing of one finished design.

        Same pipeline as the single image: colour-key cutout (keeps text and
        thin strokes; or isnet when the batch asks for "ai"), then auto-crop,
        defringe and edge smoothing, exported as a 300 DPI PNG at full size.
        """
        with processing_slots:
            job = store.get(job_id)
            options = job.get("options") or {}
            previous = (job.get("cutout") or {}).get("previous") or {}
            cutout_id = uuid.uuid4().hex
            final_id = uuid.uuid4().hex
            cutout_path = settings.output_dir / f"{cutout_id}.png"
            final_path = settings.output_dir / f"{final_id}.png"
            try:
                if options.get("method") == "ai":
                    engine: LocalRemovalEngine = app.state.local_engine
                    info = engine.remove(
                        store.result_path(job), cutout_path, settings.default_local_model
                    ).to_dict()
                    info["method"] = "ai"
                elif options.get("method") == "chroma":
                    info = remove_chroma_background(
                        store.result_path(job), cutout_path,
                        tolerance=options.get("tolerance", DEFAULT_TOLERANCE),
                        fallback_holes=options.get("holes", "auto"),
                    ).to_dict()
                else:
                    info = remove_flat_background(
                        store.result_path(job), cutout_path,
                        tolerance=options.get("tolerance", DEFAULT_TOLERANCE),
                        holes=options.get("holes", "auto"),
                    ).to_dict()
                processor: PostProcessor = app.state.post_processor
                post = processor.process(
                    cutout_path,
                    final_path,
                    PostProcessOptions(
                        auto_crop=options.get("auto_crop", True),
                        padding=options.get("crop_padding", 24),
                        defringe=options.get("defringe", True),
                        erosion_px=0,
                        edge_refine=options.get("edge_refine", True),
                        size_preset=PRESET_ORIGINAL,
                        width=None,
                        height=None,
                        canvas_padding=0,
                    ),
                ).to_dict()
            except Exception as exc:
                cutout_path.unlink(missing_ok=True)
                final_path.unlink(missing_ok=True)
                logger.exception("design job processing failed | job=%s", job_id)
                message = exc.message if isinstance(exc, AppError) else "Tách nền / hậu kỳ ảnh kết quả thất bại."
                cutout = {"status": CUTOUT_FAILED, "error": message, "method": options.get("method")}
                store.finish_cutout(job_id, cutout)
                return cutout
            info.update(
                status=CUTOUT_DONE,
                job_id=cutout_id,
                download_url=f"/api/extract/local/{cutout_id}/result",
                final={
                    "id": final_id,
                    "download_url": f"/api/process/post/{final_id}/result",
                    "width": post["canvas_width"] or post["content_width"],
                    "height": post["canvas_height"] or post["content_height"],
                    "dpi": post["dpi"],
                    "sizeBytes": post["output_size_bytes"],
                    "auto_crop": options.get("auto_crop", True),
                    "defringe": post["defringe_applied"],
                    "edge_refined": post["edge_refined"],
                },
                options=options,
            )
            store.finish_cutout(job_id, info)
            store.qa_enqueue(job_id)  # → Gemini QA queue
            # Files of the earlier processing of this job are replaced (4x exports too).
            for old in (previous.get("job_id"), (previous.get("final") or {}).get("id")):
                if old and JOB_ID_RE.fullmatch(old):
                    (settings.output_dir / f"{old}.png").unlink(missing_ok=True)
                    for cached in settings.output_dir.glob(f"{old}_x4*.png"):
                        cached.unlink(missing_ok=True)
            _prewarm(job_id)
            logger.info(
                "design job processed | job=%s | method=%s | tolerance=%s | holes=%s | final=%sx%s",
                job_id, info.get("method"), info.get("tolerance"), info.get("holes"),
                info["final"]["width"], info["final"]["height"],
            )
            return info

    def _batch_summary(store: DesignJobStore, batch_id: str) -> dict:
        store.get_batch(batch_id)  # 404 for an unknown batch
        _advance_runs(store)
        batch = store.get_batch(batch_id)
        jobs = store.batch_jobs(batch_id)
        for job in jobs:
            if _design_ready(job):
                final = job["cutout"]["final"]
                ready = _x4_path(final["id"], "transparent").is_file()
                job["upscale"] = {"scale": UPSCALE, "width": final["width"] * UPSCALE,
                                  "height": final["height"] * UPSCALE, "ready": ready}
                if not ready:
                    _prewarm(job["jobId"])  # designs cut out before this server started
        return {
            "batch": batch,
            "counts": store.counts(batch_id),
            "qaCounts": store.qa_counts(batch_id),
            "jobs": jobs,
            "workers": _active_workers(),
            "qaWorkers": _active_workers(app.state.qa_workers),
        }

    def _advance_runs(store: DesignJobStore) -> list[str]:
        """Lượt chạy: a batch whose run is over sends the photos QA did not
        pass (<= 90) back to ChatGPT, up to 3 runs."""
        try:
            redone = store.advance_runs()
        except Exception:  # never break polling / QA over the run loop
            logger.exception("advance runs failed")
            return []
        if redone:
            logger.info("next run | %d photo(s) back to ChatGPT: %s", len(redone), ", ".join(redone))
        return redone

    def _active_workers(workers: dict | None = None) -> list[dict]:
        cutoff = time.time() - 30
        return [
            {"workerId": wid, **{k: v for k, v in info.items() if k != "ts"}}
            for wid, info in sorted((app.state.extension_workers if workers is None else workers).items())
            if info["ts"] >= cutoff
        ]

    @app.post("/api/batches", status_code=201, tags=["design-jobs"])
    async def create_batch(request: Request, body: BatchCreateBody):
        """Start a batch: its options apply to every photo uploaded into it."""
        if not 1 <= body.total <= settings.max_batch_size:
            raise AppError(
                "invalid_batch_size", f"Mỗi lô từ 1 đến {settings.max_batch_size} ảnh.", 400
            )
        store: DesignJobStore = request.app.state.design_jobs
        batch = store.create_batch(body.total, body.options)
        logger.info("batch created | batch=%s | total=%d | options=%s", batch["batchId"], body.total, batch["options"])
        return batch

    @app.get("/api/batches/{batch_id}", tags=["design-jobs"])
    async def get_batch(request: Request, batch_id: str):
        """Dashboard: every job of the batch, counts and connected workers."""
        if not JOB_ID_RE.fullmatch(batch_id):
            raise AppError("invalid_batch_id", "batchId không hợp lệ.", 400)
        return _batch_summary(request.app.state.design_jobs, batch_id)

    @app.post("/api/batches/{batch_id}/retry-failed", tags=["design-jobs"])
    async def retry_failed(request: Request, batch_id: str, background: BackgroundTasks):
        store: DesignJobStore = request.app.state.design_jobs
        if not JOB_ID_RE.fullmatch(batch_id):
            raise AppError("invalid_batch_id", "batchId không hợp lệ.", 400)
        retried, reprocessed = 0, 0
        for job in store.batch_jobs(batch_id):
            if job["status"] == "FAILED":
                store.retry(job["jobId"])
                retried += 1
            elif job["status"] == "COMPLETED" and (job.get("cutout") or {}).get("status") == CUTOUT_FAILED:
                store.start_cutout(job["jobId"])
                background.add_task(run_in_threadpool, _process_design, store, job["jobId"])
                reprocessed += 1
        return {"retried": retried, "reprocessed": reprocessed}

    @app.post("/api/batches/{batch_id}/reprocess", tags=["design-jobs"])
    async def reprocess_batch(
        request: Request, batch_id: str, body: BatchOptionsBody, background: BackgroundTasks
    ):
        """New cutout / post-processing options for the whole batch: finished
        designs are processed again, the rest will use them when they finish."""
        if not JOB_ID_RE.fullmatch(batch_id):
            raise AppError("invalid_batch_id", "batchId không hợp lệ.", 400)
        store: DesignJobStore = request.app.state.design_jobs
        batch = store.set_batch_options(batch_id, body.options)
        count = 0
        for job in store.batch_jobs(batch_id):
            if job["status"] == "COMPLETED" and (job.get("cutout") or {}).get("status") != CUTOUT_RUNNING:
                store.start_cutout(job["jobId"])
                background.add_task(run_in_threadpool, _process_design, store, job["jobId"])
                count += 1
        return {"batch": batch, "reprocessing": count}

    @app.post("/api/batches/{batch_id}/qa-settings", tags=["design-jobs"])
    async def batch_qa_settings(request: Request, batch_id: str, body: BatchQaSettingsBody):
        """Switch "re-run ChatGPT once when QA says FAIL" for the batch."""
        if not JOB_ID_RE.fullmatch(batch_id):
            raise AppError("invalid_batch_id", "batchId không hợp lệ.", 400)
        return request.app.state.design_jobs.set_batch_qa_settings(batch_id, body.autoRetryQaFail)

    @app.get("/api/batches/{batch_id}/zip", tags=["design-jobs"])
    async def download_batch_zip(request: Request, batch_id: str, only: str | None = None):
        """All print-ready transparent PNGs of the batch, named after the
        uploaded photos (``IMG_0025.jpeg`` -> ``IMG_0025.png``).
        ``only=passed``: just the designs Gemini QA scored above 90 (91–100)."""
        if not JOB_ID_RE.fullmatch(batch_id):
            raise AppError("invalid_batch_id", "batchId không hợp lệ.", 400)
        store: DesignJobStore = request.app.state.design_jobs
        jobs = store.batch_jobs(batch_id)
        ready = [
            j for j in jobs
            if j["status"] == "COMPLETED" and (j.get("cutout") or {}).get("status") == CUTOUT_DONE
        ]
        if only == "passed":
            ready = [
                j for j in ready
                if (j.get("qa") or {}).get("status") == "QA_DONE" and j["qa"]["result"]["verdict"] == "PASS"
                and not j["qa"]["result"].get("estimated")  # an estimated score is not proof of quality
            ]
            if not ready:
                raise AppError("nothing_to_download", "Chưa có ảnh nào được QA chấm Đạt (90–100) trong lô này.", 404)
        if not ready:
            raise AppError("nothing_to_download", "Chưa có ảnh nào hoàn tất trong lô này.", 404)
        zip_path = settings.temp_dir / f"batch-{batch_id}-{uuid.uuid4().hex[:8]}.zip"

        def _build() -> None:
            used: set[str] = set()
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:
                for job in ready:
                    base = _safe_stem(job["image"].get("filename") or f"design-{job['index'] + 1:03d}")
                    name, n = f"{base}.png", 2
                    while name.lower() in used:
                        name, n = f"{base} ({n}).png", n + 1
                    used.add(name.lower())
                    path = _export_file(job, "transparent")  # 4x, RGBA, 300 DPI
                    archive.write(path, name)
                    _release_export(path)

        await run_in_threadpool(_build)
        return FileResponse(
            zip_path,
            media_type="application/zip",
            filename=f"pod-designs-{batch_id[:8]}-{'dat-chuan-' if only == 'passed' else ''}{len(ready)}-png.zip",
            background=StarletteBackgroundTask(zip_path.unlink, missing_ok=True),
        )

    # ---- Export: every download is the design upscaled exactly 4x ----------
    # Width x4, height x4 (aspect kept), AI Real-ESRGAN (Lanczos only if the
    # model cannot be used), lossless PNG with 300 DPI (pHYs).
    # bg="transparent": PNG 32-bit RGBA, alpha = 0 all around the design.
    # bg="white": the same 4x design flattened on pure white #FFFFFF, PNG
    # 24-bit RGB (no alpha channel: never black / checkerboard anywhere).
    # AI results are cached next to the design (<final id>_x4.png /
    # _x4_white.png): later downloads and ZIPs are instant.
    x4_locks: dict[str, threading.Lock] = {}
    x4_locks_guard = threading.Lock()

    def _parse_bg(bg: str | None) -> str:
        bg = (bg or "transparent").lower()
        if bg not in ("transparent", "white", "both"):
            raise AppError("invalid_bg", "bg phải là 'transparent', 'white' hoặc 'both'.", 400)
        return bg

    def _x4_path(final_id: str, bg: str) -> Path:
        return settings.output_dir / f"{final_id}_x4{'_white' if bg == 'white' else ''}.png"

    def _design_rgba(job: dict) -> Image.Image:
        with Image.open(_design_path(job)) as im:
            im.load()
            rgba = im.convert("RGBA")
        if _solid_border(rgba):
            rgba = _cut_out_again(job, rgba)
        return rgba

    def _encode_png(image: Image.Image) -> bytes:
        buf = io.BytesIO()
        image.save(buf, "PNG", dpi=(300, 300), compress_level=6)  # PNG is lossless at every level
        return buf.getvalue()

    def _export_file(job: dict, bg: str) -> Path:
        """Path of the 4x export of the design (made and cached on first use).
        A Lanczos fallback is written to a temp file, never cached, so the AI
        version replaces it as soon as the model works again."""
        final_id = job["cutout"]["final"]["id"]
        cached = _x4_path(final_id, bg)

        def fresh(path: Path) -> bool:  # never older than the design file it was made from
            return path.is_file() and path.stat().st_mtime >= _design_path(job).stat().st_mtime

        if fresh(cached):
            return cached
        with x4_locks_guard:
            lock = x4_locks.setdefault(final_id, threading.Lock())
        with lock:  # the background prewarm and a download never upscale the same design twice
            if fresh(cached):
                return cached
            transparent = _x4_path(final_id, "transparent")
            if fresh(transparent):
                with Image.open(transparent) as im:
                    im.load()
                    big, method = im.convert("RGBA"), "ai"
            else:
                started = time.time()
                upscaler: AIUpscaler = app.state.upscaler
                arr, method = upscaler.upscale_rgba(np.asarray(_design_rgba(job)))
                big = Image.fromarray(arr, "RGBA")
                logger.info("upscale x%d | job=%s | %s | %dx%d | %.1f s", UPSCALE, job["jobId"], method,
                            big.width, big.height, time.time() - started)
            if bg == "white":
                flat = Image.new("RGBA", big.size, (255, 255, 255, 255))
                flat.alpha_composite(big)
                image = flat.convert("RGB")
            else:
                image = big
            if method == "ai":
                target = cached
                if bg == "white" and not fresh(transparent):  # keep the RGBA too: one AI run per design
                    tmp = transparent.with_suffix(".part")
                    tmp.write_bytes(_encode_png(big))
                    tmp.replace(transparent)
            else:
                target = settings.temp_dir / f"x4-{uuid.uuid4().hex[:12]}-{cached.name}"
            tmp = target.with_suffix(".part")
            tmp.write_bytes(_encode_png(image))
            tmp.replace(target)
            return target

    def _release_export(path: Path) -> None:
        if path.parent == settings.temp_dir:  # uncached Lanczos fallback
            path.unlink(missing_ok=True)

    prewarm_queued: set[str] = set()
    prewarm_guard = threading.Lock()

    def _prewarm(job_id: str) -> None:
        """Upscale a design in the background as soon as it is cut out (once per job in the queue)."""
        if not settings.upscale_prewarm or settings.upscale_engine != "ai":
            return
        with prewarm_guard:
            if job_id in prewarm_queued:
                return
            prewarm_queued.add(job_id)

        def _run() -> None:
            try:
                job = app.state.design_jobs.get(job_id)
                if _design_ready(job):
                    _release_export(_export_file(job, "transparent"))
            except Exception:
                logger.exception("upscale prewarm failed | job=%s", job_id)
            finally:
                with prewarm_guard:
                    prewarm_queued.discard(job_id)

        upscale_pool.submit(_run)

    def _solid_border(rgba: Image.Image) -> bool:
        """The outer 2 px ring is (almost) all opaque: the background was never
        removed (a design is cut out with transparent padding around it)."""
        alpha = np.asarray(rgba.getchannel("A"))
        ring = np.concatenate([alpha[:2].ravel(), alpha[-2:].ravel(), alpha[:, :2].ravel(), alpha[:, -2:].ravel()])
        return bool((ring >= 250).mean() > 0.9)

    def _cut_out_again(job: dict, rgba: Image.Image) -> Image.Image:
        options = job.get("options") or {}
        tmp = settings.temp_dir / f"ps-{uuid.uuid4().hex[:12]}"
        src, out = tmp.with_suffix(".src.png"), tmp.with_suffix(".out.png")
        try:
            rgba.convert("RGB").save(src, "PNG")
            remove_flat_background(src, out, tolerance=int(options.get("tolerance") or DEFAULT_TOLERANCE),
                                   holes=options.get("holes") if options.get("holes") in ("auto", "thin", "keep", "remove") else "auto")
            with Image.open(out) as im:
                im.load()
                logger.warning("photoshop export | job=%s | solid background left in the design: cut out again", job["jobId"])
                return im.convert("RGBA")
        except Exception:
            logger.exception("photoshop export | job=%s | could not cut the background out again", job["jobId"])
            return rgba
        finally:
            src.unlink(missing_ok=True)
            out.unlink(missing_ok=True)

    def _photoshop_name(job: dict, bg: str = "transparent") -> str:
        stem = _safe_stem(job["image"].get("filename") or f"design-{job.get('index', 0) + 1:03d}")
        return f"{stem}_white_bg.png" if bg == "white" else f"{stem}_design_transparent.png"

    def _photoshop_jobs(store: DesignJobStore, ids: str) -> list[dict]:
        wanted = [i for i in dict.fromkeys(x.strip() for x in ids.split(",")) if i]
        if not wanted:
            raise AppError("nothing_selected", "Chưa chọn Design nào.", 400)
        if len(wanted) > settings.max_batch_size or not all(JOB_ID_RE.fullmatch(i) for i in wanted):
            raise AppError("invalid_ids", "Danh sách Design không hợp lệ.", 400)
        jobs = [store.get(i) for i in wanted]
        ready = [j for j in jobs if _design_ready(j)]
        if not ready:
            raise AppError("design_not_ready", "Các Design đã chọn chưa tách nền xong.", 409)
        return ready

    @app.get("/api/output-settings", tags=["design-jobs"])
    async def output_settings(request: Request):
        """Xuất cố định 4x, 300 DPI, và tình trạng AI upscale (model, lỗi gần nhất)."""
        return {"scale": UPSCALE, "dpi": 300, **request.app.state.upscaler.status()}

    @app.get("/api/design-jobs/photoshop-zip", tags=["design-jobs"])
    async def photoshop_zip(request: Request, ids: str, bg: str | None = None):
        """"Tải Design đã chọn (.ZIP)": only the chosen designs (``ids``: job ids,
        comma separated), each upscaled 4x, 300 DPI. ``bg``: transparent
        (``<tên>_design_transparent.png``), white (``<tên>_white_bg.png``) or both."""
        store: DesignJobStore = request.app.state.design_jobs
        mode = _parse_bg(bg)
        jobs = _photoshop_jobs(store, ids)
        kinds = ["transparent", "white"] if mode == "both" else [mode]
        zip_path = settings.temp_dir / f"photoshop-{uuid.uuid4().hex[:12]}.zip"

        def _build() -> None:
            used: set[str] = set()
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:  # PNGs are compressed already
                for job in sorted(jobs, key=lambda j: (j.get("batchId") or "", j.get("index", 0))):
                    for kind in kinds:
                        base = _photoshop_name(job, kind)[: -len(".png")]
                        name, n = f"{base}.png", 2
                        while name.lower() in used:  # same photo name twice: never overwritten when unzipped
                            name, n = f"{base} ({n}).png", n + 1
                        used.add(name.lower())
                        path = _export_file(job, kind)
                        archive.write(path, name)
                        _release_export(path)

        try:
            await run_in_threadpool(_build)
        except BaseException:
            zip_path.unlink(missing_ok=True)
            raise
        label = {"transparent": "trong-suot", "white": "nen-trang", "both": "trong-suot-va-nen-trang"}[mode]
        return FileResponse(zip_path, media_type="application/zip", filename=f"designs-{label}-4x-{len(jobs)}-png.zip",
                            headers=_NO_CONVERT, background=StarletteBackgroundTask(zip_path.unlink, missing_ok=True))

    @app.get("/api/design-jobs/{job_id}/photoshop-png", tags=["design-jobs"])
    async def photoshop_png(request: Request, job_id: str, bg: str | None = None):
        """"Tải PNG": one design upscaled 4x, 300 DPI. ``bg=white``: on pure
        white (RGB, no alpha), named ``<tên>_white_bg.png``; otherwise RGBA."""
        store: DesignJobStore = request.app.state.design_jobs
        mode = _parse_bg(bg)
        if mode == "both":
            raise AppError("invalid_bg", "Tải lẻ: bg là 'transparent' hoặc 'white'.", 400)
        job = store.get(job_id)
        if not _design_ready(job):
            raise AppError("design_not_ready", "Design chưa tách nền xong.", 409)
        path = await run_in_threadpool(_export_file, job, mode)
        name = _photoshop_name(job, mode)
        ascii_name = name.encode("ascii", "replace").decode().replace("?", "_").replace('"', "_")
        return FileResponse(path, media_type="image/png", headers={
            **_NO_CONVERT, "Content-Disposition": f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(name)}"},
            background=StarletteBackgroundTask(_release_export, path))

    @app.post("/api/design-jobs", status_code=201, tags=["design-jobs"])
    async def create_design_job(
        request: Request,
        file: UploadFile = File(..., description="Ảnh mẫu cần tách design"),
        batch_id: str | None = Form(None, description="Lô ảnh (từ POST /api/batches)."),
        index: int = Form(0, ge=0, description="Thứ tự ảnh trong lô."),
        prompt_hint: str = Form("", description="Gợi ý thêm cho prompt (tùy chọn)."),
        provider: str = Form(PROVIDER, description="Chỉ còn 'chatgpt'."),
    ):
        store: DesignJobStore = request.app.state.design_jobs
        if provider != PROVIDER:
            raise AppError(
                "invalid_provider", "Chỉ còn hỗ trợ ChatGPT (provider=chatgpt).", 400,
                detail={"allowed": [PROVIDER]},
            )
        if batch_id is not None:
            if not JOB_ID_RE.fullmatch(batch_id):
                raise AppError("invalid_batch_id", "batchId không hợp lệ.", 400)
            store.get_batch(batch_id)  # 404 when unknown
        batch = store.get_batch(batch_id) if batch_id else None
        method = (batch["options"] if batch else DEFAULT_OPTIONS).get("method")
        prompt = build_prompt(prompt_hint, settings.max_prompt_hint_chars)  # checks the hint early
        job_id = store.new_job_id()
        upload = store.source_path(job_id, "_upload" + Path(file.filename or "").suffix.lower())
        source = store.source_path(job_id, ".jpg")
        upload.parent.mkdir(parents=True, exist_ok=True)
        try:
            original_size = await _stream_upload(file, settings, target=upload)
            # Long edge 1500 px, JPEG 88%: light for 100 photos, sharp for small text.
            width, height = await run_in_threadpool(
                compress_for_chatgpt,
                upload,
                source,
                max_side=settings.design_input_max_side,
                quality=settings.design_input_jpeg_quality,
                max_pixels=settings.max_image_pixels,
            )
            upload.unlink()
            size = source.stat().st_size
            chroma_key = None
            if method == "chroma":
                # Background colour that contrasts with this photo's artwork.
                chroma_key = await run_in_threadpool(pick_chroma_key, source)
                prompt = build_prompt(prompt_hint, settings.max_prompt_hint_chars, chroma_key)
            job = store.create(
                job_id,
                source,
                file.filename or "",
                size,
                prompt,
                extra_image_info={"width": width, "height": height, "originalSizeBytes": original_size},
                batch_id=batch_id,
                index=index,
                chroma_key=chroma_key,
            )
        except Exception:
            store.discard(job_id)
            raise
        logger.info(
            "design job created | job=%s | batch=%s #%d | file=%s | original=%d bytes | sent=%dx%d %d bytes | bg=%s",
            job_id, batch_id, index, file.filename, original_size, width, height, size, job.get("chromaKey") or "white",
        )
        return job

    @app.get("/api/design-jobs", tags=["design-jobs"])
    async def list_design_jobs(request: Request):
        return {"jobs": request.app.state.design_jobs.list()}

    @app.get("/api/design-jobs/{job_id}", tags=["design-jobs"])
    async def get_design_job(request: Request, job_id: str, include_base64: bool = False):
        return request.app.state.design_jobs.get(job_id, include_base64=include_base64)

    @app.get("/api/design-jobs/{job_id}/image", tags=["design-jobs"])
    async def get_design_job_image(request: Request, job_id: str):
        store: DesignJobStore = request.app.state.design_jobs
        job = store.get(job_id)
        path = store.image_path(job)
        if not path.is_file():
            raise AppError("image_not_found", "Không tìm thấy ảnh gốc của tác vụ.", 404)
        return FileResponse(path, media_type=job["image"]["mimeType"])

    @app.post("/api/design-jobs/{job_id}/retry", tags=["design-jobs"])
    async def retry_design_job(request: Request, job_id: str, background: BackgroundTasks):
        """"Chạy lại": a FAILED job goes back to the queue; a finished job whose
        background removal failed is processed again."""
        store: DesignJobStore = request.app.state.design_jobs
        job = store.get(job_id)
        if job["status"] == "COMPLETED" and (job.get("cutout") or {}).get("status") == CUTOUT_FAILED:
            job = store.start_cutout(job_id)
            background.add_task(run_in_threadpool, _process_design, store, job_id)
            return job
        return store.retry(job_id)

    @app.post("/api/design-jobs/{job_id}/cutout", tags=["design-jobs"])
    async def recut_design_job(job_id: str, request: Request, body: CutoutOptions):
        """Process one finished design again with other options (synchronous)."""
        store: DesignJobStore = request.app.state.design_jobs
        job = store.get(job_id)
        options = normalize_options({**(job.get("options") or {}), **body.model_dump(exclude_none=True)})
        store.start_cutout(job_id)
        store.set_options(job_id, options)
        cutout = await run_in_threadpool(_process_design, store, job_id)
        if cutout["status"] != CUTOUT_DONE:
            raise AppError("cutout_failed", cutout.get("error") or "Xóa nền thất bại.", 500)
        return store.get(job_id)

    def _extension_version(request: Request, version: str | None) -> str | None:
        """Version from the query (or body), else the X-Extension-Version header."""
        return (version or request.headers.get("x-extension-version") or "").strip() or None

    def _version_tuple(version: str | None) -> tuple[int, ...]:
        try:
            return tuple(int(p) for p in (version or "0").split("."))
        except ValueError:
            return (0,)

    @app.get("/api/extension/next-job", tags=["extension"])
    async def extension_next_job(
        request: Request,
        version: str | None = None,
        workerId: str | None = None,
        providers: str | None = None,
        profileInstanceId: str | None = None,
    ):
        """Polled by every ChatGPT tab of the extension's worker pool.

        ``{"job": null}`` when nothing is waiting; otherwise the oldest
        PENDING job, now PROCESSING for this ``workerId``, image inlined as
        base64. Builds older than 2.0 (no ``workerId``: single tab, Gemini)
        get nothing.
        """
        version = _extension_version(request, version)
        if not workerId or _version_tuple(version) < MIN_EXTENSION_VERSION:
            app.state.extension_legacy_seen = {
                "version": version or "≤1.1.0",
                "at": _now_iso(),
                "userAgent": request.headers.get("user-agent", ""),
            }
            return {"job": None, "outdated": True}
        if not WORKER_ID_RE.fullmatch(workerId):
            raise AppError("invalid_worker_id", "workerId không hợp lệ.", 400)
        store: DesignJobStore = request.app.state.design_jobs
        pid = profileInstanceId or workerId.rsplit("-", 1)[0]
        holder = _acquire_profile(pid)
        if holder:
            return {"job": None, "locked": True, "activeProfile": holder, "pending": _pending_count(store)}
        _advance_runs(store)  # the next run starts even with the page closed
        job = store.claim_next(workerId, extension_version=version)
        app.state.extension_workers[workerId] = {
            "version": version,
            "at": _now_iso(),
            "ts": time.time(),
            "jobId": job["jobId"] if job else None,
        }
        if job is None:
            return {"job": None, "pending": _pending_count(store)}
        logger.info(
            "design job claimed | job=%s | batch=%s #%s | worker=%s | attempt=%d",
            job["jobId"], job.get("batchId"), job.get("index"), workerId, job["attempts"],
        )
        return {"job": store.get(job["jobId"], include_base64=True), "pending": _pending_count(store)}

    @app.post("/api/extension/heartbeat", tags=["extension"])
    async def extension_heartbeat(request: Request, body: HeartbeatBody):
        """Every extension ≥ 2.0 (one per Chrome profile) reports in, also
        while paused, so the page can tell "paused" from "not installed"."""
        if not WORKER_ID_RE.fullmatch(body.profileId):
            raise AppError("invalid_profile_id", "profileId không hợp lệ.", 400)
        version = _extension_version(request, body.version)
        store: DesignJobStore = request.app.state.design_jobs
        store.recover_stale()
        pid = body.profileInstanceId or body.profileId
        holder = None
        if body.takeover and body.running:
            _take_profile(pid)
        elif body.running or body.busyTabs:
            holder = _acquire_profile(pid)
        else:
            _release_profile(pid)
        app.state.extension_profiles[body.profileId] = {
            "version": version,
            "running": body.running,
            "tabCount": body.tabCount,
            "busyTabs": body.busyTabs,
            "lockedBy": holder,
            "at": _now_iso(),
            "ts": time.time(),
        }
        counts = store.counts()
        store.recover_stale_qa()
        qa_counts = store.qa_counts()
        return {
            "qaPending": qa_counts["QA_PENDING"],
            "qaProcessing": qa_counts["QA_PROCESSING"],
            "ok": True,
            "supported": _version_tuple(version) >= MIN_EXTENSION_VERSION,
            "locked": bool(holder),
            "activeProfile": holder or (pid if body.running or body.busyTabs else _active_profile()),
            "pending": counts.get("PENDING", 0),
            "processing": counts.get("PROCESSING", 0),
        }

    @app.post("/api/extension/release-profile", tags=["extension"])
    async def extension_release_profile(request: Request, body: ReleaseProfileBody):
        """Extension reloaded / updated: the jobs its tabs held (design, QA)
        go back to the queue at once."""
        if not re.fullmatch(r"[A-Za-z0-9]{1,32}", body.profileInstanceId):
            raise AppError("invalid_profile", "profileInstanceId không hợp lệ.", 400)
        reason = body.reason or "Extension vừa reload"
        result = request.app.state.design_jobs.release_profile(body.profileInstanceId, reason)
        for worker in [w for w in app.state.extension_workers if w.startswith(f"{body.profileInstanceId}-")]:
            app.state.extension_workers.pop(worker, None)
        logger.info("profile released | profile=%s | %s", body.profileInstanceId, result)
        return result

    @app.get("/api/extension/status", tags=["extension"])
    async def extension_status(request: Request):
        """Extensions (profiles) and tabs seen recently, queue counts, and
        whether an old extension build (< 2.0) is still polling somewhere."""
        store: DesignJobStore = request.app.state.design_jobs
        store.recover_stale()
        legacy = app.state.extension_legacy_seen
        if legacy and (datetime.now(timezone.utc) - datetime.fromisoformat(legacy["at"].replace("Z", "+00:00"))).total_seconds() > 30:
            legacy = None
        cutoff = time.time() - 20
        profiles = [
            {"profileId": pid, **{k: v for k, v in info.items() if k != "ts"}}
            for pid, info in sorted(app.state.extension_profiles.items())
            if info["ts"] >= cutoff
        ]
        return {
            "profiles": profiles,
            "activeProfile": _active_profile(),
            "workers": _active_workers(),
            "queue": store.counts(),
            "qaQueue": store.qa_counts(),
            "qaWorkers": _active_workers(app.state.qa_workers),
            "legacy": legacy,
        }

    @app.post("/api/extension/submit-result", tags=["extension"])
    async def extension_submit_result(
        request: Request, body: SubmitResultBody, background: BackgroundTasks
    ):
        """Called by a ChatGPT tab when its job is done.

        ``image``: base64 or data URL of the result → COMPLETED, then
        background removal + post-processing run (see ``job.cutout``).
        ``error``: the tab gave up → back to the queue (≤ 2 times) or FAILED.
        """
        store: DesignJobStore = request.app.state.design_jobs
        if body.image:
            data = decode_image_base64(body.image, settings.max_upload_bytes)
            png = await run_in_threadpool(_normalize_result_png, data, settings)
            job = store.complete(body.jobId, png, body.workerId)
            background.add_task(run_in_threadpool, _process_design, store, body.jobId)
            logger.info(
                "design job completed | job=%s | worker=%s | bytes=%d", body.jobId, body.workerId, len(png)
            )
        elif body.error:
            job = store.fail(body.jobId, body.error, body.workerId)
            logger.warning(
                "design job error | job=%s | worker=%s | now=%s | error=%s",
                body.jobId, body.workerId, job["status"], body.error,
            )
        else:
            raise AppError("missing_result", "Cần gửi 'image' hoặc 'error'.", 400)
        return {"jobId": job["jobId"], "status": job["status"]}

    @app.post("/api/extension/release", tags=["extension"])
    async def extension_release(request: Request, body: ReleaseBody):
        """A tab hit ChatGPT's rate limit: the job goes back to the queue
        (not counted as a retry) and that tab pauses."""
        store: DesignJobStore = request.app.state.design_jobs
        job = store.release(body.jobId, body.workerId, body.reason or "ChatGPT giới hạn tốc độ")
        logger.warning("design job released | job=%s | worker=%s | reason=%s", body.jobId, body.workerId, body.reason)
        return {"jobId": job["jobId"], "status": job["status"]}

    def _design_ready(job: dict) -> bool:
        return job.get("status") == "COMPLETED" and (job.get("cutout") or {}).get("status") == CUTOUT_DONE

    def _design_path(job: dict) -> Path:
        return settings.output_dir / f"{job['cutout']['final']['id']}.png"

    # ---- Gemini QA queue (independent of the ChatGPT queue) ---------------
    def _design_on_gray(final_png: Path, max_side: int = 1600) -> bytes:
        """The transparent design composited on neutral grey #808080: white
        ink, black ink, leftover background and halos all stay visible."""
        with Image.open(final_png) as im:
            im = im.convert("RGBA")
            im.thumbnail((max_side, max_side), Image.LANCZOS)
            gray = Image.new("RGBA", im.size, (128, 128, 128, 255))
            gray.alpha_composite(im)
            buf = io.BytesIO()
            gray.convert("RGB").save(buf, "PNG", optimize=False)
            return buf.getvalue()

    @app.get("/api/extension/next-qa-job", tags=["extension"])
    async def extension_next_qa_job(
        request: Request,
        version: str | None = None,
        workerId: str | None = None,
        profileInstanceId: str | None = None,
    ):
        """Polled by the extension's Gemini QA tabs: the oldest design waiting
        for QA (atomic, never handed to two tabs) with the original mockup and
        the design rendered on grey, both base64."""
        version = _extension_version(request, version)
        if not workerId or _version_tuple(version) < (2, 3, 0):
            return {"job": None, "outdated": True}
        if not WORKER_ID_RE.fullmatch(workerId):
            raise AppError("invalid_worker_id", "workerId không hợp lệ.", 400)
        store: DesignJobStore = request.app.state.design_jobs
        holder = _acquire_profile(profileInstanceId or workerId.rsplit("-", 1)[0])
        if holder:
            return {"job": None, "locked": True, "activeProfile": holder, "qaPending": store.qa_counts()["QA_PENDING"]}
        job = store.claim_next_qa(workerId)
        app.state.qa_workers[workerId] = {
            "version": version, "at": _now_iso(), "ts": time.time(), "jobId": job["jobId"] if job else None,
        }
        if job is None:
            return {"job": None, "qaPending": store.qa_counts()["QA_PENDING"]}
        final_path = settings.output_dir / f"{job['qa']['finalId']}.png"
        try:
            mockup = store.image_path(job).read_bytes()
            design = await run_in_threadpool(_design_on_gray, final_path)
        except OSError:
            store.fail_qa(job["jobId"], workerId, "Không đọc được ảnh để chấm QA (file đã bị xoá?)")
            return {"job": None, "qaPending": store.qa_counts()["QA_PENDING"]}
        logger.info("qa job claimed | job=%s | worker=%s | attempt=%d", job["jobId"], workerId, job["qa"]["attempts"])
        return {
            "job": {
                "jobId": job["jobId"],
                "fileName": job["image"].get("filename"),
                "prompt": QA_PROMPT,
                "followupPrompt": QA_FOLLOWUP_PROMPT,
                "mockupBase64": base64.b64encode(mockup).decode("ascii"),
                "mockupMime": job["image"].get("mimeType") or "image/jpeg",
                "designOnGrayBase64": base64.b64encode(design).decode("ascii"),
                "designMime": "image/png",
            },
            "qaPending": store.qa_counts()["QA_PENDING"],
        }

    @app.post("/api/extension/qa-result", tags=["extension"])
    async def extension_qa_result(request: Request, body: QaResultBody):
        """A Gemini tab's verdict. Only a real numeric score is a grade; any
        other answer (no JSON, JSON without "score", timeout, rate limit...)
        is logged in full and graded again (QA_MAX_RETRIES), then QA_ERROR —
        never a PASS. Photos not passed are redone by the run loop."""
        store: DesignJobStore = request.app.state.design_jobs
        current = store.get(body.jobId)
        name = (current.get("image") or {}).get("filename") or "?"
        tries = (current.get("qa") or {}).get("attempts", 0)
        if body.rateLimited:
            job = store.release_qa(body.jobId, body.workerId, body.error or "Gemini giới hạn tốc độ")
            logger.warning("qa rate limited (not counted as a try) | job=%s | file=%s | worker=%s | %s",
                           body.jobId, name, body.workerId, body.error)
            return {"jobId": job["jobId"], "qa": job["qa"]["status"]}
        result = body.result
        if result is None and body.raw:
            result = extract_json_object(body.raw)
            if result is None:
                # Prose report even after the JSON follow-up: read score/verdict from the text.
                # The follow-up answer (after the marker) is the better source.
                parts = body.raw.split("\n\n=== FOLLOW-UP ANSWER ===\n\n")
                result = next((r for r in map(parse_text_verdict, reversed(parts)) if r), None)
                if result is None:
                    body.error = "Câu trả lời của Gemini không có điểm số (thiếu JSON có \"score\"): " + body.raw[:200]
                    logger.warning("qa answer has no score | job=%s | file=%s | worker=%s | try %s | raw answer:\n%s",
                                   body.jobId, name, body.workerId, tries, body.raw[:1500])
                else:
                    logger.warning("qa answer was prose, read as text | job=%s | file=%s | %s",
                                   body.jobId, name, body.raw[:200])
        if result is not None:
            try:
                job = store.complete_qa(body.jobId, body.workerId, result)
            except AppError as exc:
                if exc.code != "invalid_qa_result":
                    raise
                result = None
                body.error = f"Kết quả QA không hợp lệ ({exc.message}): {json.dumps(body.result)[:200]}"
                logger.warning("qa result rejected | job=%s | file=%s | %s", body.jobId, name, body.error)
        if result is not None:
            verdict = job["qa"]["result"]["verdict"]
            logger.info("qa done | job=%s | file=%s | worker=%s | try %s | score=%s | %s",
                        body.jobId, name, body.workerId, tries, job["qa"]["result"]["score"], verdict)
            # Not passed (<= 90): redone with the other unpassed photos once the whole run is graded.
            regenerated = body.jobId in _advance_runs(store)
            return {"jobId": body.jobId, "qa": "QA_DONE", "verdict": verdict, "regenerated": regenerated}
        if not body.error:
            raise AppError("missing_result", "Cần gửi 'result', 'raw' hoặc 'error'.", 400)
        job = store.fail_qa(body.jobId, body.workerId, body.error, retry=not body.fatal)
        qa = job["qa"]
        logger.warning("qa could not grade | job=%s | file=%s | worker=%s | try %s | retries %s/%s | now=%s | %s | %s",
                       body.jobId, name, body.workerId, tries, qa.get("retries", 0), QA_MAX_RETRIES, qa["status"],
                       qa.get("errorLabel"), body.error)
        if qa["status"] == "QA_ERROR":
            # No score: never a PASS. The page shows the reason ("Chấm lại").
            _advance_runs(store)
        return {"jobId": job["jobId"], "qa": job["qa"]["status"]}

    @app.post("/api/design-jobs/{job_id}/qa-retry", tags=["design-jobs"])
    async def qa_retry(request: Request, job_id: str):
        """"Chấm lại": the design goes back to the Gemini QA queue."""
        store: DesignJobStore = request.app.state.design_jobs
        job = store.get(job_id)
        if (job.get("cutout") or {}).get("status") != CUTOUT_DONE:
            raise AppError("job_not_completed", "Ảnh chưa tách nền xong, chưa chấm QA được.", 409)
        return store.retry_qa(job_id)

    if settings.frontend_dir.is_dir():
        assets = settings.frontend_dir / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/", include_in_schema=False)
        async def index() -> FileResponse:
            if not settings.index_file.is_file():
                raise AppError("frontend_missing", "Không tìm thấy frontend/index.html.", 500)
            return FileResponse(settings.index_file)

        @app.get("/favicon.ico", include_in_schema=False)
        async def favicon() -> FileResponse:
            icon = settings.frontend_dir / "favicon.ico"
            if not icon.is_file():
                raise AppError("not_found", "favicon.ico không tồn tại.", 404)
            return FileResponse(icon)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    _settings = get_settings()
    uvicorn.run(
        "pod_studio.main:app",
        host=_settings.host,
        port=_settings.port,
        reload=_settings.reload,
    )
