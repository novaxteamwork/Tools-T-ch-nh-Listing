"""POD Extractor AI — application entrypoint (Phases 1-2, Mode A post-processing, Mode B AI extraction)."""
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
import csv
import io
import json
import threading
import zipfile

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, Response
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
    FLOW_SCRAPE,
    PROVIDER,
    STATUS_SCRAPE,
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
from pod_studio.services.listings import (
    CATEGORIES as LISTING_CATEGORIES,
    COLORS as LISTING_COLORS,
    LISTING_AUTO,
    LISTING_CUSTOM,
    LISTING_SCRAPE,
    ListingStore,
    expand_choices,
    variant_label,
)
from pod_studio.services.chroma_cutout import pick_chroma_key, remove_chroma_background
from pod_studio.services.design_cutout import DEFAULT_TOLERANCE, remove_flat_background
from pod_studio.services.local_remover import LocalRemovalEngine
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
    autoRetryQaFail: bool = True  # Lượt chạy: redo photos QA did not pass (<= 90), up to 3 runs
    autoListingOnPass: bool = False
    flow: str = "studio"   # "auto" = Luồng 1 Auto-Listing, "studio" = Luồng 2, "scrape" = Tạo listing dựa trên Data cào


class ReleaseProfileBody(BaseModel):
    profileInstanceId: str
    reason: str | None = None


class BatchListingSettingsBody(BaseModel):
    autoListingOnPass: bool = False
    flow: str | None = None


class ListingCreateBody(BaseModel):
    """``kind="auto"`` (flow 1), ``kind="custom"`` with ``choices``: lists
    of ticked options per category (every combination becomes a variant), or
    ``kind="scrape"``: a listing made from the uploaded product photo only."""

    kind: str
    choices: dict | None = None


class ListingSeoBody(BaseModel):
    title: str | None = None
    tags: list[str] | None = None
    description: str | None = None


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
    text: str | None = None   # listing jobs: ChatGPT's SEO answer (JSON)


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


LISTING_MAX_TRANSPARENT_SHARE = 0.01


def _listing_image_problem(png: bytes) -> str | None:
    """A listing photo is a newly generated, opaque product mockup. A PNG with
    a transparent background is the uploaded design echoed back by ChatGPT's
    page (picked by mistake), never a mockup."""
    with Image.open(io.BytesIO(png)) as image:
        if "A" not in image.getbands():
            return None
        histogram = image.getchannel("A").histogram()
        share = sum(histogram[:250]) / max(1, image.width * image.height)
    if share > LISTING_MAX_TRANSPARENT_SHARE:
        return (f"ChatGPT trả về ảnh design nền trong suốt ({share:.0%} trong suốt) thay vì ảnh mockup sản phẩm "
                "— tạo lại")
    return None


# Downloads are sent exactly as they are: no type sniffing, no proxy re-encoding (PNG → JPG).
_NO_CONVERT = {"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store, no-transform"}


def _same_photo_problem(png: bytes, source: Path) -> str | None:
    """Data cào: ChatGPT's page sometimes shows the uploaded product photo
    again; that is not a new listing photo."""
    def tiny(image: Image.Image) -> list[int]:
        return np.asarray(image.convert("L").resize((24, 24), Image.BILINEAR), dtype=np.int16).ravel().tolist()
    try:
        with Image.open(io.BytesIO(png)) as a, Image.open(source) as b:
            ra, rb = a.width / a.height, b.width / b.height
            if abs(ra - rb) > 0.02:
                return None
            diff = sum(abs(x - y) for x, y in zip(tiny(a), tiny(b))) / (24 * 24)
    except Exception:  # never reject a result over the check itself
        return None
    if diff < 6:
        return "ChatGPT trả về lại đúng ảnh sản phẩm đã upload thay vì ảnh listing mới — tạo lại"
    return None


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
        description="Tool tạo Listing bằng AI (ChatGPT): tách Design hàng loạt qua ChatGPT, QA bằng Gemini, Auto-Listing / Custom Studio.",
        lifespan=lifespan,
    )

    app.state.settings = settings
    app.state.local_engine = LocalRemovalEngine(settings)
    app.state.post_processor = PostProcessor(settings)
    app.state.design_jobs = DesignJobStore(settings)
    app.state.listings = ListingStore(settings.storage_dir / "listings", settings.output_dir)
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
        # Design jobs + listing jobs: both are done by the ChatGPT tabs.
        return store.counts().get("PENDING", 0) + app.state.listings.pending_count()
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
            # Files of the earlier processing of this job are replaced.
            for old in (previous.get("job_id"), (previous.get("final") or {}).get("id")):
                if old and JOB_ID_RE.fullmatch(old):
                    (settings.output_dir / f"{old}.png").unlink(missing_ok=True)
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
        listings: ListingStore = app.state.listings
        listings.recover_stale()
        for job in jobs:
            # Luồng 1 never stops: catches designs that finished QA by any path.
            if batch.get("autoListingOnPass") and _auto_listing_due(job, batch) and not listings.auto_for(job["jobId"]):
                try:
                    _auto_listing(store, job, batch)
                except Exception:
                    logger.exception("auto listing failed | design=%s", job["jobId"])
            job["listings"] = listings.for_design(job["jobId"])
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
        pass (<= 90) back to ChatGPT, up to 3 runs. A photo a listing was
        already made from (by hand) stays as it is."""
        listings: ListingStore = app.state.listings
        try:
            redone = store.advance_runs(keep=lambda job: bool(listings.for_design(job["jobId"])))
        except Exception:  # never break polling / QA over the run loop
            logger.exception("advance runs failed")
            return []
        if redone:
            logger.info("next run | %d photo(s) back to ChatGPT: %s", len(redone), ", ".join(redone))
        _start_phase2(store)
        return redone

    def _start_phase2(store: DesignJobStore) -> None:
        """Pha 2: a batch whose Pha 1 just ended gets its listings queued, all
        at once (works with the page closed: called from the extension polls)."""
        for batch in store.phase2_batches():
            queued = 0
            if batch.get("autoListingOnPass"):
                for job in store.batch_jobs(batch["batchId"]):
                    try:
                        queued += 1 if _auto_listing(store, job, batch) else 0
                    except Exception:
                        logger.exception("auto listing failed | design=%s", job["jobId"])
            store.mark_listings_queued(batch["batchId"])
            logger.info("phase 2 | batch=%s | runs %s/%s done | %d listing(s) queued",
                        batch["batchId"], batch.get("run"), batch.get("maxRuns"), queued)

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
        batch = store.create_batch(body.total, body.options, body.autoRetryQaFail, body.autoListingOnPass, body.flow)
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
            elif job["status"] == STATUS_SCRAPE:  # Data cào: a failed listing goes back to the queue
                item = request.app.state.listings.scrape_for(job["jobId"])
                if item and item["status"] == "FAILED":
                    request.app.state.listings.rerun(item["listingId"])
                    retried += 1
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
                    final = job["cutout"]["final"]
                    stem = _safe_stem(job["image"].get("filename") or f"design-{job['index'] + 1:03d}")
                    name, n = f"{stem}.png", 2
                    while name.lower() in used:
                        name, n = f"{stem} ({n}).png", n + 1
                    used.add(name.lower())
                    archive.write(settings.output_dir / f"{final['id']}.png", name)

        await run_in_threadpool(_build)
        return FileResponse(
            zip_path,
            media_type="application/zip",
            filename=f"pod-designs-{batch_id[:8]}-{'dat-chuan-' if only == 'passed' else ''}{len(ready)}-png.zip",
            background=StarletteBackgroundTask(zip_path.unlink, missing_ok=True),
        )

    # ---- Photoshop export: chosen designs as true 32-bit transparent PNGs ----
    def _photoshop_png(job: dict) -> bytes:
        """The finished design as PNG 32-bit RGBA with its real alpha channel,
        full resolution, lossless, 300 DPI embedded (pHYs) for Photoshop.
        Never a filled background: a design whose edge is still solid is cut
        out again first."""
        with Image.open(_design_path(job)) as im:
            im.load()
            rgba = im.convert("RGBA")
        if _solid_border(rgba):
            rgba = _cut_out_again(job, rgba)
        rgba = _bleed_hidden_colour(rgba)
        buf = io.BytesIO()
        rgba.save(buf, "PNG", dpi=(300, 300), compress_level=6)  # PNG is lossless at every level
        return buf.getvalue()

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

    def _bleed_hidden_colour(rgba: Image.Image) -> Image.Image:
        """Fully transparent pixels keep alpha 0 but take the colour of the
        nearest visible pixel (instead of the leftover chroma magenta), so no
        app shows a pink / black halo when it scales the design. Visible
        pixels are not touched."""
        import cv2

        arr = np.array(rgba)
        hidden = arr[..., 3] == 0
        if not hidden.any() or hidden.all():
            return rgba
        _, labels = cv2.distanceTransformWithLabels(hidden.astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros((int(labels.max()) + 1, 3), dtype=np.uint8)
        lut[labels[~hidden]] = arr[~hidden][:, :3]
        arr[hidden, :3] = lut[labels[hidden]]
        return Image.fromarray(arr, "RGBA")

    def _photoshop_name(job: dict) -> str:
        stem = _safe_stem(job["image"].get("filename") or f"design-{job.get('index', 0) + 1:03d}")
        return f"{stem}_design_transparent.png"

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

    @app.get("/api/design-jobs/photoshop-zip", tags=["design-jobs"])
    async def photoshop_zip(request: Request, ids: str):
        """"Tải Design đã chọn (.ZIP)": only the chosen designs (``ids``: job ids,
        comma separated), each ``<tên ảnh gốc>_design_transparent.png``."""
        store: DesignJobStore = request.app.state.design_jobs
        jobs = _photoshop_jobs(store, ids)
        zip_path = settings.temp_dir / f"photoshop-{uuid.uuid4().hex[:12]}.zip"

        def _build() -> None:
            used: set[str] = set()
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:  # PNGs are compressed already
                for job in sorted(jobs, key=lambda j: (j.get("batchId") or "", j.get("index", 0))):
                    base = _photoshop_name(job)[: -len(".png")]
                    name, n = f"{base}.png", 2
                    while name.lower() in used:  # same photo name twice: never overwritten when unzipped
                        name, n = f"{base} ({n}).png", n + 1
                    used.add(name.lower())
                    archive.writestr(name, _photoshop_png(job))

        await run_in_threadpool(_build)
        return FileResponse(zip_path, media_type="application/zip", filename=f"designs-photoshop-{len(jobs)}-png.zip",
                            headers=_NO_CONVERT, background=StarletteBackgroundTask(zip_path.unlink, missing_ok=True))

    @app.get("/api/design-jobs/{job_id}/photoshop-png", tags=["design-jobs"])
    async def photoshop_png(request: Request, job_id: str):
        """"Tải PNG Photoshop": one design, PNG 32-bit RGBA, 300 DPI."""
        store: DesignJobStore = request.app.state.design_jobs
        job = store.get(job_id)
        if not _design_ready(job):
            raise AppError("design_not_ready", "Design chưa tách nền xong.", 409)
        data = await run_in_threadpool(_photoshop_png, job)
        name = _photoshop_name(job)
        ascii_name = name.encode("ascii", "replace").decode().replace("?", "_").replace('"', "_")
        return Response(data, media_type="image/png", headers={
            **_NO_CONVERT, "Content-Disposition": f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(name)}"})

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
        listing_only = bool(batch and batch.get("flow") == FLOW_SCRAPE)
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
            if method == "chroma" and not listing_only:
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
                listing_only=listing_only,
            )
            if listing_only:  # Tạo listing dựa trên Data cào: straight to the listing queue
                request.app.state.listings.create(job, LISTING_SCRAPE)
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
            # No design waiting: a listing job (never before a design job).
            listings: ListingStore = request.app.state.listings
            listings.recover_stale()
            item = listings.claim_next(workerId)
            if item is not None:
                app.state.extension_workers[workerId]["jobId"] = item["listingId"]
                try:
                    payload = await run_in_threadpool(_listing_payload, store, item)
                except Exception as exc:  # design files gone
                    if item["phase"] == "seo":
                        listings.complete_seo(item["listingId"], None, workerId, error=str(exc))
                    else:
                        listings.fail(item["listingId"], f"Không đọc được ảnh Design / mockup: {exc}", workerId)
                    return {"job": None, "pending": _pending_count(store)}
                logger.info("listing job claimed | listing=%s | %s/%s | design=%s | worker=%s",
                            item["listingId"], item["kind"], item["phase"], item["designJobId"], workerId)
                return {"job": payload, "pending": _pending_count(store)}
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
            "pending": counts.get("PENDING", 0) + request.app.state.listings.pending_count(),
            "processing": counts.get("PROCESSING", 0),
        }

    @app.post("/api/extension/release-profile", tags=["extension"])
    async def extension_release_profile(request: Request, body: ReleaseProfileBody):
        """Extension reloaded / updated: the jobs its tabs held (design,
        listing, QA) go back to the queue at once."""
        if not re.fullmatch(r"[A-Za-z0-9]{1,32}", body.profileInstanceId):
            raise AppError("invalid_profile", "profileInstanceId không hợp lệ.", 400)
        reason = body.reason or "Extension vừa reload"
        result = request.app.state.design_jobs.release_profile(body.profileInstanceId, reason)
        result["listingsReleased"] = request.app.state.listings.release_profile(body.profileInstanceId, reason)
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
        listings: ListingStore = request.app.state.listings
        if listings.has(body.jobId):
            if listings.seo_busy(body.jobId) and not body.image:
                item = listings.complete_seo(body.jobId, body.text, body.workerId, error=body.error)
                logger.info("listing seo | listing=%s | worker=%s | seo=%s", body.jobId, body.workerId, item["seoStatus"])
                return {"jobId": body.jobId, "status": item["status"], "seoStatus": item["seoStatus"]}
            if body.image:
                data = decode_image_base64(body.image, settings.max_upload_bytes)
                png = await run_in_threadpool(_normalize_result_png, data, settings)
                with Image.open(io.BytesIO(png)) as probe:
                    size = probe.size
                problem = await run_in_threadpool(_listing_image_problem, png)
                current = listings.raw(body.jobId)
                if not problem and current["kind"] == LISTING_SCRAPE:
                    source = store.image_path(store.get(current["designJobId"]))
                    problem = await run_in_threadpool(_same_photo_problem, png, source)
                if problem:
                    current = listings.raw(body.jobId)
                    item = listings.fail(body.jobId, problem, body.workerId) if current["status"] == "PROCESSING" \
                        else listings.get(body.jobId)
                    logger.warning("listing image rejected | listing=%s | worker=%s | now=%s | %s",
                                   body.jobId, body.workerId, item["status"], problem)
                    return {"jobId": body.jobId, "status": item["status"], "rejected": problem}
                item = listings.complete(body.jobId, png, size, body.workerId, body.text)
                logger.info("listing job completed | listing=%s | worker=%s | seo=%s",
                            body.jobId, body.workerId, item["seoFound"])
            elif body.error:
                item = listings.fail(body.jobId, body.error, body.workerId)
                logger.warning("listing job error | listing=%s | now=%s | %s", body.jobId, item["status"], body.error)
            else:
                raise AppError("missing_result", "Cần gửi 'image' hoặc 'error'.", 400)
            return {"jobId": body.jobId, "status": item["status"]}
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
        if request.app.state.listings.has(body.jobId):
            item = request.app.state.listings.release(body.jobId, body.workerId, body.reason or "ChatGPT giới hạn tốc độ")
            return {"jobId": body.jobId, "status": item["status"]}
        job = store.release(body.jobId, body.workerId, body.reason or "ChatGPT giới hạn tốc độ")
        logger.warning("design job released | job=%s | worker=%s | reason=%s", body.jobId, body.workerId, body.reason)
        return {"jobId": job["jobId"], "status": job["status"]}

    # ---- Listings: product photos + SEO under each design (2 flows) ------------
    def _design_ready(job: dict) -> bool:
        return job.get("status") == "COMPLETED" and (job.get("cutout") or {}).get("status") == CUTOUT_DONE

    def _has_product(job: dict) -> bool:
        """Something to download: a finished design, or a Data cào photo with a listing image."""
        if _design_ready(job):
            return True
        listings: ListingStore = app.state.listings
        return job.get("status") == STATUS_SCRAPE and any(i.get("result") for i in listings.for_design(job["jobId"]))

    def _design_path(job: dict) -> Path:
        return settings.output_dir / f"{job['cutout']['final']['id']}.png"

    def _qa_passed(job: dict) -> bool:
        qa = job.get("qa") or {}
        return qa.get("status") == "QA_DONE" and (qa.get("result") or {}).get("verdict") == "PASS"

    def _png_for_chatgpt(path: Path, max_side: int = 1600) -> tuple[bytes, int, int]:
        """The transparent design, at most 1600 px (ChatGPT's upload limit is
        far above; a smaller file uploads faster)."""
        with Image.open(path) as im:
            im = im.convert("RGBA")
            im.thumbnail((max_side, max_side), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "PNG")
            return buf.getvalue(), im.width, im.height

    def _listing_payload(store: DesignJobStore, item: dict) -> dict:
        """Job for a ChatGPT tab: Image 1 = design PNG (+ Image 2 = the
        original mockup for Auto-Clone), the image prompt and the SEO prompt.
        SEO phase: the listing photo + the SEO prompt, text answer only."""
        job = store.get(item["designJobId"])
        label = f"{job['image'].get('filename') or 'design'} — {variant_label(item.get('variant'))}"
        if item.get("phase") == "seo":
            listings: ListingStore = app.state.listings
            with Image.open(listings.image_path(item)) as im:
                im = im.convert("RGB")
                im.thumbnail((1024, 1024), Image.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=88)
                w, h = im.size
            photo = {"base64": base64.b64encode(buf.getvalue()).decode(), "mimeType": "image/jpeg",
                     "filename": "listing_photo.jpg", "width": w, "height": h}
            return {"jobId": item["listingId"], "kind": "LISTING_SEO", "designJobId": item["designJobId"],
                    "prompt": listings.seo_prompt_for(item), "seoPrompt": None, "image": photo, "images": [photo],
                    "fileName": f"{label} (SEO)"}
        if item["kind"] == LISTING_SCRAPE:
            # Data cào: the product photo is the only input (no design, no QA).
            photo = store.image_path(job)
            with Image.open(photo) as im:
                pw, ph = im.size
            ext = "png" if photo.suffix.lower() == ".png" else "jpg"
            image = {"base64": base64.b64encode(photo.read_bytes()).decode(),
                     "mimeType": "image/png" if ext == "png" else "image/jpeg",
                     "filename": f"anh_san_pham.{ext}", "width": pw, "height": ph}
            return {"jobId": item["listingId"], "kind": item["kind"], "designJobId": item["designJobId"],
                    "prompt": item["prompt"], "seoPrompt": item["seoPrompt"], "image": image, "images": [image],
                    "fileName": f"{job['image'].get('filename') or 'ảnh'} — Data cào"}
        if not _design_ready(job):
            raise AppError("design_not_ready", "Design chưa tách nền xong.", 409)
        design, w, h = _png_for_chatgpt(_design_path(job))
        images = [{"base64": base64.b64encode(design).decode(), "mimeType": "image/png",
                   "filename": "1_design.png", "width": w, "height": h}]
        if item["kind"] == LISTING_AUTO:
            mockup = store.image_path(job)
            with Image.open(mockup) as im:
                mw, mh = im.size
            ext = "png" if mockup.suffix.lower() == ".png" else "jpg"
            images.append({"base64": base64.b64encode(mockup.read_bytes()).decode(),
                           "mimeType": "image/png" if ext == "png" else "image/jpeg",
                           "filename": f"2_mockup_goc.{ext}", "width": mw, "height": mh})
        return {
            "jobId": item["listingId"],
            "kind": item["kind"],
            "designJobId": item["designJobId"],
            "prompt": item["prompt"],
            "seoPrompt": item["seoPrompt"],
            "image": images[0],
            "images": images,
            "fileName": label,
        }

    def _phase1_over(batch: dict) -> bool:
        """Pha 1 (every photo extracted + graded, unpassed ones redone, up to
        3 runs) is over for the batch. Batches made before runs: no phase 1."""
        return not batch.get("maxRuns") or bool(batch.get("runsDone"))

    def _auto_listing_due(job: dict, batch: dict | None = None) -> bool:
        """Luồng 1 makes the listing by itself only in Pha 2 — once the whole
        batch's Pha 1 is over — and only for a real QA PASS (> 90). A photo
        still not passed after 3 runs, or that QA could not grade, waits for
        "Vẫn tạo Listing" (or "Chấm lại")."""
        if batch is not None and not _phase1_over(batch):
            return False
        qa = job.get("qa") or {}
        return qa.get("status") == "QA_DONE" and (qa.get("result") or {}).get("verdict") == "PASS"

    def _auto_listing(store: DesignJobStore, job: dict, batch: dict | None = None) -> dict | None:
        """Auto-Clone listing for a design of a Luồng 1 batch (once per design)."""
        listings: ListingStore = app.state.listings
        if not job.get("batchId") or not _design_ready(job):
            return None
        batch = batch or store.get_batch(job["batchId"])
        if not _auto_listing_due(job, batch) or listings.auto_for(job["jobId"]):
            return None
        if not batch.get("autoListingOnPass"):
            return None
        logger.info("auto listing queued | design=%s", job["jobId"])
        return listings.create(job, LISTING_AUTO)

    @app.get("/api/listing-options", tags=["listings"])
    async def listing_options():
        """The variant options of flow 2 (labels as shown, colours with hex)."""
        return {
            **{key: list(options) for key, options in LISTING_CATEGORIES.items()},
            "colorHex": LISTING_COLORS,
        }

    @app.post("/api/design-jobs/{job_id}/listings", status_code=201, tags=["listings"])
    async def create_listings(request: Request, job_id: str, body: ListingCreateBody):
        store: DesignJobStore = request.app.state.design_jobs
        listings: ListingStore = request.app.state.listings
        job = store.get(job_id)
        if body.kind == "scrape" or job["status"] == STATUS_SCRAPE:
            # Data cào: no design needed; "Tạo lại" makes a new version of the same listing.
            existing = listings.scrape_for(job_id)
            created = [listings.rerun(existing["listingId"]) if existing else listings.create(job, LISTING_SCRAPE)]
            return {"created": created, "listings": listings.for_design(job_id)}
        if not _design_ready(job):
            raise AppError("design_not_ready", "Design chưa tách nền xong — chưa tạo được listing.", 409)
        if body.kind == "auto":
            existing = listings.auto_for(job_id)
            created = [listings.rerun(existing["listingId"]) if existing else listings.create(job, LISTING_AUTO)]
        elif body.kind == "custom":
            created = [listings.create(job, LISTING_CUSTOM, v) for v in expand_choices(body.choices or {})]
        else:
            raise AppError("invalid_kind", "kind phải là 'auto' hoặc 'custom'.", 400)
        return {"created": created, "listings": listings.for_design(job_id)}

    @app.post("/api/batches/{batch_id}/listings", status_code=201, tags=["listings"])
    async def create_batch_listings(request: Request, batch_id: str, body: ListingCreateBody):
        """"Áp dụng cấu hình này cho tất cả Design đạt PASS": the same
        variants for every design of the batch that QA scored PASS."""
        if not JOB_ID_RE.fullmatch(batch_id):
            raise AppError("invalid_batch_id", "batchId không hợp lệ.", 400)
        store: DesignJobStore = request.app.state.design_jobs
        listings: ListingStore = request.app.state.listings
        designs = [j for j in store.batch_jobs(batch_id) if _design_ready(j) and _qa_passed(j)]
        if not designs:
            raise AppError("nothing_to_do", "Chưa có Design nào được QA chấm Đạt (PASS) trong lô này.", 404)
        variants = expand_choices(body.choices or {}) if body.kind == "custom" else [None]
        count = 0
        for job in designs:
            for variant in variants:
                if variant is None:
                    if listings.auto_for(job["jobId"]):
                        continue
                    listings.create(job, LISTING_AUTO)
                else:
                    listings.create(job, LISTING_CUSTOM, variant)
                count += 1
        return {"designs": len(designs), "created": count}

    @app.post("/api/batches/{batch_id}/listing-settings", tags=["listings"])
    async def batch_listing_settings(request: Request, batch_id: str, body: BatchListingSettingsBody):
        """Switch "Tự động chạy Luồng 1 khi QA đạt PASS"; turning it on also
        queues flow 1 for the designs that already passed."""
        store: DesignJobStore = request.app.state.design_jobs
        batch = store.set_batch_listing_settings(batch_id, body.autoListingOnPass, body.flow)
        queued = 0
        if batch["autoListingOnPass"]:
            for job in store.batch_jobs(batch_id):
                if _auto_listing(store, job):
                    queued += 1
        return {"batch": batch, "queued": queued}

    @app.post("/api/listings/{listing_id}/rerun", tags=["listings"])
    async def rerun_listing(request: Request, listing_id: str):
        return request.app.state.listings.rerun(listing_id)

    @app.post("/api/listings/{listing_id}/seo", tags=["listings"])
    async def rewrite_listing_seo(request: Request, listing_id: str):
        """"✨ Viết lại SEO": ChatGPT looks at the listing photo again."""
        return request.app.state.listings.rewrite_seo(listing_id)

    @app.patch("/api/listings/{listing_id}", tags=["listings"])
    async def edit_listing_seo(request: Request, listing_id: str, body: ListingSeoBody):
        return request.app.state.listings.update_seo(listing_id, body.model_dump())

    @app.delete("/api/listings/{listing_id}", tags=["listings"])
    async def delete_listing(request: Request, listing_id: str):
        request.app.state.listings.delete(listing_id)
        return {"deleted": listing_id}

    def _listing_file_stem(job: dict, item: dict, n: int) -> str:
        stem = _safe_stem(job["image"].get("filename") or "design")
        if item["kind"] == LISTING_AUTO:
            return f"{stem}_Listing_Auto"
        if item["kind"] == LISTING_SCRAPE:
            return f"{stem}_Listing_Data"
        label = re.sub(r"[^A-Za-z0-9]+", "-", variant_label(item.get("variant"))
                       .replace("Dễ thương", "De-thuong").replace("Áo treo", "Ao-treo").replace("Nền gạch", "Nen-gach")
                       .replace("Trải thảm", "Trai-tham").replace("Áo gấp", "Ao-gap").replace("Người mẫu mặc", "Nguoi-mau")).strip("-")
        return f"{stem}_Variant_{n:02d}_{label}"[:150]

    @app.get("/api/listings/{listing_id}/image", tags=["listings"])
    async def listing_image(request: Request, listing_id: str, format: str = "png", download: bool = False,
                            v: str | None = None):
        listings: ListingStore = request.app.state.listings
        item = listings.raw(listing_id)
        path = listings.image_path(item)
        if not path or not path.is_file():
            raise AppError("image_not_found", "Listing này chưa có ảnh.", 404)
        name = _safe_stem(item.get("fileName") or "listing") + (
            "_Listing_Auto" if item["kind"] == LISTING_AUTO else "_Listing_Data" if item["kind"] == LISTING_SCRAPE
            else "_" + re.sub(r"[^A-Za-z0-9]+", "-", variant_label(item.get("variant"))).strip("-"))
        if format == "jpg":
            def _jpg() -> bytes:
                with Image.open(path) as im:
                    buf = io.BytesIO()
                    im.convert("RGB").save(buf, "JPEG", quality=92)
                    return buf.getvalue()
            data = await run_in_threadpool(_jpg)
            headers = {"Content-Disposition": f'attachment; filename="{name}.jpg"'} if download else {}
            return Response(data, media_type="image/jpeg", headers=headers)
        return FileResponse(path, media_type="image/png", filename=f"{name}.png" if download else None)

    def _product_files(store: DesignJobStore, job: dict, prefix: str = "") -> tuple[list[tuple[Path, str]], list[list[str]]]:
        """Design_300DPI.png (Data cào: the product photo) + flow-1 image + every
        flow-2 image, and the CSV rows."""
        listings: ListingStore = app.state.listings
        stem = _safe_stem(job["image"].get("filename") or "design")
        if _design_ready(job):
            files = [(_design_path(job), f"{prefix}{stem}_Design_300DPI.png")]
        else:
            source = store.image_path(job)
            files = [(source, f"{prefix}{stem}_Anh_mau{source.suffix.lower()}")]
        rows = []
        n = 0
        for item in listings.for_design(job["jobId"]):
            path = listings.image_path(item)
            if item["kind"] == LISTING_CUSTOM:
                n += 1
            if not path or not path.is_file():
                continue
            name = f"{prefix}{_listing_file_stem(job, item, n)}.png"
            files.append((path, name))
            seo = item.get("seo") or {}
            flow = {LISTING_AUTO: "Auto-Clone", LISTING_SCRAPE: "Data cào"}.get(item["kind"], "Custom")
            rows.append([stem, name.split("/")[-1], flow,
                         variant_label(item.get("variant")), seo.get("title", ""), ", ".join(seo.get("tags") or []),
                         seo.get("description", "")])
        return files, rows

    def _csv_bytes(rows: list[list[str]]) -> bytes:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["product", "file", "flow", "variant", "title", "tags", "description"])
        writer.writerows(rows)
        return ("\ufeff" + buf.getvalue()).encode("utf-8")  # BOM: Excel opens it as UTF-8

    @app.get("/api/design-jobs/{job_id}/product-zip", tags=["listings"])
    async def product_zip(request: Request, job_id: str):
        """"Tải trọn bộ Sản phẩm này": design 300 DPI + all listing images +
        listing_info.csv (titles, tags, descriptions as edited)."""
        store: DesignJobStore = request.app.state.design_jobs
        job = store.get(job_id)
        if not _has_product(job):
            raise AppError("design_not_ready", "Design chưa tách nền xong.", 409)
        files, rows = _product_files(store, job)
        zip_path = settings.temp_dir / f"product-{job_id[:8]}-{uuid.uuid4().hex[:8]}.zip"

        def _build() -> None:
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for path, name in files:
                    archive.write(path, name)
                archive.writestr("listing_info.csv", _csv_bytes(rows))

        await run_in_threadpool(_build)
        stem = _safe_stem(job["image"].get("filename") or "design")
        return FileResponse(zip_path, media_type="application/zip", filename=f"{stem}-san-pham.zip",
                            background=StarletteBackgroundTask(zip_path.unlink, missing_ok=True))

    @app.get("/api/batches/{batch_id}/full-zip", tags=["listings"])
    async def batch_full_zip(request: Request, batch_id: str):
        """"Tải toàn bộ Lô": one folder per design (design + listings) and
        one listing_info.csv for the whole batch."""
        if not JOB_ID_RE.fullmatch(batch_id):
            raise AppError("invalid_batch_id", "batchId không hợp lệ.", 400)
        store: DesignJobStore = request.app.state.design_jobs
        jobs = [j for j in store.batch_jobs(batch_id) if _has_product(j)]
        if not jobs:
            raise AppError("nothing_to_download", "Chưa có Design / Listing nào hoàn tất trong lô này.", 404)
        zip_path = settings.temp_dir / f"batch-full-{batch_id[:8]}-{uuid.uuid4().hex[:8]}.zip"

        def _build() -> None:
            all_rows = []
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for job in sorted(jobs, key=lambda j: j.get("index", 0)):
                    folder = f"{job.get('index', 0) + 1:03d}_{_safe_stem(job['image'].get('filename') or 'design')}/"
                    files, rows = _product_files(store, job, folder)
                    for path, name in files:
                        archive.write(path, name)
                    all_rows += rows
                archive.writestr("listing_info.csv", _csv_bytes(all_rows))

        await run_in_threadpool(_build)
        return FileResponse(zip_path, media_type="application/zip", filename=f"pod-lo-{batch_id[:8]}-tron-bo.zip",
                            background=StarletteBackgroundTask(zip_path.unlink, missing_ok=True))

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
            # Not passed (<= 90): redone with the other unpassed photos once the whole run is graded;
            # listings come in Pha 2, after the batch's last run (see _start_phase2).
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
            # No score: no listing and no PASS. The page shows the reason (Chấm lại / Vẫn tạo Listing).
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
