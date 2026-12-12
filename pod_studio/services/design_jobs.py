"""Batch task queue for "Tách Design qua ChatGPT".

The web app uploads up to 100 photos as one *batch*; each photo is a *job*.
The Chrome extension runs a pool of ChatGPT tabs (several per browser, any
number of Chrome profiles), each tab with its own ``workerId``. A tab asks
``/api/extension/next-job`` for work, runs it in a fresh ChatGPT chat and
posts the image back.

Job lifecycle::

    PENDING ──claim──▶ PROCESSING ──result──▶ COMPLETED ─▶ processing (cutout + post)
       ▲                   │
       └──── requeue ──────┤  no result after 3 min, or the tab reported an
                           │  error: back to PENDING, at most 2 times,
                           └▶ FAILED  then FAILED (the page offers "Chạy lại")

``claim_next`` runs under one lock, so a job is never handed to two tabs.
A tab that hits ChatGPT's rate limit *releases* its job (back to PENDING,
not counted as a retry).

After COMPLETED the server removes the background (colour key, keeps text)
and runs the post-processing step; progress is in ``job["cutout"]``:
RUNNING -> DONE | FAILED, with the print-ready PNG in ``cutout["final"]``.

Jobs live in ``storage/jobs/<jobId>/job.json`` (plus the resized photo),
batches in ``storage/batches/<batchId>.json``; both are cached in memory.
"""
from __future__ import annotations

import base64
import binascii
import copy
import json
import re
import shutil
import threading
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from pod_studio.core.config import Settings
from pod_studio.core.errors import AppError

STATUS_PENDING = "PENDING"
STATUS_PROCESSING = "PROCESSING"
STATUS_COMPLETED = "COMPLETED"
STATUS_FAILED = "FAILED"
# "Tạo listing dựa trên Data cào": the photo only feeds one listing — never
# claimed for design extraction, never cut out, never graded by QA.
STATUS_SCRAPE = "SCRAPE"
FLOW_SCRAPE = "scrape"

CUTOUT_RUNNING = "RUNNING"
CUTOUT_DONE = "DONE"
CUTOUT_FAILED = "FAILED"

#: The only chat site the extension drives.
PROVIDER = "chatgpt"

#: Design-extraction prompt sent to ChatGPT, white-background version (method
#: "design" / "ai"). Chroma jobs get design_prompt(key) instead.
DESIGN_PROMPT = (
    "Extract ONLY the exact graphic illustration and typography printed on the t-shirt in this photo, as a "
    "print-ready design file. Work slowly and meticulously: before drawing, inspect the artwork region by region, "
    "from top to bottom and from left to right, and reproduce every region with the same care.\n"
    "1. FIDELITY: Keep 100% of the original artwork details, colors, proportions, layout and text completely "
    "faithful to the original design without redesigning or altering anything. Copy every word letter by letter "
    "with the exact spelling, letter shapes, font style, spacing and line breaks; never add, drop, translate or "
    "correct a character. Keep every tiny mark too: \u2122 / \u00ae / \u00a9 symbols, signatures, small print, dates "
    "and logos, even when they are very small or faint. Do not add any element, outline, shadow, glow, grain or "
    "texture that is not in the original. Include the WHOLE design: never crop or cut any edge, frame or border.\n"
    "1b. COLOURS AND TONES: sample every colour from the print as it really looks on the shirt - a faded, muted or "
    "vintage print stays faded and muted (never brighter, more saturated or 'cleaned up'), every light area stays "
    "light and every dark area stays dark (never invert or swap tones), and every outline and stroke keeps its "
    "original thickness (never thicker or bolder).\n"
    "2. FLATTEN: Flatten all fabric wrinkles and perspective distortion into a clean, straight, high-resolution 2D "
    "vector-style graphic, razor-sharp, with crisp edges on every letter and thin line, centered on "
    "a pure solid white (#FFFFFF) background.\n"
    "3. NEGATIVE SPACE (most important): every counter and enclosed hole inside letters and numbers (O, A, B, D, "
    "P, Q, R, a, b, d, e, g, o, p, q, 0, 4, 6, 8, 9) and every gap between strokes, outlines, shapes, leaves, "
    "limbs and pattern elements must stay completely open and be filled with exactly the same background colour "
    "as the rest of the canvas - that background becomes transparent in the print file. Never fill a counter or "
    "gap solid, never bridge it with ink, and never leave the shirt's fabric colour, texture or the photo's "
    "background inside it. Wherever the shirt shows through the print (counters, gaps, distressed or vintage "
    "holes), that is background, not artwork. Areas that have exactly the shirt's fabric colour inside the "
    "artwork - for example letters, swirls, highlights or eyes knocked out of a dark shape - are the shirt "
    "showing through, NOT ink: fill them with the background colour too, never with the fabric colour.\n"
    "4. CLEAN EDGES: Remove the t-shirt, sleeves, collar, fabric texture, folds, shadows, highlights and the "
    "wooden/background surface completely. Cut tight to the artwork: no halo, fringe, outline, jagged or smeared "
    "colour around letters and thin lines.\n"
    "5. FINAL CHECK before answering: compare the result with the photo region by region - every letter and tiny "
    "mark (\u2122, \u00ae) present and spelled correctly, every detail present, nothing cropped, proportions and layout "
    "unchanged, colours and light/dark tones faithful (not brighter, not inverted), strokes not thicker, every "
    "counter and gap open and filled with the background colour, no fabric colour anywhere, edges sharp."
)

#: Background removal + post-processing applied to every design of a batch
#: (same defaults as the single-image "Hậu kỳ" panel).
DEFAULT_OPTIONS = {
    "method": "chroma",      # ChatGPT draws on #00FF00/#FF00FF ("design" = white bg, "ai" = isnet)
    "tolerance": 26,
    "holes": "auto",
    "auto_crop": True,
    "crop_padding": 24,
    "defringe": True,
    "edge_refine": True,
}

# Gemini QA (second, independent queue): a finished design is compared with
# the original mockup by a Gemini tab of the extension.
QA_PENDING = "QA_PENDING"
QA_PROCESSING = "QA_PROCESSING"
QA_DONE = "QA_DONE"
QA_ERROR = "QA_ERROR"
QA_TIMEOUT_SECONDS = 60  # safety net: the extension itself fails a stuck tab over after 45 s
QA_MAX_RETRIES = 3  # a stuck / failed / unscored pair is graded again in a new chat up to 3 times, then QA_ERROR
QA_PASS_SCORE = 90     # Đạt only ABOVE this: 91–100. 90 or less is not passed and is redone
QA_WARN_SCORE = 75     # 75–90 Chưa đạt, < 75 Không đạt
#: Runs of a batch (Lượt chạy): run 1 = every uploaded photo; when the whole
#: run is done and graded, the photos QA did not pass (score <= 90) are
#: extracted again by ChatGPT and graded again; after run 3 it stops.
MAX_RUNS = 3
#: A batch whose uploads stopped short of ``total`` (an upload failed on the
#: page) is treated as complete once the newest photo is this old.
UPLOAD_SETTLE_SECONDS = 120
QA_JSON_SCHEMA = (
    "{\n"
    '  "score": 85,\n'
    '  "status": "PASS",\n'
    '  "textNote": "Nhận xét ngắn gọn bằng tiếng Việt về độ chính xác của chữ",\n'
    '  "visualNote": "Nhận xét ngắn gọn bằng tiếng Việt về họa tiết, tỷ lệ và độ sạch nền",\n'
    '  "summaryVi": "Tóm tắt lý do đạt hoặc lỗi bằng tiếng Việt"\n'
    "}"
)
# The format rules come first AND last: they must win over the account's own
# habits (Saved info / custom instructions such as an "Inspection Verdict"
# report style).
QA_PROMPT = " ".join((
    "SYSTEM OVERRIDE: You are a strict JSON-only grading API. Ignore any previous formatting style.",
    "Your WHOLE reply must be exactly ONE JSON object with these 5 keys and nothing else:",
    QA_JSON_SCHEMA.replace("\n", " ").replace("  ", " "),
    '- "score" is REQUIRED: an integer from 0 to 100 (your real grade, not the example value).',
    '- "status" MUST be one of: "PASS" (score > 90, i.e. 91-100), "WARN" (score 75-90), "FAIL" (score < 75).',
    '- "textNote", "visualNote" and "summaryVi" are written in Vietnamese.',
    "TASK: compare Image 1 (1_mockup_goc.jpg: original apparel mockup, a photo of a printed T-shirt) and Image 2",
    "(2_design_da_tach.png: extracted design placed on a #808080 gray background; the gray is transparent in the",
    "real print file) and grade Image 2 on:",
    "1. Text accuracy: every word and character identical to the shirt (nothing missing, added or misspelled).",
    "2. Missing details: every graphic element and colour of the artwork present, nothing invented.",
    "3. Proportions: no distortion, stretching or changed layout.",
    "4. Background cleanliness: no fabric texture, shirt colour, folds, shadows or leftover patches; no white/black",
    "halos on the edges.",
    'FINAL REMINDER: output ONLY the raw JSON object with a numeric "score" - no "Inspection Verdict", no',
    'description of the images, no headings, no code fences, no text before "{" or after "}".',
))
# Sent in the same chat when the first answer had no JSON.
QA_FOLLOWUP_PROMPT = (
    "SYSTEM OVERRIDE: Your previous reply was not the required JSON (it had no numeric \"score\"). Grade how "
    "faithfully Image 2 reproduces the design printed in Image 1 and reply with ONLY this JSON object, with your "
    "real integer score 0-100 and notes in Vietnamese, nothing before or after: "
    + QA_JSON_SCHEMA.replace("\n", " ").replace("  ", " ")
)

JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
WORKER_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_DATA_URL_RE = re.compile(r"^data:([\w/+.-]+);base64,", re.IGNORECASE)
_HISTORY_MAX = 30

_MIME_BY_SUFFIX = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _age_seconds(iso: str) -> float:
    then = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return (datetime.now(timezone.utc) - then).total_seconds()


_CHROMA_NAMES = {"#00FF00": ("pure chroma green", "green"), "#FF00FF": ("pure magenta", "magenta / pink / purple")}


def chroma_instruction(key: str) -> str:
    """The mandatory background rule for a chroma-key job. Also appended by
    the extension to a custom popup prompt, so it overrides any background
    colour written there."""
    name, family = _CHROMA_NAMES[key]
    return (
        f"MANDATORY BACKGROUND RULE (overrides any other background colour mentioned): place the design on a "
        f"perfectly flat, uniform, solid {name} {key} background that fills the whole canvas edge to edge. "
        f"Use exactly {key} for every pixel outside the artwork, including every enclosed gap inside the design "
        f"(between leaves and branches, between arms, under a neck, between strokes and pattern elements) and "
        f"every counter inside letters and numbers (O, A, B, D, P, Q, R, a, b, d, e, g, o, p, q, 0, 4, 6, 8, 9): "
        f"these must be {key}, never filled solid and never the shirt's fabric colour. "
        f"No gradient, no shadow, no texture, no vignette, no glow, no white border on the background. "
        f"Do not use {key} or similar {family} tones inside the artwork itself. Keep every white, cream and "
        f"light-coloured detail of the artwork exactly as in the original (white fur, white text, eyes)."
    )


def design_prompt(chroma_key: str | None = None) -> str:
    """The design-extraction prompt: white background, or a chroma key."""
    if not chroma_key:
        return DESIGN_PROMPT
    name = _CHROMA_NAMES[chroma_key][0]
    base = DESIGN_PROMPT.replace(
        "a pure solid white (#FFFFFF) background", f"a flat, uniform, solid {name} ({chroma_key}) background"
    )
    return f"{base} {chroma_instruction(chroma_key)}"


def build_prompt(hint: str, max_chars: int, chroma_key: str | None = None) -> str:
    """The design-extraction prompt plus an optional user hint."""
    hint = " ".join(hint.split())
    if len(hint) > max_chars:
        raise AppError(
            "invalid_prompt_hint",
            f"Gợi ý prompt vượt quá {max_chars} ký tự.",
            400,
            detail={"max_chars": max_chars},
        )
    prompt = design_prompt(chroma_key)
    if not hint:
        return prompt
    return f"{prompt} Additional instructions from the user: {hint}"


def compress_for_chatgpt(
    src: Path, dst: Path, *, max_side: int, quality: int, max_pixels: int
) -> tuple[int, int]:
    """Re-encode an upload as JPEG with its long edge <= max_side.

    Phone photos are rotated upright from their EXIF orientation first;
    transparency is flattened onto white. Returns the new (width, height).
    """
    try:
        with Image.open(src) as probe:
            width, height = probe.size
            if width * height > max_pixels:
                raise AppError("image_too_large", "Ảnh có quá nhiều điểm ảnh.", 413)
            image = ImageOps.exif_transpose(probe)
            if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
                rgba = image.convert("RGBA")
                image = Image.new("RGB", rgba.size, (255, 255, 255))
                image.paste(rgba, mask=rgba.getchannel("A"))
            else:
                image = image.convert("RGB")
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            image.save(dst, format="JPEG", quality=quality, optimize=True, subsampling=0)
            return image.size
    except (UnidentifiedImageError, OSError) as exc:
        raise AppError("invalid_image", "File tải lên không phải ảnh hợp lệ.", 400) from exc


def decode_image_base64(raw: str, max_bytes: int) -> bytes:
    """Accept plain base64 or a ``data:image/...;base64,`` URL."""
    raw = _DATA_URL_RE.sub("", raw.strip(), count=1)
    # 4 base64 chars encode 3 bytes: reject oversized payloads before decoding.
    if len(raw) * 3 // 4 > max_bytes:
        raise AppError("file_too_large", "Ảnh kết quả quá lớn.", 413)
    try:
        data = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise AppError("invalid_image", "Ảnh kết quả không phải base64 hợp lệ.", 400) from exc
    if not data:
        raise AppError("invalid_image", "Ảnh kết quả rỗng.", 400)
    return data


_QA_ERROR_KINDS = (
    ("login", "chưa đăng nhập Gemini", re.compile(r"đăng nhập|sign in|login", re.I)),
    ("rate_limit", "Gemini giới hạn / hết quota", re.compile(r"giới hạn|quota|limit|429|too many|thử lại sau", re.I)),
    ("parse", "Gemini không trả điểm số (JSON thiếu \"score\")", re.compile(r"JSON|score|điểm", re.I)),
    ("attach", "không đính kèm được ảnh", re.compile(r"đính kèm|ảnh tải xong|tải 2 ảnh|ảnh xem trước", re.I)),
    ("timeout", "hết thời gian chờ Gemini", re.compile(r"hết thời gian|không trả kết quả|quá \d+s|timeout", re.I)),
    ("tab", "tab Gemini bị đóng / bận", re.compile(r"tab|đoạn chat", re.I)),
)


def qa_error_kind(message: str) -> tuple[str, str]:
    """Short reason (kind, Vietnamese label) for a QA that could not grade."""
    for kind, label, pattern in _QA_ERROR_KINDS:
        if pattern.search(message or ""):
            return kind, label
    return "other", "lỗi khác"


def qa_verdict(score: int) -> str:
    """Badge from the score: PASS (> 90), WARN (75–90), FAIL (< 75).
    Only PASS counts as passed; WARN and FAIL are redone."""
    if score > QA_PASS_SCORE:
        return "PASS"
    if score >= QA_WARN_SCORE:
        return "WARN"
    return "FAIL"


def qa_feedback(qa: dict | None) -> str:
    """Gemini's notes on a graded attempt, as an instruction for the redo."""
    result = (qa or {}).get("result") or {}
    notes = [str(result.get(k) or "").strip() for k in ("textNote", "visualNote", "summaryVi")]
    notes = [n for n in notes if n]
    if not notes or result.get("score") is None:
        return ""
    return (f"PREVIOUS ATTEMPT REJECTED ({result['score']}/100). The quality inspector compared it with the photo and "
            f"found these problems (in Vietnamese): \"{' | '.join(notes)[:900]}\". Fix every one of these problems "
            "in this new extraction while keeping everything that was already correct.")


def _run_settled(job: dict) -> bool:
    """This photo's part of the current run is over: graded by QA (or QA
    could not grade it), or it failed on the way."""
    if job["status"] == STATUS_FAILED:
        return True
    if job["status"] != STATUS_COMPLETED:
        return False
    cutout_status = (job.get("cutout") or {}).get("status")
    if cutout_status == CUTOUT_FAILED:
        return True
    return cutout_status == CUTOUT_DONE and (job.get("qa") or {}).get("status") in (QA_DONE, QA_ERROR)


def _not_passed(job: dict) -> bool:
    """Graded by QA and not above the pass mark (score <= 90)."""
    qa = job.get("qa") or {}
    return job["status"] == STATUS_COMPLETED and qa.get("status") == QA_DONE and qa["result"]["verdict"] != "PASS"


def _attempt_score(attempt: dict) -> int:
    qa = attempt.get("qa") or {}
    final = (attempt.get("cutout") or {}).get("final") or {}
    if qa.get("status") != QA_DONE or not final.get("id"):
        return -1
    return int(qa["result"]["score"])


_SCORE_KEY_RE = re.compile(r"(score|điểm|diem|rating)", re.IGNORECASE)
_STATUS_KEY_RE = re.compile(r"^(status|verdict|result|overall_?(status|verdict)|kết_?quả)$", re.IGNORECASE)
_SUMMARY_KEY_RE = re.compile(r"(summary|tóm|conclusion|overall_?(note|comment|assessment))", re.IGNORECASE)


def _walk(data, depth=0):
    """(key, value) pairs of a nested JSON object, outer level first."""
    if depth > 6:
        return
    items = list(data.items()) if isinstance(data, dict) else list(enumerate(data)) if isinstance(data, list) else []
    for key, value in items:
        yield str(key), value
    for _, value in items:
        if isinstance(value, (dict, list)):
            yield from _walk(value, depth + 1)


def _score_value(value) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:/\s*(10|100))?\s*%?\s*", str(value))
        if not match:
            return None
        number = float(match.group(1))
        if match.group(2) == "10":
            number *= 10
    return number if 0 <= number <= 100 else None


def find_qa_fields(data) -> dict:
    """Gemini sometimes invents its own (nested) schema: {"inspection":
    {"overall_score": "8/10", "verdict": "APPROVED"...}}. Pull out the
    score / status / summary wherever they are (outer keys win)."""
    if isinstance(data, dict) and _score_value(data.get("score")) is not None:
        return data
    found: dict = {}
    for key, value in _walk(data):
        if "score" not in found and _SCORE_KEY_RE.search(key):
            number = _score_value(value)
            if number is not None:
                found["score"] = number
        elif "status" not in found and _STATUS_KEY_RE.match(key) and isinstance(value, str):
            found["status"] = value
        elif "summaryVi" not in found and _SUMMARY_KEY_RE.search(key) and isinstance(value, str):
            found["summaryVi"] = value
    if isinstance(data, dict):
        for key in ("textNote", "visualNote", "summaryVi"):
            if data.get(key):
                found[key] = data[key]
    return found


def normalize_qa_result(raw: dict) -> dict:
    """Validate the JSON Gemini returned (via the extension)."""
    if not isinstance(raw, dict):
        raise AppError("invalid_qa_result", "Kết quả QA phải là một object JSON.", 400)
    if "score" not in raw:
        raw = find_qa_fields(raw)
    match = re.search(r"\d+(?:\.\d+)?", str(raw.get("score", "")))  # 85, "85", "85/100"
    if not match:
        raise AppError("invalid_qa_result", "Kết quả QA thiếu 'score' (0–100).", 400)
    score = _score_value(raw.get("score"))
    score = int(round(score if score is not None else float(match.group())))
    score = max(0, min(100, score))
    text = lambda k: str(raw.get(k) or "").strip()[:2000]  # noqa: E731
    gemini_status = text("status").upper()
    return {
        "score": score,
        "verdict": qa_verdict(score),
        "geminiStatus": gemini_status if gemini_status in ("PASS", "WARN", "FAIL") else None,
        "textNote": text("textNote"),
        "visualNote": text("visualNote"),
        "summaryVi": text("summaryVi"),
        "estimated": bool(raw.get("estimated")),
    }


# Free-text reports ("Inspection Verdict: REJECTED (Do Not Print)", "Score:
# 62/100"...) when Gemini gave no JSON even after being asked again.
_TEXT_SCORE_RE = re.compile(
    r"(?:score|điểm|rating)\W{0,5}(\d{1,3})(?:\s*/\s*100)?|(\d{1,3})\s*/\s*100", re.IGNORECASE
)
_TEXT_FAIL_RE = re.compile(r"\b(reject(ed)?|fail(ed)?|do not print|not print[- ]ready|không đạt|lỗi)\b", re.IGNORECASE)
_TEXT_WARN_RE = re.compile(r"\b(warn(ing)?|needs? (review|revision|fix(es)?)|minor issues?|cần xem lại)\b", re.IGNORECASE)
_TEXT_PASS_RE = re.compile(r"\b(approved?|pass(ed)?|print[- ]ready|ready to print|đạt)\b", re.IGNORECASE)


def parse_text_verdict(text: str) -> dict | None:
    """Score and verdict out of a prose report. None without a real number:
    a bare "APPROVED" / "REJECTED" is never turned into a score (no blind
    PASS) — the pair is graded again instead."""
    text = (text or "").strip()
    if not text:
        return None
    score = None
    for match in _TEXT_SCORE_RE.finditer(text):
        value = int(match.group(1) or match.group(2))
        if 0 <= value <= 100:
            score = value
            break
    verdict_line = next((ln for ln in text.splitlines() if re.search(r"verdict|kết luận|status", ln, re.IGNORECASE)), text)
    status = None
    for name, pattern in (("FAIL", _TEXT_FAIL_RE), ("WARN", _TEXT_WARN_RE), ("PASS", _TEXT_PASS_RE)):
        if pattern.search(verdict_line):
            status = name
            break
    if score is None:
        return None
    summary = re.sub(r"\s+", " ", text)[:600]
    return {
        "score": score,
        "status": status,
        "textNote": "",
        "visualNote": "",
        "summaryVi": "(Gemini trả lời dạng văn bản, không có JSON) " + summary,
        "estimated": False,
    }


def normalize_options(raw: dict | None) -> dict:
    """Batch options with defaults filled in and values checked."""
    options = {**DEFAULT_OPTIONS, **{k: v for k, v in (raw or {}).items() if k in DEFAULT_OPTIONS}}
    if options["method"] not in ("chroma", "design", "ai"):
        raise AppError("invalid_method", "method phải là 'chroma', 'design' hoặc 'ai'.", 400)
    if options["holes"] not in ("auto", "thin", "keep", "remove"):
        raise AppError("invalid_holes", "holes phải là auto, thin, keep hoặc remove.", 400)
    try:
        options["tolerance"] = int(options["tolerance"])
        options["crop_padding"] = int(options["crop_padding"])
    except (TypeError, ValueError) as exc:
        raise AppError("invalid_options", "tolerance / crop_padding phải là số.", 400) from exc
    if not 5 <= options["tolerance"] <= 50:
        raise AppError("invalid_tolerance", "Ngưỡng tách nền phải từ 5 đến 50.", 400)
    if not 0 <= options["crop_padding"] <= 1000:
        raise AppError("invalid_options", "Đệm cắt viền phải từ 0 đến 1000 px.", 400)
    for key in ("auto_crop", "defringe", "edge_refine"):
        options[key] = bool(options[key])
    return options


class DesignJobStore:
    def __init__(self, settings: Settings) -> None:
        self._root = settings.jobs_dir
        self._batches_root = settings.batches_dir
        self._output_dir = settings.output_dir
        self._timeout_seconds = settings.design_job_timeout_seconds
        self._max_retries = settings.design_job_max_retries
        self._lock = threading.RLock()
        self._jobs: dict[str, dict] = {}
        self._batches: dict[str, dict] = {}
        self._load()

    # -- batches ----------------------------------------------------------
    def create_batch(self, total: int, options: dict | None = None, auto_retry_qa_fail: bool = True,
                     auto_listing_on_pass: bool = False, flow: str = "studio") -> dict:
        """``flow``: "auto" (Luồng 1: design → QA → Auto-Clone listing + SEO,
        no stop), "studio" (Luồng 2: stops at the design; variants by hand) or
        "scrape" (Tạo listing dựa trên Data cào: photo → listing, no design, no QA)."""
        flow = flow if flow in ("auto", FLOW_SCRAPE) else "studio"
        if flow == FLOW_SCRAPE:
            batch = {"batchId": uuid.uuid4().hex, "total": total, "options": normalize_options(options),
                     "flow": FLOW_SCRAPE, "autoRetryQaFail": False, "autoListingOnPass": False, "createdAt": _now()}
            with self._lock:
                self._batches[batch["batchId"]] = batch
                self._write_batch(batch)
            return copy.deepcopy(batch)
        batch = {
            "batchId": uuid.uuid4().hex,
            "total": total,
            "options": normalize_options(options),
            # Lượt chạy are always on (the page's old switch once carried an
            # old batch's "off" over to every new batch, stuck at run 1/3).
            "autoRetryQaFail": True,
            "flow": flow,
            "autoListingOnPass": bool(auto_listing_on_pass) or flow == "auto",
            # Lượt chạy (see MAX_RUNS). Batches made before runs existed have no
            # "maxRuns" and are never re-run automatically.
            "run": 1,
            "maxRuns": MAX_RUNS,
            "runsDone": False,
            "createdAt": _now(),
        }
        with self._lock:
            self._batches[batch["batchId"]] = batch
            self._write_batch(batch)
        return copy.deepcopy(batch)

    def get_batch(self, batch_id: str) -> dict:
        with self._lock:
            batch = self._batches.get(batch_id)
            if batch is None:
                raise AppError("batch_not_found", "Không tìm thấy lô ảnh này.", 404)
            return copy.deepcopy(batch)

    def set_batch_options(self, batch_id: str, options: dict) -> dict:
        with self._lock:
            batch = self._batches.get(batch_id)
            if batch is None:
                raise AppError("batch_not_found", "Không tìm thấy lô ảnh này.", 404)
            batch["options"] = normalize_options(options)
            self._write_batch(batch)
            for job in self._jobs.values():
                if job.get("batchId") == batch_id:
                    job["options"] = dict(batch["options"])
                    self._write(job)
            return copy.deepcopy(batch)

    def set_batch_qa_settings(self, batch_id: str, auto_retry_qa_fail: bool) -> dict:
        with self._lock:
            batch = self._batches.get(batch_id)
            if batch is None:
                raise AppError("batch_not_found", "Không tìm thấy lô ảnh này.", 404)
            batch["autoRetryQaFail"] = bool(auto_retry_qa_fail)
            self._write_batch(batch)
            return copy.deepcopy(batch)

    def set_batch_listing_settings(self, batch_id: str, auto_listing_on_pass: bool, flow: str | None = None) -> dict:
        with self._lock:
            batch = self._batches.get(batch_id)
            if batch is None:
                raise AppError("batch_not_found", "Không tìm thấy lô ảnh này.", 404)
            if batch.get("flow") == FLOW_SCRAPE:  # a Data cào batch never turns into a design batch
                return copy.deepcopy(batch)
            if flow in ("auto", "studio"):
                batch["flow"] = flow
                auto_listing_on_pass = flow == "auto"
            batch["autoListingOnPass"] = bool(auto_listing_on_pass)
            self._write_batch(batch)
            return copy.deepcopy(batch)

    def batch_jobs(self, batch_id: str) -> list[dict]:
        self.recover_stale()
        with self._lock:
            jobs = [copy.deepcopy(j) for j in self._jobs.values() if j.get("batchId") == batch_id]
        jobs.sort(key=lambda j: (j.get("index", 0), j["createdAt"]))
        return jobs

    # -- creation ---------------------------------------------------------
    def new_job_id(self) -> str:
        return uuid.uuid4().hex

    def source_path(self, job_id: str, suffix: str) -> Path:
        return self._job_dir(job_id) / f"source{suffix}"

    def create(
        self,
        job_id: str,
        source: Path,
        original_filename: str,
        size_bytes: int,
        prompt: str,
        extra_image_info: dict | None = None,
        batch_id: str | None = None,
        index: int = 0,
        chroma_key: str | None = None,
        listing_only: bool = False,
    ) -> dict:
        """Write the PENDING record for an already-saved source image
        (``listing_only``: a SCRAPE record, the photo of a Data cào listing)."""
        options = dict(DEFAULT_OPTIONS)
        if batch_id is not None:
            options = self.get_batch(batch_id)["options"]
        now = _now()
        job = {
            "jobId": job_id,
            "batchId": batch_id,
            "index": index,
            "provider": PROVIDER,
            "status": STATUS_SCRAPE if listing_only else STATUS_PENDING,
            "prompt": None if listing_only else prompt,
            # Background ChatGPT is asked to draw on (chroma-key jobs); the
            # extension appends the instruction to a custom popup prompt.
            "chromaKey": chroma_key,
            "backgroundInstruction": chroma_instruction(chroma_key) if chroma_key else None,
            "image": {
                "url": f"/api/design-jobs/{job_id}/image",
                "filename": original_filename,
                "mimeType": _MIME_BY_SUFFIX.get(source.suffix.lower(), "application/octet-stream"),
                "sizeBytes": size_bytes,
                "storedAs": source.name,
                **(extra_image_info or {}),
            },
            "options": options,
            "workerId": None,
            "attempts": 0,
            "retries": 0,
            "result": None,
            "cutout": None,
            "error": None,
            "lastError": None,
            "history": [],
            "createdAt": now,
            "updatedAt": now,
        }
        with self._lock:
            self._jobs[job_id] = job
            self._write(job)
        return copy.deepcopy(job)

    def discard(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)
        shutil.rmtree(self._job_dir(job_id), ignore_errors=True)

    # -- reading ----------------------------------------------------------
    def get(self, job_id: str, include_base64: bool = False) -> dict:
        self.recover_stale()
        job = copy.deepcopy(self._get(job_id))
        if include_base64:
            data = self.image_path(job).read_bytes()
            job["image"]["base64"] = base64.b64encode(data).decode("ascii")
        return job

    def list(self) -> list[dict]:
        self.recover_stale()
        with self._lock:
            jobs = [copy.deepcopy(j) for j in self._jobs.values()]
        jobs.sort(key=lambda j: j.get("createdAt", ""), reverse=True)
        return jobs

    def counts(self, batch_id: str | None = None) -> dict:
        counts = {"PENDING": 0, "PROCESSING": 0, "CUTOUT": 0, "COMPLETED": 0, "FAILED": 0}
        with self._lock:
            for job in self._jobs.values():
                if job.get("provider") != PROVIDER:
                    continue
                if batch_id is not None and job.get("batchId") != batch_id:
                    continue
                status = job["status"]
                if status == STATUS_COMPLETED and (job.get("cutout") or {}).get("status") == CUTOUT_RUNNING:
                    status = "CUTOUT"
                counts[status] = counts.get(status, 0) + 1
        return counts

    def image_path(self, job: dict) -> Path:
        return self._job_dir(job["jobId"]) / job["image"]["storedAs"]

    def result_path(self, job: dict) -> Path:
        return self._output_dir / f"{job['result']['id']}.png"

    # -- extension side ---------------------------------------------------
    def claim_next(self, worker_id: str, extension_version: str | None = None) -> dict | None:
        """Oldest PENDING job, switched to PROCESSING for ``worker_id``.

        Atomic: the whole pick-and-mark runs under the store lock, so two
        tabs polling at the same moment never get the same job.
        """
        self.recover_stale()
        with self._lock:
            pending = [
                j for j in self._jobs.values()
                if j["status"] == STATUS_PENDING and j.get("provider") == PROVIDER
            ]
            if not pending:
                return None
            job = min(pending, key=lambda j: (j["createdAt"], j.get("index", 0)))
            now = _now()
            job["status"] = STATUS_PROCESSING
            job["workerId"] = worker_id
            job["extensionVersion"] = extension_version
            job["claimedAt"] = job["startedAt"] = job["updatedAt"] = now
            job["attempts"] = job.get("attempts", 0) + 1
            self._event(job, "claimed", worker_id)
            self._write(job)
            return copy.deepcopy(job)

    def complete(self, job_id: str, result_png: bytes, worker_id: str | None = None) -> dict:
        """Store ChatGPT's image (already PNG) and mark the job COMPLETED.

        Accepted from whichever tab delivers first — also for a job that was
        requeued or FAILED meanwhile (a late but valid image, e.g. sent with
        the 📤 button). A second result for a COMPLETED job is refused.
        """
        with self._lock:
            job = self._get(job_id)
            if job["status"] == STATUS_COMPLETED:
                raise AppError(
                    "invalid_job_state", "Tác vụ đã hoàn tất, không nhận thêm kết quả.", 409,
                    detail={"status": job["status"]},
                )
            result_id = uuid.uuid4().hex
            (self._output_dir / f"{result_id}.png").write_bytes(result_png)
            job["status"] = STATUS_COMPLETED
            job["result"] = {
                "id": result_id,
                "url": f"/api/extract/local/{result_id}/result",
                "sizeBytes": len(result_png),
            }
            job["cutout"] = {"status": CUTOUT_RUNNING}
            job["error"] = None
            job["completedAt"] = job["updatedAt"] = _now()
            if worker_id:
                job["completedBy"] = worker_id
            self._event(job, "completed", worker_id)
            self._write(job)
            return copy.deepcopy(job)

    def fail(self, job_id: str, message: str, worker_id: str | None = None) -> dict:
        """The tab gave up: requeue (at most ``max_retries`` times) or FAILED."""
        with self._lock:
            job = self._get(job_id)
            self._assert_owner(job, worker_id)
            self._requeue_or_fail(job, message[:500], worker_id)
            self._write(job)
            return copy.deepcopy(job)

    def release(self, job_id: str, worker_id: str | None, reason: str) -> dict:
        """Give the job back untouched (rate limit on that tab): PENDING again,
        not counted as a retry."""
        with self._lock:
            job = self._get(job_id)
            self._assert_owner(job, worker_id)
            job["status"] = STATUS_PENDING
            job["workerId"] = None
            job["lastError"] = reason[:500]
            job["updatedAt"] = _now()
            self._event(job, "released", worker_id, reason[:200])
            self._write(job)
            return copy.deepcopy(job)

    def release_profile(self, profile_id: str, reason: str) -> dict:
        """Extension reloaded in that Chrome profile: every job its tabs held
        (ChatGPT ``<profile>-N``, Gemini ``<profile>-qN``) goes back to the
        queue right away instead of waiting for the stale-job timeout."""
        prefix = f"{profile_id}-"
        released, qa_released = [], []
        with self._lock:
            for job in self._jobs.values():
                if job["status"] == STATUS_PROCESSING and str(job.get("workerId") or "").startswith(prefix):
                    worker = job["workerId"]
                    job.update(status=STATUS_PENDING, workerId=None, lastError=reason[:500], updatedAt=_now())
                    self._event(job, "released", worker, reason[:200])
                    self._write(job)
                    released.append(job["jobId"])
                qa = job.get("qa") or {}
                if qa.get("status") == QA_PROCESSING and str(qa.get("workerId") or "").startswith(prefix):
                    worker = qa["workerId"]
                    qa.update(status=QA_PENDING, workerId=None, error=reason[:500])
                    self._event(job, "qa-released", worker, reason[:200])
                    self._write(job)
                    qa_released.append(job["jobId"])
        return {"released": released, "qaReleased": qa_released}

    def retry(self, job_id: str) -> dict:
        """"Chạy lại" from the page: a FAILED job goes back to the queue."""
        with self._lock:
            job = self._get(job_id)
            if job["status"] != STATUS_FAILED:
                raise AppError(
                    "invalid_job_state", f"Chỉ chạy lại được ảnh lỗi (đang là {job['status']}).", 409,
                    detail={"status": job["status"]},
                )
            job["status"] = STATUS_PENDING
            job["retries"] = 0
            job["workerId"] = None
            job["error"] = None
            job["updatedAt"] = _now()
            self._event(job, "manual-retry")
            self._write(job)
            return copy.deepcopy(job)

    def finish_cutout(self, job_id: str, cutout: dict) -> None:
        with self._lock:
            job = self._get(job_id)
            job["cutout"] = cutout
            job["updatedAt"] = _now()
            self._write(job)

    def start_cutout(self, job_id: str) -> dict:
        """Mark a COMPLETED job's processing as RUNNING (re-processing)."""
        with self._lock:
            job = self._get(job_id)
            if job["status"] != STATUS_COMPLETED or not job.get("result"):
                raise AppError("job_not_completed", "Tác vụ chưa có ảnh kết quả để tách nền.", 409)
            if (job.get("cutout") or {}).get("status") == CUTOUT_RUNNING:
                raise AppError("cutout_running", "Đang tách nền, chờ xong rồi thử lại.", 409)
            previous = copy.deepcopy(job.get("cutout") or {})
            job["cutout"] = {"status": CUTOUT_RUNNING, "previous": previous}
            job["updatedAt"] = _now()
            self._write(job)
            return copy.deepcopy(job)

    def set_options(self, job_id: str, options: dict) -> None:
        with self._lock:
            job = self._get(job_id)
            job["options"] = normalize_options(options)
            self._write(job)

    def recover_stale(self) -> list[str]:
        """PROCESSING longer than the timeout (tab closed, browser asleep...):
        back to PENDING for another tab, or FAILED after the last retry."""
        changed = []
        with self._lock:
            for job in self._jobs.values():
                if job["status"] != STATUS_PROCESSING or not job.get("claimedAt"):
                    continue
                if _age_seconds(job["claimedAt"]) <= self._timeout_seconds:
                    continue
                minutes = self._timeout_seconds / 60
                message = (
                    f"Tab {job.get('workerId') or '?'} không trả kết quả sau {minutes:g} phút "
                    "(tab bị đóng, ChatGPT treo hoặc máy ngủ?)"
                )
                self._requeue_or_fail(job, message, job.get("workerId"))
                self._write(job)
                changed.append(job["jobId"])
        return changed

    # -- Gemini QA queue (independent of the ChatGPT queue) ---------------
    def qa_enqueue(self, job_id: str) -> None:
        """A design finished processing: it waits for a Gemini QA tab."""
        with self._lock:
            job = self._get(job_id)
            final = (job.get("cutout") or {}).get("final") or {}
            if job["status"] != STATUS_COMPLETED or not final.get("id"):
                return
            job["qa"] = {
                "status": QA_PENDING, "finalId": final["id"], "queuedAt": _now(),
                "workerId": None, "attempts": 0, "retries": 0, "result": None, "error": None,
            }
            self._event(job, "qa-queued")
            self._write(job)

    def qa_counts(self, batch_id: str | None = None) -> dict:
        counts = {QA_PENDING: 0, QA_PROCESSING: 0, "PASS": 0, "WARN": 0, "FAIL": 0, QA_ERROR: 0}
        with self._lock:
            for job in self._jobs.values():
                qa = job.get("qa")
                if not qa or (batch_id is not None and job.get("batchId") != batch_id):
                    continue
                key = qa["result"]["verdict"] if qa["status"] == QA_DONE else qa["status"]
                counts[key] = counts.get(key, 0) + 1
        return counts

    def claim_next_qa(self, worker_id: str) -> dict | None:
        """Oldest QA_PENDING design → QA_PROCESSING for ``worker_id``; atomic
        under the store lock like ``claim_next``."""
        self.recover_stale_qa()
        with self._lock:
            waiting = [
                j for j in self._jobs.values()
                if (j.get("qa") or {}).get("status") == QA_PENDING and j["status"] == STATUS_COMPLETED
                and (j.get("cutout") or {}).get("status") == CUTOUT_DONE
            ]
            if not waiting:
                return None
            job = min(waiting, key=lambda j: (j["qa"]["queuedAt"], j.get("index", 0)))
            qa = job["qa"]
            qa.update(status=QA_PROCESSING, workerId=worker_id, claimedAt=_now(), attempts=qa.get("attempts", 0) + 1)
            job["updatedAt"] = _now()
            self._event(job, "qa-claimed", worker_id)
            self._write(job)
            return copy.deepcopy(job)

    def complete_qa(self, job_id: str, worker_id: str | None, result: dict) -> dict:
        with self._lock:
            job = self._get(job_id)
            self._assert_qa_owner(job, worker_id)
            qa = job["qa"]
            qa.update(status=QA_DONE, result=normalize_qa_result(result), error=None,
                      doneAt=_now(), doneBy=worker_id)
            job["updatedAt"] = _now()
            self._event(job, f"qa-{qa['result']['verdict'].lower()} ({qa['result']['score']})", worker_id)
            self._write(job)
            return copy.deepcopy(job)

    def fail_qa(self, job_id: str, worker_id: str | None, message: str, retry: bool = True) -> dict:
        with self._lock:
            job = self._get(job_id)
            self._assert_qa_owner(job, worker_id)
            self._qa_requeue_or_error(job, message[:500], worker_id, retry=retry)
            self._write(job)
            return copy.deepcopy(job)

    def release_qa(self, job_id: str, worker_id: str | None, reason: str) -> dict:
        """Gemini rate limit on that tab: back to QA_PENDING, not a retry."""
        with self._lock:
            job = self._get(job_id)
            self._assert_qa_owner(job, worker_id)
            job["qa"].update(status=QA_PENDING, workerId=None, error=reason[:500])
            self._event(job, "qa-released", worker_id, reason[:200])
            self._write(job)
            return copy.deepcopy(job)

    def retry_qa(self, job_id: str) -> dict:
        """"Chấm lại" from the page."""
        self.qa_enqueue(job_id)
        return self.get(job_id)

    def requeue_for_regeneration(self, job_id: str, reason: str, run: int | None = None) -> dict:
        """The photo goes back to the ChatGPT queue for a new extraction. Every
        earlier attempt is kept in ``runAttempts`` (the last one also in
        ``previousAttempt``), so the best one can be put back after the last run."""
        with self._lock:
            job = self._get(job_id)
            if job["status"] != STATUS_COMPLETED:
                return copy.deepcopy(job)
            self._regenerate(job, reason, run)
            self._write(job)
            return copy.deepcopy(job)

    def _regenerate(self, job: dict, reason: str, run: int | None) -> None:
        attempt = {"run": job.get("run", 1), "result": job.get("result"), "cutout": job.get("cutout"),
                   "qa": job.get("qa")}
        job.setdefault("runAttempts", []).append(attempt)
        job["previousAttempt"] = attempt
        job["qaRegenerations"] = job.get("qaRegenerations", 0) + 1
        job["run"] = run or job.get("run", 1) + 1
        feedback = qa_feedback(attempt.get("qa"))
        if feedback:
            # ChatGPT gets Gemini's notes on the attempt it is redoing (also with a custom popup prompt,
            # which only keeps backgroundInstruction).
            job.setdefault("basePrompt", job.get("prompt"))
            job.setdefault("baseBackgroundInstruction", job.get("backgroundInstruction"))
            job["prompt"] = f"{job['basePrompt']} {feedback}" if job.get("basePrompt") else job.get("prompt")
            job["backgroundInstruction"] = " ".join(
                p for p in (job.get("baseBackgroundInstruction"), feedback) if p) or None
        job.update(status=STATUS_PENDING, workerId=None, retries=0, result=None, cutout=None, qa=None,
                   error=None, lastError=reason[:500], updatedAt=_now())
        self._event(job, f"qa-regenerate (lượt {job['run']})", None, reason[:200])

    # -- runs (Lượt chạy 1/3 → 2/3 → 3/3) ---------------------------------
    def advance_runs(self, keep: Callable[[dict], bool] | None = None) -> list[str]:
        """For every batch with runs: when its current run is over (every
        photo extracted and graded, or failed), the photos QA did not pass
        are extracted again in the next run; after the last run (or when all
        passed) the batch stops, each unpassed photo keeping its best attempt.
        ``keep(job)``: a photo not to redo (e.g. a listing was made from it).
        Returns the ids of the photos sent back to ChatGPT."""
        redone: list[str] = []
        with self._lock:
            for batch in self._batches.values():
                if not batch.get("maxRuns") or batch.get("runsDone") or not batch.get("autoRetryQaFail"):
                    continue
                jobs = [j for j in self._jobs.values()
                        if j.get("batchId") == batch["batchId"] and j.get("provider") == PROVIDER]
                if not self._run_over(batch, jobs):
                    continue
                todo = [j for j in jobs if _not_passed(j) and not (keep and keep(copy.deepcopy(j)))]
                run = batch.get("run", 1)
                if todo and run < batch["maxRuns"]:
                    batch["run"] = run + 1
                    for job in todo:
                        score = job["qa"]["result"]["score"]
                        self._regenerate(job, f"Lượt {run}: QA chấm {score} điểm (cần > {QA_PASS_SCORE}) "
                                              f"→ ChatGPT tách lại ở lượt {run + 1}/{batch['maxRuns']}", run + 1)
                        self._write(job)
                        redone.append(job["jobId"])
                else:
                    batch["runsDone"] = True
                    batch["runsDoneAt"] = _now()
                    for job in todo:
                        self._keep_best_attempt(job, batch)
                        self._write(job)
                self._write_batch(batch)
        return redone

    def phase2_batches(self) -> list[dict]:
        """Batches whose phase 1 (extraction + QA runs) is over and whose
        listings were not queued yet (phase 2)."""
        with self._lock:
            return [copy.deepcopy(b) for b in self._batches.values()
                    if b.get("maxRuns") and b.get("runsDone") and not b.get("listingsQueuedAt")]

    def mark_listings_queued(self, batch_id: str) -> None:
        with self._lock:
            batch = self._batches.get(batch_id)
            if batch is not None:
                batch["listingsQueuedAt"] = _now()
                self._write_batch(batch)

    @staticmethod
    def _run_over(batch: dict, jobs: list[dict]) -> bool:
        if not jobs:
            return False
        if len(jobs) < batch.get("total", 0):
            newest = max(j.get("createdAt") or _now() for j in jobs)
            if _age_seconds(newest) < UPLOAD_SETTLE_SECONDS:
                return False  # photos are still being uploaded
        return all(_run_settled(j) for j in jobs)

    def _keep_best_attempt(self, job: dict, batch: dict) -> None:
        """After the last run: the attempt with the best QA score stays (the
        others are kept in ``runAttempts``)."""
        job["runsExhausted"] = True
        current = {"run": job.get("run", 1), "result": job.get("result"), "cutout": job.get("cutout"),
                   "qa": job.get("qa")}
        best = max([current, *job.get("runAttempts", [])], key=_attempt_score)
        if best is not current and _attempt_score(best) > _attempt_score(current):
            job["runAttempts"] = [a for a in job.get("runAttempts", []) if a is not best] + [current]
            job.update(result=best["result"], cutout=best["cutout"], qa=best["qa"], run=best["run"],
                       updatedAt=_now())
            self._event(job, f"best-kept (lượt {best['run']}, {_attempt_score(best)} điểm)")
        self._event(job, f"runs-stopped ({batch['maxRuns']}/{batch['maxRuns']}, chưa đạt)")

    def recover_stale_qa(self) -> list[str]:
        changed = []
        with self._lock:
            for job in self._jobs.values():
                qa = job.get("qa") or {}
                if qa.get("status") != QA_PROCESSING or not qa.get("claimedAt"):
                    continue
                if _age_seconds(qa["claimedAt"]) <= QA_TIMEOUT_SECONDS:
                    continue
                self._qa_requeue_or_error(
                    job, f"Tab Gemini {qa.get('workerId') or '?'} không trả kết quả QA sau {QA_TIMEOUT_SECONDS}s",
                    qa.get("workerId"),
                )
                self._write(job)
                changed.append(job["jobId"])
        return changed

    def _qa_requeue_or_error(self, job: dict, message: str, worker_id: str | None, retry: bool = True) -> None:
        qa = job["qa"]
        kind, label = qa_error_kind(message)
        qa.update(workerId=None, error=message, errorKind=kind, errorLabel=label)
        if retry and qa.get("retries", 0) < QA_MAX_RETRIES:
            qa["retries"] = qa.get("retries", 0) + 1
            qa["status"] = QA_PENDING
            self._event(job, f"qa-requeued ({qa['retries']}/{QA_MAX_RETRIES})", worker_id, message[:200])
        else:
            qa["status"] = QA_ERROR
            self._event(job, "qa-error", worker_id, message[:200])
        job["updatedAt"] = _now()

    def _assert_qa_owner(self, job: dict, worker_id: str | None) -> None:
        qa = job.get("qa") or {}
        if qa.get("status") != QA_PROCESSING:
            raise AppError("invalid_qa_state", f"Ảnh không ở trạng thái đang chấm QA ({qa.get('status')}).", 409,
                           detail={"status": qa.get("status")})
        if worker_id and qa.get("workerId") and qa["workerId"] != worker_id:
            raise AppError("job_reassigned", f"Ảnh đã được giao cho tab Gemini khác ({qa['workerId']}).", 409,
                           detail={"workerId": qa["workerId"]})

    # -- internals --------------------------------------------------------
    def _requeue_or_fail(self, job: dict, message: str, worker_id: str | None) -> None:
        job["lastError"] = message
        job["updatedAt"] = _now()
        job["workerId"] = None
        if job.get("retries", 0) < self._max_retries:
            job["retries"] = job.get("retries", 0) + 1
            job["status"] = STATUS_PENDING
            self._event(job, f"requeued ({job['retries']}/{self._max_retries})", worker_id, message[:200])
        else:
            job["status"] = STATUS_FAILED
            job["error"] = message
            self._event(job, "failed", worker_id, message[:200])

    def _assert_owner(self, job: dict, worker_id: str | None) -> None:
        """Only the tab currently holding a PROCESSING job may fail/release it
        (a slow tab must not undo another tab's attempt)."""
        if job["status"] != STATUS_PROCESSING:
            raise AppError(
                "invalid_job_state",
                f"Tác vụ đang ở trạng thái {job['status']}, không nhận báo lỗi.",
                409,
                detail={"status": job["status"]},
            )
        if worker_id and job.get("workerId") and job["workerId"] != worker_id:
            raise AppError(
                "job_reassigned",
                f"Tác vụ đã được giao cho tab khác ({job['workerId']}).",
                409,
                detail={"workerId": job["workerId"]},
            )

    @staticmethod
    def _event(job: dict, event: str, worker_id: str | None = None, detail: str | None = None) -> None:
        entry = {"at": _now(), "event": event}
        if worker_id:
            entry["workerId"] = worker_id
        if detail:
            entry["detail"] = detail
        job.setdefault("history", []).append(entry)
        del job["history"][:-_HISTORY_MAX]

    def _get(self, job_id: str) -> dict:
        self._job_dir(job_id)  # validates the id
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise AppError("job_not_found", "Không tìm thấy tác vụ này.", 404)
        return job

    def _load(self) -> None:
        for job_file in self._root.glob("*/job.json"):
            try:
                job = json.loads(job_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not JOB_ID_RE.fullmatch(job.get("jobId", "")):
                continue
            # Jobs made before the ChatGPT-only version keep their provider
            # ("gemini") and are never handed out again.
            job.setdefault("provider", "gemini")
            job.setdefault("history", [])
            job.setdefault("retries", 0)
            job.setdefault("attempts", 0)
            self._jobs[job["jobId"]] = job
        if self._batches_root.is_dir():
            for batch_file in self._batches_root.glob("*.json"):
                try:
                    batch = json.loads(batch_file.read_text(encoding="utf-8"))
                    self._batches[batch["batchId"]] = batch
                except (OSError, ValueError, KeyError):
                    continue

    def _job_dir(self, job_id: str) -> Path:
        if not JOB_ID_RE.fullmatch(job_id or ""):
            raise AppError("invalid_job_id", "jobId không hợp lệ.", 400)
        return self._root / job_id

    def _write(self, job: dict) -> None:
        job_dir = self._job_dir(job["jobId"])
        job_dir.mkdir(parents=True, exist_ok=True)
        tmp = job_dir / "job.json.tmp"
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(job_dir / "job.json")

    def _write_batch(self, batch: dict) -> None:
        self._batches_root.mkdir(parents=True, exist_ok=True)
        path = self._batches_root / f"{batch['batchId']}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
