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
import logging
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from pod_studio.core.config import Settings
from pod_studio.core.errors import AppError
from pod_studio.core.print_providers import print_spec
from pod_studio.core import qa_policy
from pod_studio.core.prompt_modes import DEFAULT_PROMPT_MODE, PromptMode, prompt_mode
from pod_studio.services import qa_checks
from pod_studio.services.shared_lessons import SharedLessons

#: Uploaded, waiting for the user to choose the print provider / area and
#: press "Tách design": never handed to the extension in this state.
STATUS_DRAFT = "DRAFT"
STATUS_PENDING = "PENDING"
STATUS_PROCESSING = "PROCESSING"
STATUS_COMPLETED = "COMPLETED"
STATUS_FAILED = "FAILED"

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
    "1c. LINE STYLE: every line, border, frame and ornament keeps its original style and colour - a thin grey "
    "line stays a single thin grey line; never redraw it as a white or cream band with black outlines, never add "
    "an outline, a sticker border or a drop shadow to a line or a letter that does not have one. A double line or "
    "a hollow outline stays hollow: the space between its strokes is background colour, never filled or shaded.\n"
    "1d. CLEAN SURFACES: flat colour areas are smooth, clean, solid fills like a vector print file. Do not add "
    "grain, noise, speckles, scratches, paper or fabric texture. Keep wear / distress only where the original "
    "clearly has worn-out patches, as clean holes of background colour (never as dark specks or a grey haze).\n"
    "2. FLATTEN: Flatten all fabric wrinkles and perspective distortion into a clean, straight, high-resolution 2D "
    "vector-style graphic, razor-sharp, with crisp edges on every letter and thin line, centered with an empty "
    "margin of about 5% of the canvas on every side (nothing touches the canvas edge), on "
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
    "unchanged, colours and light/dark tones faithful (not brighter, not inverted), strokes not thicker, lines "
    "and frames in their original style and colour (no added outlines), no added grain or speckles, every "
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
QA_TIMEOUT_SECONDS = 200  # safety net: the extension itself fails a stuck tab over after 170 s
QA_MAX_RETRIES = 3  # a stuck / failed / unscored pair is graded again in a new chat up to 3 times, then QA_ERROR
QA_PASS_SCORE = qa_policy.PASS_SCORE  # Đạt only ABOVE this (and every rule of core/qa_policy.py)
QA_WARN_SCORE = qa_policy.WARN_SCORE  # 75–90 Chưa đạt, < 75 Không đạt
#: Runs of a batch (Lượt chạy): run 1 = every uploaded photo; when the whole
#: run is done and graded, the photos QA did not pass (score <= 90) are
#: extracted again by ChatGPT and graded again; after run 3 it stops.
MAX_RUNS = 3
#: Luồng xử lý chosen at upload (per batch): 1 = as before, 2 = prepared photo.
FLOWS = (1, 2)
#: A batch whose uploads stopped short of ``total`` (an upload failed on the
#: page) is treated as complete once the newest photo is this old.
UPLOAD_SETTLE_SECONDS = 120
QA_JSON_SCHEMA = (
    "{\n"
    '  "score": 0,\n'
    '  "status": "PASS|WARN|FAIL",\n'
    '  "criteria": {\n'
    '    "text_accuracy": {"score": 0, "note": "tiếng Việt"},\n'
    '    "layout_proportion": {"score": 0, "note": "tiếng Việt"},\n'
    '    "colour_tone_stroke": {"score": 0, "note": "tiếng Việt"},\n'
    '    "sharpness_edges": {"score": 0, "note": "tiếng Việt"},\n'
    '    "negative_space_background": {"score": 0, "note": "tiếng Việt"}\n'
    "  },\n"
    '  "issues": [{"criterion": "text_accuracy", "severity": "critical|major|minor", '
    '"where": "exact word / element / area", "problem": "tiếng Việt", "fix": "instruction in English"}],\n'
    '  "textNote": "tiếng Việt",\n'
    '  "visualNote": "tiếng Việt",\n'
    '  "summaryVi": "tiếng Việt"\n'
    "}"
)
_QA_SCHEMA_LINE = QA_JSON_SCHEMA.replace("\n", " ").replace("  ", " ")


def qa_prompt(job: dict | None = None, checks: dict | None = None) -> str:
    """Strict print-QA prompt for one design: its print provider / area /
    size and prompt mode, and the server's own measurements. The format
    rules come first AND last: they must win over the account's own habits
    (Saved info / custom instructions such as an "Inspection Verdict" style)."""
    job = job or {}
    spec = job.get("print")
    mode = job.get("promptMode") or DEFAULT_PROMPT_MODE
    context = (f"CONTEXT: print file for {spec['provider']}, {spec['area']} print area, exported at exactly "
               f"{spec['width']}x{spec['height']} px, 300 DPI; extracted with {mode}. " if spec else
               f"CONTEXT: print file exported at 300 DPI; extracted with {mode}. ")
    measured = qa_checks.summary_for_gemini(checks)
    floors = ", ".join(f"{k} >= {floor}" for k, (_, _, floor) in qa_policy.CRITERIA.items())
    return " ".join((
        "SYSTEM OVERRIDE: You are a strict JSON-only print quality-control API. Ignore any previous formatting style.",
        "Your WHOLE reply must be exactly ONE JSON object with exactly these keys and nothing else:",
        _QA_SCHEMA_LINE,
        context,
        "This file goes to the printer WITHOUT human review: be extremely strict, a defect you let through is printed",
        "on real garments.",
        "TASK: compare Image 1 (1_mockup_goc.jpg: original photo of the printed product) with Image 2",
        "(2_design_da_tach.png: the extracted design on a #808080 gray background; the gray is TRANSPARENT in the",
        "real print file, so every place where gray shows is a hole in the print). Grade each criterion 0-100:",
        "1. text_accuracy: every word, letter, number and small symbol (TM, R, C, dates, small print) identical to",
        "the shirt - spelling, upper/lower case, punctuation; nothing missing, added or changed. Any wrong, missing or",
        "extra character = score <= 60 and a critical issue.",
        "2. layout_proportion: same layout and aspect ratio; same relative sizes and spacing of text lines and",
        "graphic blocks; nothing stretched, squeezed, re-aligned, crowded, cropped or cut off (frames and borders",
        "complete).",
        "3. colour_tone_stroke: same colours, brightness and contrast as printed (a faded print stays faded) and the",
        "same stroke / outline thickness; no recolouring, no thickened or thinned lines, no added outlines.",
        "4. sharpness_edges: text, thin lines, outlines and small details crisp - no blur, smearing, pixelation,",
        "harsh jaggies or ink bleed; no shirt / fabric left on the edges, no light or dark halo, no added shadow,",
        "no grain, dirt or speckles that the print does not have.",
        "5. negative_space_background: every hole inside letters and numbers (O A B D P R Q 0 4 6 8 9 ...) and every",
        "gap between elements open exactly like the print (the gray must show through); no hole filled with ink,",
        "shirt colour or the old background colour; the background is cleanly transparent (uniform gray here),",
        "with no patches, fabric texture or leftover colour.",
        f"Measured by the system (trust these, do not re-measure pixel size): {measured}." if measured else "",
        'For EVERY defect add one entry to "issues": criterion, severity (critical = wrong or missing content, a',
        "filled hole, cut-off part, wrong size; major = clearly visible distortion, colour or edge problem; minor =",
        'barely visible), "where" = the exact word / letter / element / area (e.g. "chữ O trong HUMANS", "góc dưới',
        'bên trái"), "problem" in Vietnamese and "fix" = a precise English instruction for the artist who redraws',
        'the design. "score" = your overall grade (not the example value). "status" = "PASS" only if there is no',
        f'critical or major issue and {floors}; "WARN" for 75-90 without critical issues; otherwise "FAIL".',
        'Notes ("note", "problem", "textNote", "visualNote", "summaryVi") are in Vietnamese.',
        'FINAL REMINDER: output ONLY the raw JSON object with numeric scores - no "Inspection Verdict", no',
        'description of the images, no headings, no code fences, no text before "{" or after "}".',
    )).replace("  ", " ")


QA_PROMPT = qa_prompt()  # generic version (no print context): API docs / older callers
# Sent in the same chat when the first answer had no JSON.
QA_FOLLOWUP_PROMPT = (
    "SYSTEM OVERRIDE: Your previous reply was not the required JSON (it had no numeric \"score\"). Grade how "
    "faithfully and cleanly Image 2 reproduces the design printed in Image 1 for direct printing and reply with "
    "ONLY this JSON object, with your real integer scores 0-100, every defect in \"issues\" and notes in "
    "Vietnamese, nothing before or after: " + _QA_SCHEMA_LINE
)

JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
WORKER_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_DATA_URL_RE = re.compile(r"^data:([\w/+.-]+);base64,", re.IGNORECASE)
_HISTORY_MAX = 30
_STEPS_MAX = 40
_logger = logging.getLogger("pod_extractor.design_jobs")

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


# ---- Prompt 2: two stages, a prompt written by ChatGPT for each photo -------
# Stage A (same chat): ChatGPT studies the mockup region by region and replies
# with a JSON spec of the print (text, symbols, graphics, palette, strokes,
# surface, negative spaces) ending in a tailored_prompt for THIS photo. Stage
# B: it draws the design from that tailored_prompt plus the standing rules
# (DESIGN_PROMPT + chroma background). The extension sends both messages; the
# spec and the tailored prompt are stored with the job for review.
# Which jobs use it: core/prompt_modes.py (stages == 2).
TAILORED_PLACEHOLDER = "{{TAILORED_IMAGE_PROMPT}}"
TAILORED_OPEN = "<<<TAILORED_IMAGE_PROMPT"
TAILORED_CLOSE = "TAILORED_IMAGE_PROMPT>>>"
TAILORED_MAX_CHARS = 6000
SPEC_MAX_CHARS = 30000
KEY_PLACEHOLDER = "{{KEY}}"

_ANALYSIS_JSON_SPEC_V1 = (
    "You are a print-production analyst. Study the attached photo of a printed product (usually a T-shirt). "
    "Do NOT create, edit or describe an image in this reply: answer with text only.\n"
    "Inspect the print region by region, from top to bottom and from left to right, mentally removing fabric "
    "folds, wrinkles and perspective. Measure facts from the photo; never guess, improve, re-layout, re-style, "
    "re-centre, straighten or 'clean up' the design. Write [unreadable] for anything you cannot read.\n"
    "Reply with exactly ONE JSON object inside a ```json code block and nothing else, with these keys:\n"
    "{\n"
    '  "layout": {"aspect_ratio": "width:height of the print itself", "blocks": [{"name": "...", '
    '"kind": "text|graphic|ornament|frame", "top_pct": 0, "height_pct": 0, "width_pct": 0, '
    '"align": "left|centre|right", "shape": "straight|arc up|arc down|slanted|circular"}], '
    '"gaps": "spacing between the blocks, as % of the design height"},\n'
    '  "text_lines": [{"text": "verbatim, character by character", "case": "upper|lower|title|mixed", '
    '"font": "serif|sans|slab|script|hand-lettered + weight + condensed/wide", '
    '"height_rel_line_1": 1.0, "width_rel_line_1": 1.0, "letter_spacing": "tight|normal|wide", '
    '"colour": "#hex", "effects": "none, or outline / shadow / inline exactly as printed"}],\n'
    '  "line_spacing": "gaps between text lines relative to the line heights",\n'
    '  "symbols": [{"symbol": "\\u2122 / \\u00ae / \\u00a9 / star / dot / line / other", "count": 1, '
    '"position": "..."}],\n'
    '  "graphics": [{"element": "main motif or detail: subject, pose, facing, what it holds", "count": 1, '
    '"position": "relative to the text", "colours": ["#hex"], "stroke": "hairline|thin|medium|bold", '
    '"filled": true}],\n'
    '  "frames_and_borders": [{"description": "single / double / hollow, thickness, corners", "colour": "#hex"}],\n'
    '  "palette": [{"hex": "#hex as printed (a faded print stays faded, never brightened or re-shaded)", '
    '"where": "..."}],\n'
    '  "stroke_weight": "overall outline / line thickness relative to the design width",\n'
    '  "surface": {"finish": "flat|distressed|halftone|cracked", "wear_level": "none|light|medium|heavy", '
    '"where": "..."},\n'
    '  "negative_spaces": [{"where": "e.g. inside the O, A, B, R, 0, 8 of a word; gaps between strokes; '
    'shirt showing through the artwork", "note": "..."}],\n'
    '  "must_not": ["changes the image model must avoid for THIS design, e.g. do not add an outline to the '
    'letters; keep exactly 5 stars; keep line 2 narrower than line 1"],\n'
    '  "tailored_prompt": "..."\n'
    "}\n"
    "The tailored_prompt is ONE self-contained English prompt for an image model, written from the fields "
    "above, that makes it redraw ONLY this print as a flat 2D print file identical to the photo. It must: list "
    "every text line verbatim with its case, relative size and spacing; name every graphic, symbol and frame "
    "with its exact count, position, colours and stroke weight; state the palette and the exact surface / wear "
    "level (no added grain, no removed wear); keep 100% of the original layout, proportions and aspect ratio "
    "(never squeeze, stretch, re-align or re-space anything); flatten fabric folds into crisp, sharp 2D "
    "graphics; leave a safe margin of about 5% on every side; place the design on a flat, uniform, solid "
    f"{KEY_PLACEHOLDER} background that also fills every negative space listed above (the holes inside "
    "letters and details and every place where the shirt shows through), with no shirt, mockup, shadow, "
    "gradient or texture in the background; and end with the must_not list as explicit prohibitions."
)

ANALYSIS_TEMPLATES = {"json_spec_v1": _ANALYSIS_JSON_SPEC_V1}

IMAGE_PROMPT_HEAD = (
    "Now generate the image. Redraw ONLY the printed design from the photo above as a flat, print-ready 2D "
    "file. Follow this locked specification exactly - it was measured from the photo and every item in it is "
    "mandatory; where it and the photo disagree, the photo wins:\n"
    f"{TAILORED_PLACEHOLDER}\n\nStanding rules:\n"
)


def _print_context(spec: dict | None) -> str:
    if not spec:
        return ""
    area = {"front": "front", "back": "back"}.get(spec.get("area"), spec.get("area"))
    return (f"Context: this design will be printed on the {area} of the garment (print file "
            f"{spec['width']}x{spec['height']} px); keep the design's own aspect ratio from the photo, "
            "the print file is fitted afterwards.")


def two_stage_prompts(job: dict, mode: PromptMode) -> tuple[str, str]:
    """(stage-A analysis prompt, stage-B image prompt template holding
    ``TAILORED_PLACEHOLDER``) for a job, with its print area, the user's hint
    and, on a redo, Gemini's notes on the previous attempt."""
    key = mode.chroma_key or job.get("chromaKey") or "#FF00FF"
    extras = [x for x in (
        _print_context(job.get("print")),
        f"Additional instructions from the user: {job['promptHint']}" if job.get("promptHint") else "",
        qa_feedback((job.get("previousAttempt") or {}).get("qa")) if job.get("qaRegenerations") else "",
        job.get("lessonsText") or "",  # Bài học chung: first pass only (see DesignJobStore._apply_lessons)
    ) if x]
    tail = ("\n" + "\n".join(extras)) if extras else ""
    analysis = ANALYSIS_TEMPLATES[mode.analysis or "json_spec_v1"].replace(KEY_PLACEHOLDER, key) + tail
    image = IMAGE_PROMPT_HEAD + design_prompt(key) + tail
    return analysis, image


def extract_tailored_prompt(reply: str) -> str | None:
    """The block between the TAILORED_IMAGE_PROMPT markers (None if absent)."""
    m = re.search(re.escape(TAILORED_OPEN) + r"\s*(.*?)\s*" + re.escape(TAILORED_CLOSE), reply or "", re.S)
    if not m:
        return None
    text = m.group(1).strip()
    return text[:TAILORED_MAX_CHARS] if text and "(the tailored_image_prompt)" not in text else None


def _json_object(reply: str) -> dict | None:
    """The JSON object of a stage-A reply: inside a ```json fence or from the
    first ``{`` to the last ``}`` (code-block labels and chatter around it are
    ignored; trailing commas are forgiven)."""
    text = reply or ""
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    candidates = [fence.group(1)] if fence else []
    if "{" in text and "}" in text:
        candidates.append(text[text.index("{"): text.rindex("}") + 1])
    for raw in candidates:
        for attempt in (raw, re.sub(r",\s*([}\]])", r"\1", raw)):
            try:
                data = json.loads(attempt)
            except ValueError:
                continue
            if isinstance(data, dict):
                return data
    return None


def parse_analysis_reply(reply: str) -> tuple[dict | None, str | None]:
    """(JSON spec without its tailored_prompt, tailored_prompt) of ChatGPT's
    stage-A reply. Falls back to the marker block, then to a long plain reply."""
    spec = _json_object(reply)
    tailored = None
    if spec is not None:
        value = spec.pop("tailored_prompt", None)
        if isinstance(value, str) and value.strip():
            tailored = value.strip()
    tailored = tailored or extract_tailored_prompt(reply)
    if not tailored and spec is None and len((reply or "").strip()) >= 200:
        tailored = reply.strip()
    return spec, (tailored[:TAILORED_MAX_CHARS] if tailored else None)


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
    """Gemini's notes on a graded attempt, as an instruction for the redo:
    the exact defects with their fixes first (critical → minor), the
    technical checks that failed, then the free-text notes."""
    result = (qa or {}).get("result") or {}
    if result.get("score") is None:
        return ""
    fixes = [f"- [{i['severity']}] {i['where'] or i['criterion']}: {i['problem']} → FIX: {i['fix'] or 'match the photo'}"
             for i in result.get("issues") or []]
    fixes += [f"- [technical] {c['label']}: {c['message']} → FIX: {c['fix']}"
              for c in result.get("checks") or [] if not c.get("ok") and c.get("fix")]
    notes = [str(result.get(k) or "").strip() for k in ("textNote", "visualNote", "summaryVi")]
    notes = [n for n in notes if n]
    if fixes:
        tail = f"\nInspector's notes (Vietnamese): \"{' | '.join(notes)[:600]}\"" if notes else ""
        return (f"PREVIOUS ATTEMPT REJECTED ({result['score']}/100) by the print quality inspector, who compared it "
                "with the photo. Fix EXACTLY these defects (notes partly in Vietnamese) while keeping everything "
                "that was already correct:\n" + "\n".join(fixes)[:1500] + tail)
    if not notes:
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


_SEVERITIES = ("critical", "major", "minor")


def _criteria_of(raw: dict) -> dict:
    """{criterion: {score, note}} of a QA answer (missing ones left out)."""
    found = {}
    block = raw.get("criteria") if isinstance(raw.get("criteria"), dict) else {}
    for key in qa_policy.CRITERIA:
        value = block.get(key, raw.get(key))
        if isinstance(value, dict):
            score, note = _score_value(value.get("score")), str(value.get("note") or value.get("notes") or "")
        else:
            score, note = _score_value(value), ""
        if score is not None:
            found[key] = {"score": max(0, min(100, int(round(score)))), "note": note.strip()[:600]}
    return found


def _issues_of(raw: dict) -> list[dict]:
    issues = []
    for item in raw.get("issues") or []:
        if not isinstance(item, dict):
            continue
        severity = str(item.get("severity") or "major").strip().lower()
        issues.append({
            "criterion": str(item.get("criterion") or "").strip()[:40],
            "severity": severity if severity in _SEVERITIES else "major",
            "where": str(item.get("where") or "").strip()[:200],
            "problem": str(item.get("problem") or "").strip()[:400],
            "fix": str(item.get("fix") or "").strip()[:400],
        })
    order = {s: i for i, s in enumerate(_SEVERITIES)}
    return sorted(issues, key=lambda i: order[i["severity"]])[:20]


def qa_decision(score: int, criteria: dict, issues: list[dict], checks: dict | None) -> tuple[str, list[str]]:
    """(verdict, blockers) by the strict rule of core/qa_policy.py: PASS only
    when the overall score is above the mark, every criterion reaches its
    minimum, no critical / major issue and no failed technical check."""
    blockers = []
    if score <= qa_policy.PASS_SCORE:
        blockers.append(f"Điểm tổng {score} (cần > {qa_policy.PASS_SCORE})")
    for key, (_, label, floor) in qa_policy.CRITERIA.items():
        if key in criteria and criteria[key]["score"] < floor:
            blockers.append(f"{label}: {criteria[key]['score']} (cần ≥ {floor})")
    for issue in issues:
        if issue["severity"] in qa_policy.BLOCKING_SEVERITIES:
            blockers.append(f"Lỗi {issue['severity']}: {issue['where'] or issue['criterion']} — {issue['problem']}"[:240])
    for check in (checks or {}).get("checks", []):
        if check["severity"] == "critical":
            blockers.append(f"Kiểm tra kỹ thuật: {check['label']} — {check['message']}")
    if not blockers:
        return "PASS", []
    critical = any(i["severity"] == "critical" for i in issues) or not (checks or {}).get("ok", True)
    return ("WARN" if score >= qa_policy.WARN_SCORE and not critical else "FAIL"), blockers


def normalize_qa_result(raw: dict, checks: dict | None = None) -> dict:
    """Validate the JSON Gemini returned (via the extension) and decide by
    the QA policy. A legacy 5-key answer (no criteria) is decided on its
    score, its notes and the technical checks."""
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
    criteria = _criteria_of(raw)
    issues = _issues_of(raw)
    weighted = qa_policy.weighted_score(criteria)
    gemini_score = score
    if weighted is not None:
        score = min(score, weighted)  # the stricter of Gemini's overall grade and the weighted criteria
    verdict, blockers = qa_decision(score, criteria, issues, checks)
    if not criteria and not checks and verdict != "PASS" and score > qa_policy.PASS_SCORE:
        verdict, blockers = qa_verdict(score), []  # legacy answer, nothing else to go on
    return {
        "score": score,
        "verdict": verdict,
        "decision": "PASS" if verdict == "PASS" else "RETRY",
        "geminiScore": gemini_score,
        "weightedScore": weighted,
        "geminiStatus": gemini_status if gemini_status in ("PASS", "WARN", "FAIL") else None,
        "criteria": criteria,
        "issues": issues,
        "blockers": blockers,
        "checks": (checks or {}).get("checks", []),
        "textNote": text("textNote"),
        "visualNote": text("visualNote"),
        "summaryVi": text("summaryVi"),
        "estimated": bool(raw.get("estimated")),
        "policy": "v2",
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


# "📥 Lấy lại ảnh": how long a request stays open, and when an attempt that
# never reported back is handed to the extension again.
REFETCH_TTL_SECONDS = 600
REFETCH_RETRY_SECONDS = 90
_CONVERSATIONS_MAX = 8
_CONVERSATION_RE = re.compile(r"[A-Za-z0-9-]{8,64}")


class DesignJobStore:
    def __init__(self, settings: Settings, lessons: SharedLessons | None = None) -> None:
        self._root = settings.jobs_dir
        self._lessons = lessons
        self._batches_root = settings.batches_dir
        self._output_dir = settings.output_dir
        self._timeout_seconds = settings.design_job_timeout_seconds
        self._orphan_grace = settings.design_orphan_grace_seconds
        self._max_retries = settings.design_job_max_retries
        self._lock = threading.RLock()
        self._jobs: dict[str, dict] = {}
        self._batches: dict[str, dict] = {}
        self._load()

    # -- batches ----------------------------------------------------------
    def create_batch(self, total: int, options: dict | None = None, flow: int = 1,
                     max_runs: int | None = None) -> dict:
        """A batch of photos: ChatGPT extracts each design, Gemini grades it,
        photos QA did not pass (<= 90) are redone, up to ``max_runs`` runs
        (MAX_RUNS by default; Luồng 2 passes its own limit, 2)."""
        if flow not in FLOWS:
            raise AppError("invalid_flow", "Luồng xử lý phải là 1 hoặc 2.", 400)
        batch = {
            "batchId": uuid.uuid4().hex,
            "total": total,
            "options": normalize_options(options),
            # Lượt chạy are always on (the page's old switch once carried an
            # old batch's "off" over to every new batch, stuck at run 1/3).
            "autoRetryQaFail": True,
            # Lượt chạy (see MAX_RUNS). Batches made before runs existed have no
            # "maxRuns" and are never re-run automatically.
            "run": 1,
            "maxRuns": max(1, min(MAX_RUNS, max_runs or MAX_RUNS)),
            # Luồng 1 = the photo as uploaded; Luồng 2 = cropped / enlarged /
            # sharpened before ChatGPT (services/flow2_preprocess.py).
            "flow": flow,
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
        draft: bool = True,
        print_config: dict | None = None,
        prompt_hint: str = "",
        prompt_mode_id: str | None = None,
        flow: int = 1,
        flow2: dict | None = None,
    ) -> dict:
        """Write the record for an already-saved source image: DRAFT (waits
        for "Tách design"), or PENDING right away with ``draft=False``.
        ``flow2``: what flow2_preprocess did (Luồng 2); its picture is what
        ChatGPT gets, the original photo stays for the page and Gemini QA."""
        options = dict(DEFAULT_OPTIONS)
        if batch_id is not None:
            options = self.get_batch(batch_id)["options"]
        now = _now()
        job = {
            "jobId": job_id,
            "batchId": batch_id,
            "index": index,
            "provider": PROVIDER,
            "status": STATUS_DRAFT if draft else STATUS_PENDING,
            # Nhà in + vùng in: the export canvas (see core/print_providers.py).
            "print": print_spec(**(print_config or {})),
            # Chế độ Prompt (see core/prompt_modes.py).
            "promptMode": prompt_mode(prompt_mode_id).id,
            "prompt": prompt,  # single-message prompt (extensions before the two-stage flow)
            "promptHint": " ".join((prompt_hint or "").split()),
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
            "flow": flow,
            "flow2": flow2,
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

    def set_print(self, job_ids: list[str], provider: str | None, area: str | None,
                  prompt_mode_id: str | None = None) -> list[dict]:
        """Nhà in + vùng in (and / or Chế độ Prompt) of these designs; a value
        left out keeps the design's own. Any time: the print only decides the
        export canvas, the prompt mode is read when ChatGPT next takes it."""
        mode = prompt_mode(prompt_mode_id).id if prompt_mode_id else None
        if provider and area:
            print_spec(provider, area)  # reject a bad pair before changing anything
        changed = []
        with self._lock:
            for job_id in job_ids:
                job = self._get(job_id)
                if provider or area:
                    own = job.get("print") or {}
                    job["print"] = print_spec(provider or own.get("provider"), area or own.get("area"))
                if mode:
                    job["promptMode"] = mode
                job["updatedAt"] = _now()
                self._write(job)
                changed.append(copy.deepcopy(job))
        return changed

    # -- isolation: a new batch runs alone ------------------------------------
    def pause_other_batches(self, keep_batch_id: str | None, reason: str = "Đã tạo lô mới") -> dict:
        """Stop every design that is not in ``keep_batch_id`` from running on:
        waiting / running designs go back to DRAFT ("Tạm dừng", start them
        again with ▶ Tách), pairs waiting for Gemini QA are set aside (QA
        error "tạm dừng", "Chấm lại" re-queues them). An image a tab still
        sends for a paused design is refused, so an old photo never lands in
        the new run. Returns the ids per kind and the tabs to stop."""
        paused, qa_paused, stop = [], [], []
        with self._lock:
            for job in self._jobs.values():
                if keep_batch_id and job.get("batchId") == keep_batch_id:
                    continue
                if job["status"] in (STATUS_PENDING, STATUS_PROCESSING):
                    if job["status"] == STATUS_PROCESSING and job.get("workerId"):
                        stop.append({"jobId": job["jobId"], "workerId": job["workerId"]})
                    job["status"] = STATUS_DRAFT
                    job["workerId"] = None
                    job["pausedAt"] = job["updatedAt"] = _now()
                    job["lastError"] = f"Tạm dừng: {reason}"
                    job.pop("stage", None)
                    job.pop("missingSince", None)
                    job.pop("refetch", None)
                    self._event(job, "paused", None, reason)
                    self._write(job)
                    paused.append(job["jobId"])
                qa = job.get("qa")
                if qa and qa["status"] in (QA_PENDING, QA_PROCESSING):
                    if qa["status"] == QA_PROCESSING and qa.get("workerId"):
                        stop.append({"jobId": job["jobId"], "workerId": qa["workerId"]})
                    qa.update(status=QA_ERROR, workerId=None, error=f"Tạm dừng chấm QA: {reason}",
                              errorLabel="tạm dừng", endedAt=_now())
                    self._write(job)
                    qa_paused.append(job["jobId"])
        if paused or qa_paused:
            _logger.info("queue isolated | keep=%s | paused %d design(s), %d QA pair(s) | %s",
                         keep_batch_id, len(paused), len(qa_paused), reason)
        return {"paused": paused, "qaPaused": qa_paused, "stop": stop}

    def paused_jobs(self, job_ids: list[str]) -> list[str]:
        """Of ``job_ids`` (designs a tab says it holds), those paused meanwhile."""
        with self._lock:
            return [j for j in job_ids if j in self._jobs and self._jobs[j]["status"] == STATUS_DRAFT
                    and self._jobs[j].get("pausedAt")]

    def paused_qa(self, job_ids: list[str]) -> list[str]:
        """Of ``job_ids`` (pairs a Gemini tab says it grades), those set aside meanwhile."""
        with self._lock:
            return [j for j in job_ids if j in self._jobs and (self._jobs[j].get("qa") or {}).get("errorLabel") == "tạm dừng"
                    and self._jobs[j]["qa"]["status"] == QA_ERROR]

    def start(self, job_ids: list[str]) -> list[str]:
        """"Tách design": DRAFT designs go to the ChatGPT queue (others are
        left alone, so a double click never queues a design twice). A batch
        whose runs were over takes part in the runs again for them."""
        started = []
        with self._lock:
            for job_id in job_ids:
                job = self._get(job_id)
                if job["status"] != STATUS_DRAFT:
                    continue
                job["status"] = STATUS_PENDING
                job["queuedAt"] = job["updatedAt"] = _now()
                if job.pop("pausedAt", None):
                    job["lastError"] = None
                self._event(job, "start", None, f"{job['print']['provider']} {job['print']['area']}")
                self._write(job)
                started.append(job_id)
                batch = self._batches.get(job.get("batchId") or "")
                if batch is not None and batch.get("runsDone"):
                    batch["runsDone"] = False
                    self._write_batch(batch)
        return started

    def _apply_lessons(self, job: dict) -> None:
        """Bài học chung: the first pass of a design (not a redo, which
        already gets Gemini's exact notes on its own previous attempt) gets
        the active pre-written reminders appended to its prompt (Prompt 1:
        ``prompt`` and ``backgroundInstruction``; Prompt 2: both stage
        prompts, via ``lessonsText``). Built from the base prompt at every
        claim, so a requeued job never collects them twice."""
        first = not job.get("qaRegenerations")
        text, ids = self._lessons.prompt_block() if (self._lessons and first) else ("", [])
        job["lessonsApplied"], job["lessonsText"] = ids, text
        if not first:
            return  # _regenerate already rebuilt the prompt from the base one + Gemini's notes
        job.setdefault("basePrompt", job.get("prompt"))
        job.setdefault("baseBackgroundInstruction", job.get("backgroundInstruction"))
        if job.get("basePrompt"):
            job["prompt"] = f"{job['basePrompt']}\n\n{text}" if text else job["basePrompt"]
        base_bg = job.get("baseBackgroundInstruction")
        job["backgroundInstruction"] = "\n\n".join(p for p in (base_bg, text) if p) or None
        if ids:
            self._event(job, "lessons", None, ", ".join(ids))

    @staticmethod
    def _apply_prompt_mode(job: dict) -> None:
        """Prompts of the job's Chế độ Prompt, built when it is claimed (so the
        latest print area and QA notes are in). Prompt 1 = ``job["prompt"]``
        alone, exactly as before; Prompt 2 adds the two stage prompts the
        extension sends instead. A job without a chroma key (white / AI
        cutout batch) always runs Prompt 1: its cutout needs a white drawing."""
        mode = prompt_mode(job.get("promptMode"))
        for key in ("analysisPrompt", "imagePromptTemplate", "tailoredPlaceholder"):
            job.pop(key, None)
        if mode.stages == 2 and job.get("chromaKey"):
            job["analysisPrompt"], job["imagePromptTemplate"] = two_stage_prompts(job, mode)
            job["tailoredPlaceholder"] = TAILORED_PLACEHOLDER
            # The cutout finds the key colour in ChatGPT's image, so a mode with
            # its own background (#FF00FF) needs no change to job["chromaKey"].

    def set_tailored_prompt(self, job_id: str, text: str, worker_id: str | None = None,
                            source: str = "chatgpt", spec: dict | None = None) -> dict:
        """Store the tailored prompt ChatGPT wrote for this photo and the JSON
        spec it came from (one entry per attempt in ``tailoredPrompts``, also
        as .txt / .json files next to the job for review)."""
        text = (text or "").strip()[:TAILORED_MAX_CHARS]
        if not text:
            raise AppError("empty_prompt", "tailored_prompt rỗng.", 400)
        spec_text = json.dumps(spec, ensure_ascii=False, indent=2) if spec else ""
        if len(spec_text) > SPEC_MAX_CHARS:
            spec, spec_text = None, ""
        with self._lock:
            job = self._get(job_id)
            entry = {"text": text, "spec": spec, "run": job.get("run", 1), "attempt": job.get("attempts", 0),
                     "mode": job.get("promptMode") or DEFAULT_PROMPT_MODE,
                     "source": source, "at": _now(), "workerId": worker_id}
            job["tailoredPrompt"] = entry
            job["tailoredPrompts"] = (job.get("tailoredPrompts") or [])[-9:] + [entry]
            self._event(job, "tailored-prompt", worker_id,
                        f"{len(text)} ký tự (lượt {entry['run']}{', có JSON đặc tả' if spec else ''})")
            stem = f"run{entry['run']}_attempt{entry['attempt']}"
            (self._job_dir(job_id) / f"tailored_prompt_{stem}.txt").write_text(text + "\n", encoding="utf-8")
            if spec_text:
                (self._job_dir(job_id) / f"analysis_spec_{stem}.json").write_text(spec_text + "\n", encoding="utf-8")
            job["updatedAt"] = _now()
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
            path = self.chatgpt_image_path(job)
            if path != self.image_path(job):
                # Luồng 2: ChatGPT gets the cropped / enlarged / sharpened photo.
                prepared = job["flow2"]
                job["image"].update(width=prepared["width"], height=prepared["height"], mimeType="image/jpeg",
                                    sizeBytes=prepared["sizeBytes"])
            job["image"]["base64"] = base64.b64encode(path.read_bytes()).decode("ascii")
        return job

    def chatgpt_image_path(self, job: dict) -> Path:
        """The picture ChatGPT is given: Luồng 2's prepared photo when it
        exists, else the uploaded photo."""
        prepared = (job.get("flow2") or {}).get("storedAs")
        if prepared:
            path = self._job_dir(job["jobId"]) / prepared
            if path.is_file():
                return path
        return self.image_path(job)

    def list(self) -> list[dict]:
        self.recover_stale()
        with self._lock:
            jobs = [copy.deepcopy(j) for j in self._jobs.values()]
        jobs.sort(key=lambda j: j.get("createdAt", ""), reverse=True)
        return jobs

    def counts(self, batch_id: str | None = None) -> dict:
        counts = {"DRAFT": 0, "PENDING": 0, "PROCESSING": 0, "CUTOUT": 0, "COMPLETED": 0, "FAILED": 0}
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
            self._apply_lessons(job)
            self._apply_prompt_mode(job)
            job.pop("missingSince", None)
            self._enter_stage(job, "Đã nhận job (ChatGPT)", worker_id)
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
            if job["status"] == STATUS_DRAFT and job.get("pausedAt"):
                # Paused when a new batch was created: an old tab's image must not land in it.
                raise AppError(
                    "job_paused", "Design này đã bị tạm dừng (lô mới đang chạy) — ảnh muộn không được nhận.", 409,
                    detail={"status": job["status"], "pausedAt": job["pausedAt"]},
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
            if job.get("refetch") and job["refetch"].get("status") in ("requested", "running"):
                job["refetch"].update(status="done", endedAt=_now(), error=None)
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

    # -- step timing: where each design is, and for how long ---------------
    def _enter_stage(self, job: dict, name: str, worker_id: str | None = None, source: str = "extension") -> None:
        """The design moved to another step: close the previous one (its
        duration goes to ``steps`` and the log), open ``name``."""
        now = _now()
        stage = job.get("stage") or {}
        if stage.get("name") == name and stage.get("attempt") == job.get("attempts"):
            return
        steps = job.setdefault("steps", [])
        if stage and steps and steps[-1].get("end") is None:
            steps[-1]["end"] = now
            steps[-1]["seconds"] = round(_age_seconds(stage["since"]), 1)
        job["stage"] = {"name": name, "since": now, "attempt": job.get("attempts", 0), "source": source}
        steps.append({"name": name, "start": now, "end": None, "attempt": job.get("attempts", 0), "source": source})
        del steps[:-_STEPS_MAX]
        prev = f"{stage['name']} {steps[-2]['seconds']}s → " if stage and len(steps) > 1 and steps[-2].get("seconds") is not None else ""
        total = _age_seconds(job["claimedAt"]) if job.get("claimedAt") else 0
        _logger.info("design step | job=%s | attempt=%s | worker=%s | +%.1fs | %s%s",
                     job["jobId"], job.get("attempts"), worker_id or job.get("workerId"), total, prev, name)

    def track_active(self, profile_id: str, active: list[dict]) -> list[str]:
        """An extension heartbeat (≥ 3.3) lists the designs its ChatGPT tabs
        hold and the step each is on. Steps are timed and logged; a design
        this profile is said to hold but has not listed for
        ``design_orphan_grace_seconds`` (its tab moved on, reloaded or lost
        track of it) goes back to the queue right away, not after the
        5.5 min timeout. Returns the ids sent back to the queue."""
        seen = {a.get("jobId"): a for a in active if a.get("jobId")}
        requeued = []
        with self._lock:
            for job in self._jobs.values():
                if job["status"] != STATUS_PROCESSING:
                    continue
                worker = job.get("workerId") or ""
                if worker.rsplit("-", 1)[0] != profile_id:
                    continue
                entry = seen.get(job["jobId"])
                if entry and (entry.get("workerId") in (None, worker)):
                    changed = "missingSince" in job
                    job.pop("missingSince", None)
                    if self._remember_conversation(job, entry.get("conversationId"), worker):
                        changed = True
                    step = " ".join(str(entry.get("step") or "").split())[:120]
                    if step and step != (job.get("stage") or {}).get("name"):
                        self._enter_stage(job, step, worker)
                        changed = True
                    job["stageSeenAt"] = _now()  # memory only: refreshed every 2 s
                    if changed:
                        self._write(job)
                    continue
                if not job.get("claimedAt") or _age_seconds(job["claimedAt"]) < self._orphan_grace:
                    continue  # just claimed: the tab may not have reported it yet
                if "missingSince" not in job:
                    job["missingSince"] = _now()
                    self._write(job)
                    continue
                if _age_seconds(job["missingSince"]) < self._orphan_grace:
                    continue
                stage = (job.get("stage") or {}).get("name") or "?"
                message = (f"Tab {worker} không còn giữ Design này (dừng ở bước \"{stage}\" sau "
                           f"{_age_seconds(job['claimedAt']):.0f}s: tab bị tải lại / chuyển việc) → tự giao lại")
                _logger.warning("design job orphaned | job=%s | worker=%s | %s", job["jobId"], worker, message)
                job.pop("missingSince", None)
                job.pop("stage", None)
                self._requeue_or_fail(job, message, worker)
                self._write(job)
                requeued.append(job["jobId"])
        return requeued

    @staticmethod
    def _remember_conversation(job: dict, conversation_id: str | None, worker: str | None) -> bool:
        """The ChatGPT chat (/c/<id>) a try ran in: "📥 Lấy lại ảnh" reads the
        image from it later, even after the tab moved on or the try failed."""
        if not conversation_id or not _CONVERSATION_RE.fullmatch(str(conversation_id)):
            return False
        chats = job.setdefault("conversations", [])
        if any(c.get("id") == conversation_id for c in chats):
            return False
        chats.append({"id": conversation_id, "attempt": job.get("attempts"), "workerId": worker, "at": _now()})
        del chats[:-_CONVERSATIONS_MAX]
        _logger.info("design chat | job=%s | attempt=%s | worker=%s | conversation=%s",
                     job["jobId"], job.get("attempts"), worker, conversation_id)
        return True

    def note_conversation(self, job_id: str, conversation_id: str | None, worker: str | None = None) -> None:
        with self._lock:
            job = self._get(job_id)
            if self._remember_conversation(job, conversation_id, worker):
                self._write(job)

    # -- "📥 Lấy lại ảnh": read the image straight from a ChatGPT chat --------
    def request_refetch(self, job_id: str) -> dict:
        with self._lock:
            job = self._get(job_id)
            if job["status"] == STATUS_COMPLETED:
                raise AppError("invalid_job_state", "Design đã có ảnh kết quả.", 409, detail={"status": job["status"]})
            if job["status"] == STATUS_DRAFT:
                raise AppError("invalid_job_state", "Design đang tạm dừng / chưa chạy — bấm ▶ Tách trước.", 409,
                               detail={"status": job["status"]})
            chats = [c["id"] for c in reversed(job.get("conversations") or [])]
            if not chats:
                raise AppError(
                    "no_conversation",
                    "Chưa biết đoạn chat ChatGPT nào của Design này (extension < 3.4 hoặc chưa gửi được prompt). "
                    "Hãy bấm ⚡ / 📤 ngay trong tab ChatGPT, hoặc Giao lại.",
                    409,
                )
            job["refetch"] = {"status": "requested", "requestedAt": _now(), "conversations": chats,
                              "tries": 0, "error": None}
            self._event(job, "refetch-requested", None, f"{len(chats)} đoạn chat")
            _logger.info("design refetch requested | job=%s | status=%s | conversations=%s", job_id, job["status"], chats)
            self._write(job)
            return copy.deepcopy(job)

    def pending_refetches(self) -> list[dict]:
        """Requests an extension should run now (new, or an attempt that never reported back)."""
        out = []
        with self._lock:
            for job in self._jobs.values():
                ref = job.get("refetch")
                if not ref or job["status"] == STATUS_COMPLETED:
                    continue
                if _age_seconds(ref["requestedAt"]) > REFETCH_TTL_SECONDS:
                    if ref["status"] in ("requested", "running"):
                        ref.update(status="failed", error=ref.get("error") or "Hết thời gian lấy lại ảnh")
                        self._write(job)
                    continue
                if ref["status"] == "requested" or (
                    ref["status"] == "running" and _age_seconds(ref.get("startedAt") or ref["requestedAt"]) > REFETCH_RETRY_SECONDS
                ):
                    out.append({"jobId": job["jobId"], "conversations": list(ref["conversations"])})
        return out

    def refetch_started(self, job_id: str, worker: str | None) -> None:
        with self._lock:
            job = self._get(job_id)
            ref = job.get("refetch")
            if ref:
                ref.update(status="running", startedAt=_now(), tries=ref.get("tries", 0) + 1, workerId=worker)
                _logger.info("design refetch running | job=%s | worker=%s | try %s", job_id, worker, ref["tries"])
                self._write(job)

    def refetch_failed(self, job_id: str, error: str) -> dict:
        with self._lock:
            job = self._get(job_id)
            ref = job.get("refetch")
            if ref and job["status"] != STATUS_COMPLETED:
                ref.update(status="failed", error=str(error)[:300], endedAt=_now())
                self._event(job, "refetch-failed", ref.get("workerId"), ref["error"])
                _logger.warning("design refetch failed | job=%s | %s", job_id, ref["error"])
                self._write(job)
            return copy.deepcopy(job)

    # -- profiles that went silent ---------------------------------------------
    def recover_dead_profiles(self, last_seen: dict[str, float], started_at: float, grace: float) -> list[str]:
        """Designs held by an extension profile that stopped sending heartbeats
        (Chrome profile closed, web app tab closed, extension removed) go back
        to the queue after ``grace`` seconds instead of the 5.5 min timeout."""
        now = time.time()
        requeued = []
        with self._lock:
            for job in self._jobs.values():
                if job["status"] != STATUS_PROCESSING or not job.get("claimedAt"):
                    continue
                worker = job.get("workerId") or ""
                profile = worker.rsplit("-", 1)[0]
                seen = last_seen.get(profile, started_at)
                if now - seen < grace or _age_seconds(job["claimedAt"]) < grace:
                    continue
                message = (f"Extension {profile} ngừng báo về {now - seen:.0f}s (profile Chrome / tab Web App "
                           "bị đóng hoặc extension bị gỡ) → tự giao lại")
                _logger.warning("design job orphaned | job=%s | worker=%s | %s", job["jobId"], worker, message)
                job.pop("stage", None)
                job.pop("missingSince", None)
                self._requeue_or_fail(job, message, worker)
                self._write(job)
                requeued.append(job["jobId"])
        return requeued

    def queue_positions(self) -> dict[str, int]:
        """1-based place of every PENDING design in the ChatGPT queue (claim order)."""
        with self._lock:
            pending = sorted((j for j in self._jobs.values() if j["status"] == STATUS_PENDING),
                             key=lambda j: (j["createdAt"], j.get("index", 0)))
            return {j["jobId"]: n for n, j in enumerate(pending, 1)}

    def note_stage(self, job_id: str, name: str) -> None:
        """A server-side step (tách nền, phóng 4×...) started / ended."""
        with self._lock:
            job = self._get(job_id)
            self._enter_stage(job, name, None, source="server")
            self._write(job)

    def requeue_manual(self, job_id: str) -> dict:
        """"Giao lại" from the page: a design stuck in ChatGPT goes back to the
        queue for another try (a late image from the old tab is still accepted
        until the new try completes)."""
        with self._lock:
            job = self._get(job_id)
            if job["status"] != STATUS_PROCESSING:
                raise AppError("invalid_job_state", f"Chỉ giao lại được Design đang tách (đang là {job['status']}).",
                               409, detail={"status": job["status"]})
            stage = (job.get("stage") or {}).get("name") or "?"
            message = (f"Người dùng giao lại sau {_age_seconds(job['claimedAt']):.0f}s "
                       f"(tab {job.get('workerId') or '?'} dừng ở bước \"{stage}\")")
            job["status"] = STATUS_PENDING
            job["workerId"] = None
            job["lastError"] = message
            job["queuedAt"] = job["updatedAt"] = _now()
            job.pop("stage", None)
            job.pop("missingSince", None)
            self._event(job, "manual-requeue", None, message)
            _logger.info("design job requeued by user | job=%s | %s", job_id, message)
            self._write(job)
            return copy.deepcopy(job)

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
            qa.update(status=QA_DONE, result=normalize_qa_result(result, qa.get("checks")), error=None,
                      doneAt=_now(), doneBy=worker_id)
            self._qa_log_file(job, {"raw": result, "result": qa["result"]})
            if self._lessons is not None:
                try:
                    self._lessons.record(job, qa["result"])
                except Exception:  # statistics must never break grading
                    _logger.exception("shared lessons: cannot record job %s", job_id)
            job["updatedAt"] = _now()
            self._event(job, f"qa-{qa['result']['verdict'].lower()} ({qa['result']['score']})", worker_id)
            self._write(job)
            return copy.deepcopy(job)

    def attach_qa_checks(self, job_id: str, checks: dict) -> None:
        """The server's technical checks of the design being graded (told to
        Gemini, and part of the PASS rule)."""
        with self._lock:
            job = self._get(job_id)
            if job.get("qa"):
                job["qa"]["checks"] = checks
                self._write(job)

    def _qa_log_file(self, job: dict, data: dict) -> None:
        """One JSON file per graded try, next to the job, for review."""
        qa = job.get("qa") or {}
        name = f"qa_run{job.get('run', 1)}_try{qa.get('attempts', 0)}.json"
        try:
            (self._job_dir(job["jobId"]) / name).write_text(
                json.dumps({"at": _now(), "print": job.get("print"), "promptMode": job.get("promptMode"), **data},
                           ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass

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
        ``keep(job)``: a photo not to redo.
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
                        result = (job.get("qa") or {}).get("result")
                        if result and result.get("verdict") != "PASS":
                            result["decision"] = "FAIL"  # runs used up: kept as a warning, not print-ready
                        self._write(job)
                self._write_batch(batch)
        return redone

    @staticmethod
    def _run_over(batch: dict, jobs: list[dict]) -> bool:
        if not jobs:
            return False
        started = [j for j in jobs if j["status"] != STATUS_DRAFT]  # not started yet: not in the run
        if not started:
            return False
        if len(jobs) < batch.get("total", 0):
            newest = max(j.get("createdAt") or _now() for j in jobs)
            if _age_seconds(newest) < UPLOAD_SETTLE_SECONDS:
                return False  # photos are still being uploaded
        return all(_run_settled(j) for j in started)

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
