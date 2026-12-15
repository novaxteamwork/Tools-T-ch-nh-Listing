"""Bài học chung (shared lessons): mistakes Gemini QA keeps finding become
short, pre-written reminders in the FIRST prompt of every new design.

Mechanism (no extra ChatGPT / Gemini call):

1. After every Gemini grade, ``record()`` sorts the issues of that graded
   attempt into the groups of ``LESSONS`` (by keyword first, then by QA
   criterion; failed technical checks by their id) and stores ONE event per
   graded attempt: the set of groups it hit, its score, whether it was the
   design's first pass and which lessons its prompt carried.
2. A lesson is *active* when its group appeared in at least ``threshold`` of
   the last ``window`` graded attempts (sliding window: when the mistake stops
   coming back, the lesson drops out by itself), at most ``max_active`` of
   them (the most frequent first). A lesson can be forced on / off on the web.
3. ``prompt_block()`` is the text appended to a new design's first prompt:
   only the fixed sentences below, never Gemini's notes about one picture
   (they describe that picture and would mislead ChatGPT on another one).
4. Every event keeps the lessons its prompt carried, so the page compares the
   first-pass QA score of designs without lessons and with them.

State: ``storage/lessons/shared_lessons.json``. On first start the store is
filled from the QA logs already on disk (``storage/jobs/*/qa_run*_try*.json``).
"""
from __future__ import annotations

import copy
import json
import logging
import re
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Lesson:
    id: str
    label: str                    # Vietnamese name shown on the page
    prompt: str                   # the pre-written English reminder added to the prompt
    criteria: tuple[str, ...] = ()  # QA criteria routed here when no keyword group matched
    keywords: str | None = None   # regex on an issue's text: routes it here before its criterion
    checks: tuple[str, ...] = ()  # ids of failed technical checks (services/qa_checks.py)


#: Groups, in keyword priority order (an issue goes to the first group whose
#: keywords match its text, else to the group of its criterion).
LESSONS: tuple[Lesson, ...] = (
    Lesson(
        id="missing_cropped",
        label="Cắt mất / thiếu chi tiết, khung nền",
        keywords=r"cắt mất|bị cắt|mất phần|mất (?:hẳn|toàn bộ)|bỏ mất|thiếu (?:phần|khung|mảng|chi tiết)|"
                 r"cropp?ed|cut off|missing",
        prompt="COMPLETE DESIGN: include the whole print - every element, panel, frame, background block and "
               "edge exactly as on the shirt; never crop, trim or leave anything out.",
    ),
    Lesson(
        id="stroke_outline",
        label="Nét dày hơn / thêm viền, đổ bóng",
        keywords=r"nét[^.;,]{0,20}(?:dày|đậm|to hơn)|dày hơn|đậm hơn|thêm viền|viền (?:đen|trắng|kem) bao|"
                 r"thicker|bolder|added (?:outline|border|shadow)|sticker",
        prompt="STROKES: keep every line and outline at its original thickness and style; never thicken or "
               "bolden strokes and never add outlines, sticker borders or shadows.",
    ),
    Lesson(
        id="colour_fade",
        label="Màu rực / sáng hơn bản in cũ, mờ",
        criteria=("colour_tone_stroke",),
        prompt="COLOURS: copy the real colours of the print, including a faded, muted or vintage look; never "
               "brighten, saturate, darken or 'clean up' colours, and keep light areas light and dark areas dark.",
    ),
    Lesson(
        id="layout_margin",
        label="Sai tỷ lệ / phóng sát mép",
        criteria=("layout_proportion",),
        prompt="LAYOUT: keep the exact relative sizes, positions and spacing of every element as printed; do "
               "not enlarge any part, and keep an empty margin of about 5% on every side (nothing touches the "
               "canvas edge).",
    ),
    Lesson(
        id="negative_space",
        label="Khung tách rời thiếu nền key giữa, lỗ trống bị lấp",
        criteria=("negative_space_background",),
        prompt="NEGATIVE SPACE: separate panels, frames and elements stay separate with the flat key background "
               "between them and inside every counter and gap; never merge them into one solid block or fill a "
               "gap with grey, a shadow or the shirt colour.",
    ),
    Lesson(
        id="text_accuracy",
        label="Chữ sai / thiếu / sai cỡ",
        criteria=("text_accuracy",),
        prompt="TEXT: copy every word letter by letter, including small print, at its original size relative to "
               "the other elements; never invent, drop or 'correct' a character.",
    ),
    Lesson(
        id="edges_specks",
        label="Biên răng cưa / mềm, chấm lẻ, hạt nhiễu",
        criteria=("sharpness_edges",),
        checks=("specks", "soft_edges"),
        prompt="EDGES: crisp, clean edges on every letter and line, and a perfectly flat background with no "
               "grain, noise, specks, dots or halo.",
    ),
)

LESSONS_BY_ID = {lesson.id: lesson for lesson in LESSONS}
_KEYWORD_RE = {lesson.id: re.compile(lesson.keywords, re.IGNORECASE) for lesson in LESSONS if lesson.keywords}
_BY_CRITERION = {c: lesson.id for lesson in LESSONS for c in lesson.criteria}
_BY_CHECK = {c: lesson.id for lesson in LESSONS for c in lesson.checks}

MODES = ("auto", "on", "off")   # auto = by the sliding window; on / off = forced from the page
PROMPT_HEAD = ("LESSONS FROM EARLIER DESIGNS (mistakes the print inspector rejected again and again; general "
               "rules, the photo always wins):")
_EVENTS_MAX = 2000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def classify(result: dict, severities: tuple[str, ...]) -> list[str]:
    """Groups (lesson ids) hit by one graded attempt: issues of the counted
    severities, plus failed technical checks; each group once."""
    found: set[str] = set()
    for issue in result.get("issues") or []:
        if issue.get("severity") not in severities:
            continue
        text = f"{issue.get('where') or ''} {issue.get('problem') or ''}"
        group = next((gid for gid, rx in _KEYWORD_RE.items() if rx.search(text)), None)
        group = group or _BY_CRITERION.get(issue.get("criterion") or "")
        if group:
            found.add(group)
    for check in result.get("checks") or []:
        if not check.get("ok") and check.get("id") in _BY_CHECK:
            found.add(_BY_CHECK[check["id"]])
    return [lesson.id for lesson in LESSONS if lesson.id in found]


def _first_pass_stats(events: list[dict]) -> dict:
    scores = [e["score"] for e in events]
    return {
        "count": len(scores),
        "avgScore": round(sum(scores) / len(scores), 1) if scores else None,
        "passRate": round(100 * sum(e.get("verdict") == "PASS" for e in events) / len(events), 1) if events else None,
    }


class SharedLessons:
    def __init__(self, path: Path, *, window: int = 50, threshold: int = 5, max_active: int = 5,
                 severities: tuple[str, ...] = ("critical", "major"), enabled: bool = True,
                 jobs_dir: Path | None = None) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._severities = tuple(severities)
        self._state = {
            "settings": {"enabled": bool(enabled), "window": int(window), "threshold": int(threshold),
                         "maxActive": int(max_active)},
            "modes": {},
            "events": [],
        }
        if path.is_file():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                self._state["settings"].update(saved.get("settings") or {})
                self._state["modes"] = {k: v for k, v in (saved.get("modes") or {}).items()
                                        if k in LESSONS_BY_ID and v in MODES}
                self._state["events"] = list(saved.get("events") or [])[-_EVENTS_MAX:]
            except (OSError, ValueError) as exc:
                logger.warning("shared lessons: cannot read %s (%s), starting empty", path, exc)
        elif jobs_dir is not None:
            self._backfill(jobs_dir)
            self._save()

    # -- recording ----------------------------------------------------------
    def record(self, job: dict, result: dict) -> dict | None:
        """One event per graded attempt (a re-grade of the same attempt
        replaces its event). Returns the event."""
        if result.get("score") is None:
            return None
        run = int(job.get("run") or 1)
        event = {
            "key": f"{job.get('jobId')}:{run}",
            "jobId": job.get("jobId"),
            "run": run,
            "at": _now(),
            "score": int(result["score"]),
            "verdict": result.get("verdict"),
            "firstPass": not job.get("qaRegenerations"),
            "flow": int(job.get("flow") or 1),
            "groups": classify(result, self._severities),
            "lessons": list(job.get("lessonsApplied") or []),
        }
        with self._lock:
            events = [e for e in self._state["events"] if e.get("key") != event["key"]]
            events.append(event)
            self._state["events"] = events[-_EVENTS_MAX:]
            self._save()
        return event

    def _backfill(self, jobs_dir: Path) -> None:
        """Events from the QA logs already on disk (latest try of each run)."""
        latest: dict[str, dict] = {}
        for file in sorted(jobs_dir.glob("*/qa_run*_try*.json")):
            match = re.fullmatch(r"qa_run(\d+)_try(\d+)\.json", file.name)
            if not match:
                continue
            try:
                data = json.loads(file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            result = data.get("result") or {}
            if result.get("score") is None:
                continue
            run, tried = int(match.group(1)), int(match.group(2))
            key = f"{file.parent.name}:{run}"
            if key in latest and latest[key]["_try"] >= tried:
                continue
            latest[key] = {
                "_try": tried, "key": key, "jobId": file.parent.name, "run": run,
                "at": data.get("at") or _now(), "score": int(result["score"]),
                "verdict": result.get("verdict"), "firstPass": run == 1, "flow": 1,
                "groups": classify(result, self._severities), "lessons": [], "backfill": True,
            }
        events = sorted(latest.values(), key=lambda e: e["at"])
        for e in events:
            e.pop("_try")
        self._state["events"] = events[-_EVENTS_MAX:]
        logger.info("shared lessons: %d graded attempt(s) loaded from the QA logs", len(events))

    # -- deciding -----------------------------------------------------------
    def _window(self) -> list[dict]:
        return self._state["events"][-max(1, int(self._state["settings"]["window"])):]

    def _counts(self) -> dict[str, int]:
        counts = {lesson.id: 0 for lesson in LESSONS}
        for event in self._window():
            for gid in event.get("groups") or []:
                if gid in counts:
                    counts[gid] += 1
        return counts

    def active_ids(self) -> list[str]:
        """Lessons the next first prompt carries: forced on, then automatic
        ones over the threshold (most frequent first), at most maxActive."""
        with self._lock:
            settings = self._state["settings"]
            if not settings["enabled"]:
                return []
            counts = self._counts()
            modes = self._state["modes"]
            forced = [lesson.id for lesson in LESSONS if modes.get(lesson.id) == "on"]
            auto = [lid for lid, n in sorted(counts.items(), key=lambda kv: -kv[1])
                    if modes.get(lid, "auto") == "auto" and n >= settings["threshold"]]
            room = max(0, int(settings["maxActive"]) - len(forced))
            chosen = set(forced + auto[:room])
            return [lesson.id for lesson in LESSONS if lesson.id in chosen]

    def prompt_block(self) -> tuple[str, list[str]]:
        """(text for a new design's first prompt, lesson ids); ("", []) when none."""
        ids = self.active_ids()
        if not ids:
            return "", []
        lines = "\n".join(f"- {LESSONS_BY_ID[i].prompt}" for i in ids)
        return f"{PROMPT_HEAD}\n{lines}", ids

    # -- page ---------------------------------------------------------------
    def set_mode(self, lesson_id: str, mode: str) -> dict:
        if lesson_id not in LESSONS_BY_ID:
            raise KeyError(lesson_id)
        if mode not in MODES:
            raise ValueError(mode)
        with self._lock:
            if mode == "auto":
                self._state["modes"].pop(lesson_id, None)
            else:
                self._state["modes"][lesson_id] = mode
            self._save()
        return self.status()

    def set_settings(self, *, enabled: bool | None = None, window: int | None = None,
                     threshold: int | None = None, max_active: int | None = None) -> dict:
        if window is not None and not 5 <= window <= 500:
            raise ValueError("window")
        if threshold is not None and not 1 <= threshold <= 500:
            raise ValueError("threshold")
        if max_active is not None and not 1 <= max_active <= len(LESSONS):
            raise ValueError("maxActive")
        with self._lock:
            settings = self._state["settings"]
            for key, value in (("enabled", enabled), ("window", window), ("threshold", threshold),
                               ("maxActive", max_active)):
                if value is not None:
                    settings[key] = bool(value) if key == "enabled" else int(value)
            self._save()
        return self.status()

    def status(self) -> dict:
        """Everything the "Bài học chung" panel shows."""
        with self._lock:
            settings = dict(self._state["settings"])
            window = self._window()
            counts = self._counts()
            active = set(self.active_ids())
            modes = dict(self._state["modes"])
            first = [e for e in self._state["events"] if e.get("firstPass")]
            lessons = []
            for lesson in LESSONS:
                mode = modes.get(lesson.id, "auto")
                with_it = [e for e in first if lesson.id in (e.get("lessons") or [])]
                if not settings["enabled"]:
                    state = "disabled"
                elif mode == "off":
                    state = "off"
                elif mode == "on":
                    state = "on"
                elif lesson.id in active:
                    state = "auto_on"
                elif counts[lesson.id] >= settings["threshold"]:
                    state = "auto_capped"  # over the threshold, but maxActive is reached
                else:
                    state = "auto_off"
                lessons.append({
                    **{k: v for k, v in asdict(lesson).items() if k in ("id", "label", "prompt")},
                    "count": counts[lesson.id],
                    "mode": mode,
                    "state": state,
                    "active": lesson.id in active,
                    "firstPassWith": _first_pass_stats(with_it),
                })
            text, _ = self.prompt_block()
            return {
                "settings": settings,
                "severities": list(self._severities),
                "windowSize": len(window),
                "totalEvents": len(self._state["events"]),
                "lessons": lessons,
                "promptBlock": text,
                "firstPass": {
                    "without": _first_pass_stats([e for e in first if not e.get("lessons")]),
                    "with": _first_pass_stats([e for e in first if e.get("lessons")]),
                },
                "recent": copy.deepcopy(window[-10:][::-1]),
            }

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._state, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            tmp.replace(self._path)
        except OSError as exc:
            logger.warning("shared lessons: cannot save %s (%s)", self._path, exc)
