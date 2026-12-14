"""Gemini QA policy: criteria, weights and the strict print-ready rule.

The files go to print almost without a human look, so a design is PASS only
when every rule below holds; anything else is RETRY (ChatGPT extracts it
again with the inspector's fix list, up to the batch's runs) and, after the
last run, FAIL (kept as a warning: "không khuyến nghị in").
"""

from __future__ import annotations

# id → (weight in the overall score, Vietnamese label, minimum score)
CRITERIA: dict[str, tuple[float, str, int]] = {
    "text_accuracy": (0.30, "Chữ, số, ký hiệu", 95),
    "layout_proportion": (0.20, "Bố cục & tỷ lệ", 85),
    "colour_tone_stroke": (0.15, "Màu, sắc độ, độ dày nét", 85),
    "sharpness_edges": (0.15, "Độ sắc nét & biên", 85),
    "negative_space_background": (0.20, "Lỗ trống / vùng âm & nền", 85),
}

PASS_SCORE = 90         # PASS needs an overall score ABOVE this (91–100)
WARN_SCORE = 75         # not passed: 75–90 WARN, < 75 FAIL (badge only; both are retried)
BLOCKING_SEVERITIES = ("critical", "major")  # any such issue blocks PASS, whatever the score

# Technical checks measured by the server on the cut-out design (qa_checks.py).
KEY_RESIDUE_MAX = 0.02      # share of edge pixels still tinted by the chroma key
MIN_COVERAGE = 0.005        # share of visible pixels: below = empty / lost design
SOFT_EDGE_MAX = 0.30        # share of half-transparent pixels among visible ones
SPECKS_WARN = 60            # tiny detached islands (dust / speckles)
UPSCALE_WARN = 1.6          # extra Lanczos enlargement after the AI 4× (blur risk)


def weighted_score(criteria: dict[str, dict]) -> int | None:
    """Overall score from the criteria Gemini graded (None without all of them)."""
    if not all(isinstance((criteria.get(k) or {}).get("score"), (int, float)) for k in CRITERIA):
        return None
    return int(round(sum(criteria[k]["score"] * w for k, (w, _, _) in CRITERIA.items())))


def describe() -> dict:
    """The policy, for the page and the API."""
    return {
        "passScore": PASS_SCORE,
        "warnScore": WARN_SCORE,
        "blockingSeverities": list(BLOCKING_SEVERITIES),
        "criteria": [{"id": k, "label": label, "weight": w, "minScore": floor}
                     for k, (w, label, floor) in CRITERIA.items()],
    }
