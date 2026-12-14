"""Technical checks of a cut-out design before Gemini grades it.

What a picture model cannot measure reliably is measured here, on the RGBA
design (post-processed, before the 4× / print canvas): the export size for
the chosen print provider, an empty result, chroma-key tint left on the
edges, soft (blurred) edges, loose specks and a source too small for the
print size. Each check: ``{id, ok, severity, label, message, fix}``;
severity "critical" blocks PASS, "warn" is only reported (and told to Gemini).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pod_studio.core import qa_policy as policy

AI_SCALE = 4


def _check(cid: str, ok: bool, severity: str, label: str, message: str, fix: str = "") -> dict:
    return {"id": cid, "ok": bool(ok), "severity": "ok" if ok else severity, "label": label,
            "message": message, "fix": "" if ok else fix}


def _key_rgb(key: str | None) -> tuple[int, int, int] | None:
    if not key or not key.startswith("#") or len(key) != 7:
        return None
    return tuple(int(key[i:i + 2], 16) for i in (1, 3, 5))


def run_checks(design_path: Path, print_spec: dict | None, export_size: tuple[int, int] | None,
               chroma_key: str | None) -> dict:
    """Every check of one design; ``ok`` is False when a critical one failed."""
    with Image.open(design_path) as im:
        rgba = np.asarray(im.convert("RGBA"))
    h, w = rgba.shape[:2]
    alpha = rgba[..., 3]
    visible = alpha > 16
    checks = []

    # 1. Export size = the print provider's canvas (MKP / Pressify 4500x5100, Burger 4200x4800).
    if print_spec:
        want = (print_spec["width"], print_spec["height"])
        got = tuple(export_size) if export_size else None
        checks.append(_check(
            "export_size", got == want, "critical", "Kích thước nhà in",
            f"Xuất {got[0]}x{got[1]} px, chuẩn {print_spec['provider']} {print_spec['area']} là {want[0]}x{want[1]} px"
            if got else "Không tính được kích thước xuất",
            f"Re-export at exactly {want[0]}x{want[1]} px."))
        fit = min(want[0] / (w * AI_SCALE), want[1] / (h * AI_SCALE)) if w and h else 0
        checks.append(_check(
            "source_resolution", fit <= policy.UPSCALE_WARN, "warn", "Độ phân giải nguồn",
            f"Design {w}x{h} px: sau AI 4× còn phải phóng thêm {fit:.2f}× bằng Lanczos để đủ khổ",
            "Draw the design larger, filling the frame (about 5% margin), with crisp details."))

    # 2. Something was extracted at all.
    coverage = float(visible.mean()) if visible.size else 0.0
    checks.append(_check(
        "coverage", coverage >= policy.MIN_COVERAGE, "critical", "Nội dung design",
        f"Phần có hình chiếm {coverage * 100:.2f}% ảnh",
        "The design is missing: redraw the full print from the photo."))
    if coverage < policy.MIN_COVERAGE:
        return {"ok": False, "checks": checks, "size": [w, h]}

    # 3. Chroma-key tint left on the edges (the key colour itself on half-transparent pixels).
    key = _key_rgb(chroma_key)
    edge = (alpha > 24) & (alpha < 250)
    if key is not None and edge.sum() >= 50:
        rgb = rgba[..., :3].astype(np.int16)
        high = [i for i in range(3) if key[i] > 128]
        low = [i for i in range(3) if key[i] <= 128]
        tint = rgb[..., high].min(axis=-1) - rgb[..., low].max(axis=-1) > 90
        share = float((tint & edge).sum() / edge.sum())
        checks.append(_check(
            "key_residue", share <= policy.KEY_RESIDUE_MAX, "critical", "Viền sót màu nền",
            f"{share * 100:.1f}% điểm ảnh ở biên còn ánh màu nền {chroma_key}",
            f"Keep every edge clean against the {chroma_key} background: no {chroma_key}-tinted halo, "
            "no anti-aliasing blended with the background colour inside the artwork."))

    # 4. Soft / blurred edges: too many half-transparent pixels.
    soft = float(((alpha > 16) & (alpha < 240)).sum() / max(1, visible.sum()))
    checks.append(_check(
        "soft_edges", soft <= policy.SOFT_EDGE_MAX, "warn", "Độ sắc của biên",
        f"{soft * 100:.1f}% điểm ảnh có hình là bán trong suốt (biên mờ)",
        "Draw crisp, sharp edges and strokes: no blur, no glow, no feathered outlines."))

    # 5. Loose specks (tiny detached islands): dust / grain the print may not have.
    count, _, stats, _ = cv2.connectedComponentsWithStats((alpha > 128).astype(np.uint8), connectivity=8)
    tiny = max(4, int(w * h * 0.00002))
    specks = int((stats[1:, cv2.CC_STAT_AREA] <= tiny).sum()) if count > 1 else 0
    checks.append(_check(
        "specks", specks <= policy.SPECKS_WARN, "warn", "Hạt / vết bẩn lẻ",
        f"{specks} chấm rời rất nhỏ (≤ {tiny} px)",
        "Do not add grain, speckles or dust: keep only the wear that is really printed on the shirt."))

    ok = not any(c["severity"] == "critical" for c in checks)
    return {"ok": ok, "checks": checks, "size": [w, h]}


def summary_for_gemini(result: dict | None) -> str:
    """The measurements as one line of the QA prompt."""
    if not result:
        return ""
    parts = [f"{c['label']}: {'OK' if c['ok'] else ('FAILED' if c['severity'] == 'critical' else 'WARNING')} "
             f"({c['message']})" for c in result.get("checks", [])]
    return "; ".join(parts)
