"""Print providers (nhà in) and their print areas (vùng in): export canvas sizes.

One place to maintain: add a provider, or an area to a provider, here and it
appears in the web app (``GET /api/print-providers``), is accepted by the API
and is used when the design is exported.

Each design is fitted into the canvas of its provider + area: aspect ratio
kept (never stretched), centred, resampled with Lanczos, transparent around
it, PNG 300 DPI.
"""

from __future__ import annotations

from pod_studio.core.errors import AppError

#: Labels of the print areas, shared by every provider.
AREA_LABELS: dict[str, str] = {
    "front": "Front (mặt trước)",
    "back": "Back (mặt sau)",
}

#: provider id -> {"label", "areas": {area id -> (width, height) px}}
PRINT_PROVIDERS: dict[str, dict] = {
    "MKP": {
        "label": "MKP",
        "areas": {"front": (4500, 5100), "back": (4500, 5100)},
    },
    "Pressify": {
        "label": "Pressify",
        "areas": {"front": (4500, 5100), "back": (4500, 5100)},
    },
    "Burger": {
        "label": "Burger",
        "areas": {"front": (4200, 4800), "back": (4200, 4800)},
    },
}

DEFAULT_PROVIDER = "MKP"
DEFAULT_AREA = "front"
EXPORT_DPI = 300


def print_spec(provider: str | None = None, area: str | None = None) -> dict:
    """``{"provider", "area", "width", "height"}`` for a provider + area
    (defaults when omitted). Unknown values raise a 400."""
    provider = provider or DEFAULT_PROVIDER
    area = (area or DEFAULT_AREA).lower()
    entry = PRINT_PROVIDERS.get(provider)
    if entry is None:
        raise AppError("invalid_print_provider", f"Nhà in không hợp lệ: {provider}.", 400,
                       detail={"allowed": list(PRINT_PROVIDERS)})
    size = entry["areas"].get(area)
    if size is None:
        raise AppError("invalid_print_area", f"{entry['label']} không có vùng in '{area}'.", 400,
                       detail={"allowed": list(entry["areas"])})
    width, height = size
    return {"provider": provider, "area": area, "width": width, "height": height}


def catalog() -> dict:
    """What the web app shows in its drop-downs."""
    return {
        "defaultProvider": DEFAULT_PROVIDER,
        "defaultArea": DEFAULT_AREA,
        "dpi": EXPORT_DPI,
        "providers": [
            {
                "id": pid,
                "label": entry["label"],
                "areas": [
                    {"id": aid, "label": AREA_LABELS.get(aid, aid), "width": w, "height": h}
                    for aid, (w, h) in entry["areas"].items()
                ],
            }
            for pid, entry in PRINT_PROVIDERS.items()
        ],
    }
