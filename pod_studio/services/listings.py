"""Listing jobs: product photos + SEO made by the ChatGPT worker tabs from a
finished design (two independent flows under each design card).

* ``LISTING_AUTO_CLONE`` (flow 1): Image 1 = the design PNG, Image 2 = the
  original mockup. ChatGPT keeps the print 100 %, learns garment type, fabric
  colour and style from the mockup and shoots a new product photo.
* ``LISTING_CUSTOM`` (flow 2): the design PNG + one combination of garment /
  colour / brand / style / scene chosen in the web app.
* ``LISTING_SCRAPE`` (mode "Tạo listing dựa trên Data cào"): only the uploaded
  product photo — no design extraction, no QA. ChatGPT studies the product and
  makes one similar listing (new mockup photo + title, 3 tags, description).

The image prompt itself asks ChatGPT to write, right under the image, one
JSON block: 1 title (≤ 140 chars), exactly 3 tags and a 2–3 sentence
description (``SEO_JSON_INSTRUCTIONS``). The extension sends image + SEO
together; if the JSON is missing it asks again in the same chat
(``SEO_PROMPT``), then as a last resort a separate SEO-only job shows
ChatGPT the finished photo (``SEO_IMAGE_PROMPT``).

Listing jobs share the ChatGPT worker tabs with design extraction but are
handed out only when no design job is waiting (``next-job``), so the design
flow is never held up. One JSON file per listing in ``storage/listings``;
the generated image is ``<resultId>.png`` in the output directory.
"""

from __future__ import annotations

import copy
import itertools
import json
import random
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from pod_studio.core.errors import AppError

LISTING_AUTO = "LISTING_AUTO_CLONE"
LISTING_CUSTOM = "LISTING_CUSTOM"
LISTING_SCRAPE = "LISTING_SCRAPE"
KINDS = (LISTING_AUTO, LISTING_CUSTOM, LISTING_SCRAPE)

PENDING, PROCESSING, COMPLETED, FAILED = "PENDING", "PROCESSING", "COMPLETED", "FAILED"
MAX_RETRIES = 2
TIMEOUT_SECONDS = 510          # image + full answer + SEO (+ reminder); the extension gives up at 480 s
SEO_TIMEOUT_SECONDS = 300      # SEO-only job
MAX_VARIANTS = 30              # per request

# ---- variant options (labels shown in the web app → words for ChatGPT) --------
GARMENTS = {
    "T-Shirt": "classic crew-neck short-sleeve t-shirt",
    "Sweatshirt": "crew-neck fleece sweatshirt",
    "Hoodie": "pullover hoodie with hood and kangaroo pocket",
    "Tank Top": "sleeveless tank top",
    "Long Sleeve": "long-sleeve crew-neck t-shirt",
}
COLORS = {
    "Black": "#111111", "White": "#FFFFFF", "Navy": "#1F2A44", "Gray": "#9CA3AF", "Yellow": "#F6D55C",
    "Sand / Cream": "#E8DCC4", "Forest Green": "#2F4F3A", "Maroon": "#6B1F2A", "Light Pink": "#F4C6CF",
    "Washed Charcoal": "#4A4A4A",
}
COLOR_WORDS = {"Sand / Cream": "sand / cream", "Washed Charcoal": "garment-dyed washed charcoal"}
BRANDS = {
    "Gildan": "Gildan 5000 / 18000 style: classic regular fit, medium-weight cotton, ribbed collar",
    "Comfort Colors": "Comfort Colors 1717 style: garment-dyed, relaxed boxy fit, soft vintage washed fabric",
    "Bella+Canvas": "Bella+Canvas 3001 style: modern retail fit, lightweight soft ring-spun cotton",
    "Champion": "Champion style: heavyweight athletic fit, sturdy thick fabric",
}
STYLES = {
    "Vintage": "vintage look: warm film tones, slightly faded, nostalgic props",
    "Retro": "retro look: bold 70s / 80s colours and props",
    "Dễ thương": "cute look: soft pastel colours, cozy and playful props",
    "Basic": "basic clean catalogue look, simple neutral setting",
    "Streetwear": "urban streetwear look: city / concrete textures, edgy styling",
    "Minimalist": "minimalist look: lots of negative space, neutral tones, very few props",
}
SCENES = {
    "Áo treo": "the garment hanging on a wooden hanger against a wall",
    "Nền gạch": "the garment shown in front of an exposed brick wall",
    "Trải thảm": "flat lay of the garment on a cozy rug with a few small props",
    "Áo gấp": "the garment neatly folded on a table with a few props",
    "Người mẫu mặc": "the garment worn by a model (natural pose, half-body shot)",
}
CATEGORIES = {"garment": GARMENTS, "color": COLORS, "brand": BRANDS, "style": STYLES, "scene": SCENES}

# Shared by both flows: the answer must be a brand-new product photo, never
# the uploaded design (the extension used to pick the echoed upload).
MOCKUP_RULES = (
    "IMPORTANT — the output must be a brand-new generated image: a complete product MOCKUP photo of the whole "
    "garment with the design printed on it, either on a clean studio background or worn naturally by a model. "
    "Sharp and in focus. The print sits directly on the fabric: no white box, no border, no sticker edge and no "
    "checkerboard / transparency pattern around the design. Never return the design image (or any attached "
    "image) by itself or unchanged."
)

AUTO_PROMPT = (
    "Image 1 is a print-ready design (PNG with a transparent background). Image 2 is the original product photo.\n"
    "Create ONE NEW photorealistic e-commerce product photo:\n"
    "- Learn from Image 2 the exact garment type, fabric colour, fit and overall style / mood.\n"
    "- Print the design from Image 1 on the front of the garment EXACTLY as it is: keep 100% of the artwork, "
    "text, colours and proportions. Do not redraw, restyle, crop, recolour or add anything to the design.\n"
    "- Make it clearly a different shot from Image 2: a different camera angle, different fabric folds, and a "
    "different background and props around the garment. Do not copy Image 2's composition.\n"
    "- Natural lighting, the print sharp and realistic on the fabric, no watermark, no extra text or logos.\n"
    + MOCKUP_RULES
)

MAX_TAGS = 3
TITLE_MAX_CHARS = 140
# The JSON every listing answer must contain (placeholders "..." are never a
# real answer: parse_seo ignores a block whose title is still "...").
SEO_JSON_SHAPE = '{"title": "...", "tags": ["...", "...", "..."], "description": "..."}'
SEO_FIELD_RULES = (
    "- title: ONE SEO product title in English that attracts buyers, at most 140 characters, "
    "most important keywords first.\n"
    "- tags: EXACTLY 3 tags, the 3 most relevant search keywords for this product, lowercase.\n"
    "- description: 2-3 short sentences in English about the fabric of the garment, the style of the "
    "printed design and the fit."
)
SEO_JSON_INSTRUCTIONS = (
    "\n\nAfter the image is generated, write right below it ONE JSON block (in a ```json code block) "
    f"with exactly this structure and nothing else:\n{SEO_JSON_SHAPE}\n{SEO_FIELD_RULES}"
)
SEO_RULES = (
    "Reply with ONLY one JSON object in a ```json code block, nothing before or after it, no image, "
    f"with exactly this structure:\n{SEO_JSON_SHAPE}\n{SEO_FIELD_RULES}"
)
SEO_PROMPT = "Now write the Etsy / Amazon listing for exactly this product. " + SEO_RULES
SEO_IMAGE_PROMPT = (
    "The attached image is a product photo of a print-on-demand apparel listing. Look at the printed design and "
    "the garment, then write its Etsy / Amazon listing. " + SEO_RULES
)
SEO_MAX_ATTEMPTS = 3

# ---- "Tạo listing dựa trên Data cào": 1 product photo → 1 similar listing ----
# Data cào mockups: ChatGPT chooses the shot and the setting freely. These are
# only examples; a few of them, shuffled, go with every new image (also on
# "↻ Tạo lại") so the listings do not all look alike — never a fixed list.
SCRAPE_IDEAS = (
    "hanging naturally on a simple wooden hanger against a plain light wall or door",
    "laid flat on a light wood floor, a minimal concrete floor or a neutral rug, shot from above",
    "laid casually on softly wrinkled linen bedding or over a plain fabric chair or sofa",
    "neatly folded or laid on a raw wood tabletop, bench or shelf",
    "draped over the back of a simple wooden chair",
    "hanging from a hook, peg or clothes rail by a sunny window",
    "laid on a plain cotton blanket or throw in a bright room",
    "folded on a clean windowsill or a minimal dresser top",
)
SCRAPE_IDEAS_PER_IMAGE = 3


def scrape_prompt(ideas: list[str] | tuple[str, ...] | None = None) -> str:
    """The Data cào image prompt; ``ideas``: example shots shown to ChatGPT
    (a random few per image), never a limit."""
    ideas = list(ideas or SCRAPE_IDEAS[:SCRAPE_IDEAS_PER_IMAGE])
    examples = "; ".join(ideas)
    return (
        "The attached image is a product photo taken from a best-selling marketplace listing (scraped data). "
        "First study it carefully: the product type and cut (t-shirt, sweatshirt, hoodie...), its exact colour and "
        "material, the printed artwork and every word of its text, the style (vintage, retro, cute, minimalist...).\n"
        "Then create ONE NEW product photo of the SAME product for my own listing.\n"
        "KEEP EXACTLY: the same product type, cut and colour, and the same printed artwork and text - every word "
        "spelled exactly, same colours, size, placement and proportions; nothing added or removed. Remove any "
        "watermark, shop logo, price tag, badge or text overlay of the original listing.\n"
        "SHOT AND SETTING - your free choice: invent a fresh, natural way to present the product in a simple, clean, "
        "uncluttered real-life setting that makes it stand out, different from the attached photo. For example (only "
        f"ideas, not a limit - feel free to pick something else): {examples}. Keep the background simple and calm, "
        "with few or no props.\n"
        "LOOK - a real photo, not AI: it must look like an everyday photo taken with a phone or a regular camera by a "
        "real seller - true-to-life colours, natural depth of field, a slight real-camera grain and small natural "
        "imperfections. Never a 3D render, illustration or CGI look; no glossy, plastic-smooth or airbrushed "
        "surfaces, no fake studio glow, no perfectly symmetrical folds.\n"
        "FABRIC: natural material with visible weave texture and soft creases or folds. The print sits in the "
        "fabric like real ink: it follows the curves, folds and wrinkles and takes the same light and shadow as "
        "the fabric around it - never a flat sticker pasted on top.\n"
        "LIGHT: natural, harmonious daylight with soft, realistic shadows; no harsh flash, no coloured light.\n"
        "IMPORTANT - the output must be a brand-new generated photo of the whole product, sharp and in focus. Never "
        "return the attached image by itself or unchanged, and do not copy its composition or background."
    )


SCRAPE_PROMPT = scrape_prompt()


def pick_ideas() -> list[str]:
    """A random few example shots for the next image."""
    return random.sample(SCRAPE_IDEAS, SCRAPE_IDEAS_PER_IMAGE)


SCRAPE_FIELD_RULES = (
    "- title: ONE SEO product title in English in the style of a best-selling Etsy / Amazon listing for this kind "
    "of product, at most 140 characters, most important keywords first (product type, theme of the artwork, style, "
    "who it is for). Never copy a brand or shop name.\n"
    "- tags: EXACTLY 3 tags, the 3 most relevant search keywords buyers would type for this product, lowercase.\n"
    "- description: 3-4 complete sentences in English: what the product is, the printed design and its theme, the "
    "material / fit or feel, and who it is a great gift for. Start with a capital letter and end every sentence "
    "with a full stop."
)
SCRAPE_JSON_INSTRUCTIONS = (
    "\n\nAfter the image is generated, write right below it ONE JSON block (in a ```json code block) "
    f"with exactly this structure and nothing else:\n{SEO_JSON_SHAPE}\n{SCRAPE_FIELD_RULES}"
)
SCRAPE_SEO_RULES = (
    "Reply with ONLY one JSON object in a ```json code block, nothing before or after it, no image, "
    f"with exactly this structure:\n{SEO_JSON_SHAPE}\n{SCRAPE_FIELD_RULES}"
)
SCRAPE_SEO_PROMPT = "Now write the Etsy / Amazon listing for exactly this product. " + SCRAPE_SEO_RULES
SCRAPE_SEO_IMAGE_PROMPT = (
    "The attached image is a product photo for a print-on-demand listing. Look at the product and its printed "
    "design, then write its Etsy / Amazon listing. " + SCRAPE_SEO_RULES
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _age_seconds(iso: str) -> float:
    try:
        then = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    return (datetime.now(timezone.utc) - then).total_seconds()


def _clean_label(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:40]


def normalize_variant(raw: dict) -> dict:
    """One combination; unknown garments are free text (the "Thêm" box)."""
    variant = {}
    for key, options in CATEGORIES.items():
        value = _clean_label((raw or {}).get(key) or "")
        if not value:
            variant[key] = None
            continue
        if key != "garment" and value not in options:
            raise AppError("invalid_variant", f"Giá trị '{value}' không hợp lệ cho {key}.", 400)
        variant[key] = value
    if not variant["garment"] or not variant["color"]:
        raise AppError("invalid_variant", "Mỗi biến thể cần ít nhất Loại áo và Màu áo.", 400)
    return variant


def expand_choices(choices: dict) -> list[dict]:
    """Every combination of the ticked options (an empty category = not set)."""
    lists = []
    for key in CATEGORIES:
        values = [_clean_label(v) for v in (choices or {}).get(key) or [] if _clean_label(v)]
        lists.append(list(dict.fromkeys(values)) or [None])
    combos = [dict(zip(CATEGORIES, combo)) for combo in itertools.product(*lists)]
    if len(combos) > MAX_VARIANTS:
        raise AppError("too_many_variants", f"Tối đa {MAX_VARIANTS} biến thể mỗi lần (đang chọn {len(combos)}).", 400)
    return [normalize_variant(c) for c in combos]


def variant_label(variant: dict | None) -> str:
    if not variant:
        return "Auto-Clone"
    return " · ".join(v for v in (variant.get(k) for k in CATEGORIES) if v)


def custom_prompt(variant: dict) -> str:
    garment = GARMENTS.get(variant["garment"], variant["garment"])
    colour = COLOR_WORDS.get(variant["color"], variant["color"].lower())
    lines = [
        "The attached image is a print-ready design (PNG with a transparent background).",
        f"Create ONE NEW photorealistic e-commerce product mockup photo of a {colour} {garment}.",
    ]
    if variant.get("brand"):
        lines.append(f"Garment blank: {BRANDS[variant['brand']]}.")
    if variant.get("style"):
        lines.append(f"Photo style: {STYLES[variant['style']]}.")
    if variant.get("scene"):
        lines.append(f"Presentation: {SCENES[variant['scene']]}.")
    lines += [
        "Print the design on the front of the garment EXACTLY as it is: keep 100% of the artwork, text, colours "
        "and proportions. Do not redraw, restyle, crop, recolour or add anything to the design.",
        "Natural lighting, the print sharp and realistic on the fabric, no watermark, no extra text or logos.",
        MOCKUP_RULES,
    ]
    return "\n".join(lines) + SEO_JSON_INSTRUCTIONS


def seo_prompt(variant: dict | None) -> str:
    if not variant:
        return SEO_PROMPT
    garment = variant["garment"]
    return f"{SEO_PROMPT} The product is a {variant['color']} {variant.get('brand') or ''} {garment}.".replace("  ", " ")


def _prompts_for(kind: str, variant: dict | None, ideas: list[str] | None = None) -> dict:
    """Image prompt (with the SEO JSON block asked under the image) + fallback SEO prompt."""
    if kind == LISTING_AUTO:
        return {"prompt": AUTO_PROMPT + SEO_JSON_INSTRUCTIONS, "seoPrompt": seo_prompt(None)}
    if kind == LISTING_SCRAPE:
        return {"prompt": scrape_prompt(ideas) + SCRAPE_JSON_INSTRUCTIONS,
                "seoPrompt": SCRAPE_SEO_PROMPT}
    return {"prompt": custom_prompt(variant), "seoPrompt": seo_prompt(variant)}


def parse_seo(text: str) -> dict | None:
    """The last {...} with a "title" in ChatGPT's answer, cleaned up."""
    text = (text or "").replace("```json", "```")
    text = re.sub("[\u201c\u201d\u201e\u2033]", '"', text)
    blocks, depth, start = [], 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                blocks.append(text[start:i + 1])
    for block in reversed(blocks):
        data = None
        for attempt in (block, re.sub(r",\s*([}\]])", r"\1", block)):
            try:
                data = json.loads(attempt, strict=False)  # raw line breaks inside strings
                break
            except ValueError:
                continue
        if isinstance(data, dict) and _real_title(data.get("title")):
            return clean_seo(data)
    return None


def _real_title(title: object) -> bool:
    """A filled-in title, not the "..." placeholder of the prompt's template."""
    text = str(title or "").strip()
    return bool(text) and text.strip(".… ") != ""


def _cut_title(title: str, limit: int = 140) -> str:
    title = re.sub(r"\s+", " ", title).strip()
    if len(title) <= limit:
        return title
    return title[:limit].rsplit(" ", 1)[0].rstrip(" ,|-")


def clean_seo(data: dict) -> dict:
    tags = data.get("tags") or []
    if isinstance(tags, str):
        tags = tags.split(",")
    tags = [re.sub(r"\s+", " ", str(t).replace("#", "")).strip()[:40] for t in tags]
    tags = [t.lower() for t in tags if t and t.strip(".… ")]
    return {
        "title": _cut_title(str(data.get("title") or ""), TITLE_MAX_CHARS),
        "tags": list(dict.fromkeys(tags))[:MAX_TAGS],
        "description": tidy_description(data.get("description")),
    }


DESCRIPTION_MAX_CHARS = 2000


def tidy_description(value: object) -> str:
    """Whole text (line breaks kept): every sentence starts with a capital letter and the
    text ends on a whole sentence with its full stop (never cut mid-word)."""
    text = str(value or "").replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)                   # tidy spaces, keep line breaks
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip().strip('"').strip()
    if not text:
        return ""
    if len(text) > DESCRIPTION_MAX_CHARS:
        head = text[:DESCRIPTION_MAX_CHARS]
        end = max(head.rfind(p) for p in (". ", "! ", "? ", ".\n", "!\n", "?\n"))
        text = head[: end + 1] if end > 0 else head.rsplit(" ", 1)[0]
    text = re.sub(r"(^|[.!?]\s+)([a-zà-ỹ])", lambda m: m.group(1) + m.group(2).upper(), text)
    text = text.rstrip(" ,;:-–—")
    if text and text[-1] not in ".!?…":
        text += "."
    return text


class ListingStore:
    def __init__(self, root: Path, output_dir: Path) -> None:
        self._root = root
        self._output_dir = output_dir
        self._lock = threading.RLock()
        self._items: dict[str, dict] = {}
        root.mkdir(parents=True, exist_ok=True)
        for path in root.glob("*.json"):
            try:
                item = json.loads(path.read_text("utf-8"))
                self._items[item["listingId"]] = item
            except (OSError, ValueError, KeyError):
                continue

    # -- helpers -------------------------------------------------------------
    def _write(self, item: dict) -> None:
        item["updatedAt"] = _now()
        path = self._root / f"{item['listingId']}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(item, ensure_ascii=False, indent=1), "utf-8")
        tmp.replace(path)

    def _get(self, listing_id: str) -> dict:
        item = self._items.get(listing_id)
        if not item:
            raise AppError("listing_not_found", "Không tìm thấy listing.", 404)
        return item

    def has(self, listing_id: str) -> bool:
        return listing_id in self._items

    def image_path(self, item: dict) -> Path | None:
        result = item.get("result") or {}
        return self._output_dir / f"{result['id']}.png" if result.get("id") else None

    @staticmethod
    def public(item: dict) -> dict:
        data = copy.deepcopy(item)
        result = data.get("result")
        if result:
            result["url"] = f"/api/listings/{item['listingId']}/image?v={result['id'][:8]}"
        data["label"] = variant_label(item.get("variant"))
        return data

    # -- creation ------------------------------------------------------------
    def create(self, design: dict, kind: str, variant: dict | None = None) -> dict:
        if kind not in KINDS:
            raise AppError("invalid_kind", "kind phải là LISTING_AUTO_CLONE, LISTING_CUSTOM hoặc LISTING_SCRAPE.", 400)
        now = _now()
        item = {
            "listingId": uuid.uuid4().hex,
            "designJobId": design["jobId"],
            "batchId": design.get("batchId"),
            "fileName": (design.get("image") or {}).get("filename") or "",
            "kind": kind,
            "variant": variant if kind == LISTING_CUSTOM else None,
            "status": PENDING,
            **_prompts_for(kind, variant),
            "workerId": None,
            "attempts": 0,
            "retries": 0,
            "result": None,
            "seo": {"title": "", "tags": [], "description": ""},
            "seoFound": False,
            "seoEdited": False,
            "seoStatus": "NONE",       # NONE → (image done) DONE | PENDING → PROCESSING → DONE | FAILED
            "seoAttempts": 0,
            "seoStartedAt": None,
            "error": None,
            "createdAt": now,
            "startedAt": None,
            "completedAt": None,
        }
        with self._lock:
            self._items[item["listingId"]] = item
            self._write(item)
        return self.public(item)

    def for_design(self, design_id: str) -> list[dict]:
        with self._lock:
            items = [i for i in self._items.values() if i["designJobId"] == design_id]
        return [self.public(i) for i in sorted(items, key=lambda i: i["createdAt"])]

    def auto_for(self, design_id: str, kind: str = LISTING_AUTO) -> dict | None:
        with self._lock:
            return next((i for i in self._items.values()
                         if i["designJobId"] == design_id and i["kind"] == kind), None)

    def scrape_for(self, design_id: str) -> dict | None:
        return self.auto_for(design_id, LISTING_SCRAPE)

    def get(self, listing_id: str) -> dict:
        with self._lock:
            return self.public(self._get(listing_id))

    def raw(self, listing_id: str) -> dict:
        with self._lock:
            return copy.deepcopy(self._get(listing_id))

    def pending_count(self) -> int:
        with self._lock:
            return sum(1 for i in self._items.values()
                       if i["status"] == PENDING or (i["status"] == COMPLETED and i.get("seoStatus") == PENDING))

    # -- worker side -----------------------------------------------------------
    def claim_next(self, worker_id: str) -> dict | None:
        """The oldest listing image to make; else the oldest SEO to write
        (``phase`` "image" or "seo" in the returned copy)."""
        with self._lock:
            waiting = sorted((i for i in self._items.values() if i["status"] == PENDING), key=lambda i: i["createdAt"])
            if waiting:
                item = waiting[0]
                # Always the current prompts (items saved by an older version keep old ones on disk).
                if item["kind"] == LISTING_SCRAPE:
                    # Every new image (retry or "↻ Tạo lại") gets other example shots: varied, never fixed.
                    item["sceneIdeas"] = pick_ideas()
                item.update(_prompts_for(item["kind"], item.get("variant"), item.get("sceneIdeas")))
                item.update(status=PROCESSING, workerId=worker_id, startedAt=_now(), attempts=item["attempts"] + 1)
                self._write(item)
                return {**copy.deepcopy(item), "phase": "image"}
            seo = sorted((i for i in self._items.values() if i["status"] == COMPLETED and i.get("seoStatus") == PENDING),
                         key=lambda i: i.get("completedAt") or "")
            if seo:
                item = seo[0]
                item.update(seoStatus="PROCESSING", workerId=worker_id, seoStartedAt=_now(),
                            seoAttempts=item.get("seoAttempts", 0) + 1)
                self._write(item)
                return {**copy.deepcopy(item), "phase": "seo"}
            return None

    def seo_prompt_for(self, item: dict) -> str:
        if item.get("kind") == LISTING_SCRAPE:
            return SCRAPE_SEO_IMAGE_PROMPT
        variant = item.get("variant")
        if variant:
            return (f"{SEO_IMAGE_PROMPT} The product is a {variant['color']} "
                    f"{(variant.get('brand') or '') + ' ' if variant.get('brand') else ''}{variant['garment']}.")
        return SEO_IMAGE_PROMPT

    def seo_busy(self, listing_id: str) -> bool:
        with self._lock:
            item = self._items.get(listing_id)
            return bool(item) and item["status"] == COMPLETED and item.get("seoStatus") == "PROCESSING"

    def complete_seo(self, listing_id: str, text: str | None, worker_id: str | None, error: str | None = None) -> dict:
        """Answer of an SEO-only job (the listing photo + SEO prompt)."""
        with self._lock:
            item = self._get(listing_id)
            if item.get("seoStatus") != "PROCESSING":
                raise AppError("invalid_listing_state", "SEO của listing này không ở trạng thái đang viết.", 409)
            if worker_id and item.get("workerId") and worker_id != item["workerId"]:
                raise AppError("wrong_worker", "Listing này đang được tab khác xử lý.", 409)
            item["workerId"] = None
            seo = None if error else parse_seo(text or "")
            if seo:
                if not item.get("seoEdited"):
                    item["seo"] = seo
                item.update(seoStatus="DONE", seoFound=True, error=None)
            else:
                item["seoRaw"] = (text or "")[:4000] or None
                failed = item.get("seoAttempts", 0) >= SEO_MAX_ATTEMPTS
                item.update(seoStatus="FAILED" if failed else PENDING,
                            error=f"SEO: {error or 'ChatGPT không trả JSON'}"[:500] if failed else None)
            self._write(item)
            return self.public(item)

    def rewrite_seo(self, listing_id: str) -> dict:
        """"Viết lại SEO": ChatGPT looks at the listing photo again."""
        with self._lock:
            item = self._get(listing_id)
            if item["status"] != COMPLETED:
                raise AppError("listing_not_ready", "Listing chưa có ảnh.", 409)
            if item.get("seoStatus") not in ("PENDING", "PROCESSING"):
                item.update(seoStatus=PENDING, seoAttempts=0, seoEdited=False, error=None)
                self._write(item)
            return self.public(item)

    def _assert_owner(self, item: dict, worker_id: str | None) -> None:
        if item["status"] != PROCESSING:
            raise AppError("invalid_listing_state", f"Listing không ở trạng thái đang tạo ({item['status']}).", 409)
        if worker_id and item.get("workerId") and worker_id != item["workerId"]:
            raise AppError("wrong_worker", "Listing này đang được tab khác xử lý.", 409)

    def complete(self, listing_id: str, png: bytes, size: tuple[int, int], worker_id: str | None, text: str | None) -> dict:
        """Accepted from whichever tab delivers — also late (requeued, failed,
        or sent with the 📤 button after an extension reload)."""
        with self._lock:
            item = self._get(listing_id)
            old = self.image_path(item)
            result_id = uuid.uuid4().hex
            (self._output_dir / f"{result_id}.png").write_bytes(png)
            item["result"] = {"id": result_id, "width": size[0], "height": size[1]}
            seo = parse_seo(text or "")
            item["seoFound"] = bool(seo)
            item["seoRaw"] = (text or "")[:4000] or None
            if seo and not item.get("seoEdited"):
                item["seo"] = seo
            # No SEO in the answer: a separate job shows ChatGPT the photo
            # and asks again, so the fields always get filled in.
            item.update(seoStatus="DONE" if seo or item.get("seoEdited") else PENDING, seoAttempts=0)
            item.update(status=COMPLETED, workerId=None, error=None, completedAt=_now())
            self._write(item)
            if old and old.is_file():
                old.unlink(missing_ok=True)
            return self.public(item)

    def fail(self, listing_id: str, error: str, worker_id: str | None) -> dict:
        with self._lock:
            item = self._get(listing_id)
            self._assert_owner(item, worker_id)
            self._requeue_or_fail(item, error)
            self._write(item)
            return self.public(item)

    def _requeue_or_fail(self, item: dict, error: str) -> None:
        item.update(workerId=None, error=str(error)[:500])
        if item["retries"] < MAX_RETRIES:
            item["retries"] += 1
            item["status"] = PENDING
        else:
            item["status"] = FAILED

    def release(self, listing_id: str, worker_id: str | None, reason: str) -> dict:
        with self._lock:
            item = self._get(listing_id)
            if item["status"] == COMPLETED and item.get("seoStatus") == "PROCESSING":
                item.update(seoStatus=PENDING, workerId=None, seoAttempts=max(0, item.get("seoAttempts", 1) - 1))
                self._write(item)
                return self.public(item)
            self._assert_owner(item, worker_id)
            item.update(status=PENDING, workerId=None, error=str(reason)[:500])
            self._write(item)
            return self.public(item)

    def release_profile(self, profile_id: str, reason: str) -> list[str]:
        prefix = f"{profile_id}-"
        released = []
        with self._lock:
            for item in self._items.values():
                if not str(item.get("workerId") or "").startswith(prefix):
                    continue
                if item["status"] == PROCESSING:
                    item.update(status=PENDING, workerId=None, error=reason[:500])
                elif item["status"] == COMPLETED and item.get("seoStatus") == "PROCESSING":
                    item.update(seoStatus=PENDING, workerId=None, seoAttempts=max(0, item.get("seoAttempts", 1) - 1))
                else:
                    continue
                self._write(item)
                released.append(item["listingId"])
        return released

    def recover_stale(self) -> list[str]:
        changed = []
        with self._lock:
            for item in self._items.values():
                if item["status"] == PROCESSING and item.get("startedAt") and _age_seconds(item["startedAt"]) > TIMEOUT_SECONDS:
                    self._requeue_or_fail(item, f"Tab {item.get('workerId') or '?'} không trả kết quả sau {TIMEOUT_SECONDS}s")
                    self._write(item)
                    changed.append(item["listingId"])
                elif (item["status"] == COMPLETED and item.get("seoStatus") == "PROCESSING" and item.get("seoStartedAt")
                      and _age_seconds(item["seoStartedAt"]) > SEO_TIMEOUT_SECONDS):
                    failed = item.get("seoAttempts", 0) >= SEO_MAX_ATTEMPTS
                    item.update(seoStatus="FAILED" if failed else PENDING, workerId=None)
                    self._write(item)
                    changed.append(item["listingId"])
        return changed

    # -- user side ---------------------------------------------------------------
    def rerun(self, listing_id: str) -> dict:
        """A new version: back to the queue; the current image stays shown
        until the new one is there."""
        with self._lock:
            item = self._get(listing_id)
            if item["status"] in (PENDING, PROCESSING):
                return self.public(item)
            item.update(status=PENDING, error=None, retries=0, workerId=None, seoStatus="NONE")
            self._write(item)
            return self.public(item)

    def update_seo(self, listing_id: str, seo: dict) -> dict:
        with self._lock:
            item = self._get(listing_id)
            item["seo"] = clean_seo({**item["seo"], **{k: v for k, v in seo.items() if v is not None}})
            item["seoEdited"] = True
            if item.get("seoStatus") in (PENDING, "FAILED"):
                item["seoStatus"] = "DONE"  # written by hand: no need to ask ChatGPT
            self._write(item)
            return self.public(item)

    def delete(self, listing_id: str) -> None:
        with self._lock:
            item = self._get(listing_id)
            path = self.image_path(item)
            if path:
                path.unlink(missing_ok=True)
            (self._root / f"{listing_id}.json").unlink(missing_ok=True)
            del self._items[listing_id]
