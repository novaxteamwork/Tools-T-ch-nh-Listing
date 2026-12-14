"""Chế độ Prompt (prompt pipelines) a design can be extracted with.

Chosen per design next to Nhà in / Vùng in, before "Tách". The job store
reads ``stages`` when the extension claims a job:

- ``stages == 1``: one ChatGPT message, the design prompt built at upload
  (``job["prompt"]``: the flow the tool has always used).
- ``stages == 2``: stage A asks ChatGPT for a JSON analysis of the mockup
  ending in a ``tailored_prompt``; stage B, in the same chat, draws the design
  from that prompt (see ``design_jobs.two_stage_prompts``).

To add "Prompt 3": add an entry here; a new two-stage variant names its own
``analysis`` template (a key of ``design_jobs.ANALYSIS_TEMPLATES``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from pod_studio.core.errors import AppError


@dataclass(frozen=True)
class PromptMode:
    id: str
    label: str
    description: str
    stages: int                     # 1 = single message, 2 = analysis → tailored prompt → image
    analysis: str | None = None     # stage-A template (design_jobs.ANALYSIS_TEMPLATES), stages == 2 only
    chroma_key: str | None = None   # background ChatGPT must draw on; None = picked per photo at upload


PROMPT_MODES: dict[str, PromptMode] = {
    "prompt_1": PromptMode(
        id="prompt_1",
        label="Prompt 1 (Mặc định / Luồng hiện tại)",
        description="1 tin nhắn: ảnh mockup + prompt tách design chung của hệ thống.",
        stages=1,
    ),
    "prompt_2": PromptMode(
        id="prompt_2",
        label="Prompt 2 (Pipeline 2 chặng chuyên sâu)",
        description="Chặng A: ChatGPT phân tích mockup → JSON đặc tả → tailored_prompt riêng. "
                    "Chặng B: vẽ design trên nền #FF00FF theo tailored_prompt.",
        stages=2,
        analysis="json_spec_v1",
        chroma_key="#FF00FF",
    ),
}

DEFAULT_PROMPT_MODE = "prompt_1"


def prompt_mode(mode_id: str | None = None) -> PromptMode:
    """The mode (default for an empty value or a job made before modes existed)."""
    mode = PROMPT_MODES.get((mode_id or DEFAULT_PROMPT_MODE).strip())
    if mode is None:
        raise AppError("invalid_prompt_mode", f"Chế độ Prompt không hợp lệ: {mode_id}.", 400)
    return mode


def catalog() -> dict:
    return {"defaultMode": DEFAULT_PROMPT_MODE, "modes": [asdict(m) for m in PROMPT_MODES.values()]}
