"""Bài học chung (shared lessons from Gemini QA) and Luồng 2 (photo prepared
before ChatGPT, at most 2 runs)."""
from __future__ import annotations

import base64
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from pod_studio.core.config import Settings
from pod_studio.main import create_app
from pod_studio.services.flow2_preprocess import Flow2Params, locate_design, preprocess
from pod_studio.services.shared_lessons import LESSONS, PROMPT_HEAD, SharedLessons, classify
from tests.conftest import encode, encode_png

NEXT_JOB = "/api/extension/next-job?version=3.4.0&workerId=prof1-1&providers=chatgpt"
QA_JOB = "/api/extension/next-qa-job?version=3.4.0&workerId=prof1-q1"
SEV = ("critical", "major")


def _issue(criterion, problem, severity="major"):
    return {"criterion": criterion, "severity": severity, "where": "", "problem": problem, "fix": ""}


def _result(*issues, score=80, checks=()):
    return {"score": score, "verdict": "PASS" if score > 90 else "WARN", "issues": list(issues),
            "checks": list(checks)}


def _job(n, run=1, regenerations=0, lessons=()):
    return {"jobId": f"{n:032x}", "run": run, "qaRegenerations": regenerations, "lessonsApplied": list(lessons)}


# -- classification --------------------------------------------------------------
def test_issues_are_grouped_by_keyword_first_then_by_criterion():
    result = _result(
        _issue("colour_tone_stroke", "Màu hồng rực và sáng hơn bản in cũ"),
        _issue("layout_proportion", "Phần đáy của thiết kế bị cắt mất chân hạc"),   # keyword: cắt mất
        _issue("colour_tone_stroke", "Nét viền chữ dày hơn bản gốc"),               # keyword: dày hơn
        _issue("text_accuracy", "Chữ 'POS' bị sai thành 'PGS'", "critical"),
        _issue("sharpness_edges", "Rìa hơi mềm", "minor"),                         # minor: not counted
        checks=[{"id": "specks", "ok": False}, {"id": "export_size", "ok": False}],
    )
    assert classify(result, SEV) == ["missing_cropped", "stroke_outline", "colour_fade", "text_accuracy",
                                     "edges_specks"]
    assert "edges_specks" not in classify(_result(_issue("sharpness_edges", "mềm", "minor")), SEV)
    assert classify(_result(_issue("sharpness_edges", "mềm", "minor")), ("critical", "major", "minor")) == [
        "edges_specks"]


def test_every_lesson_is_a_short_fixed_english_rule():
    assert len(LESSONS) == len({lesson.id for lesson in LESSONS}) >= 5
    for lesson in LESSONS:
        assert lesson.prompt.isascii() and 40 < len(lesson.prompt) < 260 and lesson.label


# -- sliding window -----------------------------------------------------------------
def _lessons(tmp_path, **kw):
    kw.setdefault("window", 10)
    kw.setdefault("threshold", 3)
    return SharedLessons(tmp_path / "lessons.json", **kw)


def test_lesson_turns_on_at_the_threshold_and_drops_out_of_the_window(tmp_path):
    store = _lessons(tmp_path)
    colour = _result(_issue("colour_tone_stroke", "Màu rực hơn"))
    for n in range(2):
        store.record(_job(n), colour)
    assert store.prompt_block() == ("", [])
    store.record(_job(2), colour)
    text, ids = store.prompt_block()
    assert ids == ["colour_fade"] and text.startswith(PROMPT_HEAD) and "faded" in text
    assert "Màu rực" not in text  # never Gemini's own words about one picture
    for n in range(3, 10):
        store.record(_job(n), _result(score=95))
    assert store.active_ids() == ["colour_fade"]  # 3 of the last 10
    store.record(_job(10), _result(score=95))
    assert store.active_ids() == []  # the oldest colour mistake left the window
    status = store.status()
    assert status["windowSize"] == 10 and status["totalEvents"] == 11
    assert {lesson["id"]: lesson["count"] for lesson in status["lessons"]}["colour_fade"] == 2


def test_a_regrade_of_the_same_attempt_replaces_its_event(tmp_path):
    store = _lessons(tmp_path, threshold=2)
    colour = _result(_issue("colour_tone_stroke", "Màu rực hơn"))
    store.record(_job(1), colour)
    store.record(_job(1), colour)  # "Chấm lại" of the same run
    assert store.status()["totalEvents"] == 1 and store.active_ids() == []
    store.record(_job(1, run=2, regenerations=1), colour)  # the redo is another attempt
    assert store.active_ids() == ["colour_fade"]


def test_modes_cap_and_master_switch(tmp_path):
    store = _lessons(tmp_path, threshold=1, max_active=2)
    store.record(_job(1), _result(_issue("colour_tone_stroke", "màu"), _issue("layout_proportion", "tỷ lệ"),
                                  _issue("text_accuracy", "chữ")))
    assert len(store.active_ids()) == 2  # capped
    states = {lesson["id"]: lesson["state"] for lesson in store.status()["lessons"]}
    assert sorted(states.values()).count("auto_capped") == 1
    store.set_mode("colour_fade", "off")
    assert "colour_fade" not in store.active_ids()
    store.set_mode("negative_space", "on")  # forced on although never seen
    assert "negative_space" in store.active_ids() and len(store.active_ids()) == 2
    store.set_settings(enabled=False)
    assert store.prompt_block() == ("", []) and store.status()["lessons"][0]["state"] == "disabled"
    store.set_settings(enabled=True, window=20)
    reloaded = _lessons(tmp_path)  # saved to disk: modes and settings survive a restart
    assert reloaded.status()["settings"]["window"] == 20
    assert {lesson["id"]: lesson["mode"] for lesson in reloaded.status()["lessons"]}["colour_fade"] == "off"
    with pytest.raises(ValueError):
        store.set_mode("colour_fade", "sometimes")
    with pytest.raises(ValueError):
        store.set_settings(window=2)


def test_first_pass_scores_without_and_with_lessons(tmp_path):
    store = _lessons(tmp_path)
    store.record(_job(1), _result(score=70))
    store.record(_job(2), _result(score=80))
    store.record(_job(3, lessons=["colour_fade"]), _result(score=92))
    store.record(_job(3, run=2, regenerations=1), _result(score=99))  # a redo: not a first pass
    first = store.status()["firstPass"]
    assert first["without"] == {"count": 2, "avgScore": 75.0, "passRate": 0.0}
    assert first["with"] == {"count": 1, "avgScore": 92.0, "passRate": 100.0}
    per_lesson = {lesson["id"]: lesson["firstPassWith"] for lesson in store.status()["lessons"]}
    assert per_lesson["colour_fade"]["avgScore"] == 92.0


def test_first_start_reads_the_qa_logs_already_on_disk(tmp_path):
    jobs = tmp_path / "jobs"
    for name, run, tried, score in (("a" * 32, 1, 1, 60), ("a" * 32, 1, 2, 70), ("b" * 32, 1, 1, 80)):
        (jobs / name).mkdir(parents=True, exist_ok=True)
        (jobs / name / f"qa_run{run}_try{tried}.json").write_text(json.dumps(
            {"at": f"2026-01-0{tried}T00:00:00Z",
             "result": _result(_issue("layout_proportion", "sát mép"), score=score)}), encoding="utf-8")
    store = SharedLessons(tmp_path / "l.json", window=10, threshold=2, jobs_dir=jobs)
    status = store.status()
    assert status["totalEvents"] == 2  # the latest try of each run
    assert store.active_ids() == ["layout_margin"] and status["firstPass"]["without"]["avgScore"] == 75.0


# -- Luồng 2: preparing the photo ------------------------------------------------------
def _shirt_photo(size=(1200, 1400)) -> Image.Image:
    """A dark tee on a light table with a colourful print and a text line under it."""
    rng = np.random.default_rng(1)
    base = np.clip(rng.normal(205, 4, (size[1], size[0], 3)), 0, 255).astype(np.uint8)
    photo = Image.fromarray(base)
    draw = ImageDraw.Draw(photo)
    draw.polygon([(330, 150), (870, 150), (1120, 420), (980, 560), (920, 500), (920, 1330), (280, 1330),
                  (280, 500), (220, 560), (80, 420)], fill=(38, 40, 46))
    draw.rectangle([450, 380, 750, 680], fill=(230, 180, 40))
    draw.ellipse([500, 430, 700, 630], fill=(200, 30, 60))
    draw.rectangle([470, 720, 730, 770], fill=(240, 240, 235))
    return photo


def test_flow2_crops_the_print_enlarges_and_keeps_all_of_it(tmp_path):
    src = tmp_path / "photo.png"
    _shirt_photo().save(src)
    info = preprocess(src, tmp_path / "out.jpg", Flow2Params(target_side=1600))
    x0, y0, x1, y1 = info["crop"]
    assert info["method"] == "detected"
    assert x0 <= 450 and y0 <= 380 and x1 >= 750 and y1 >= 770  # the whole print, text line included
    assert info["cropShare"] < 0.4  # most of the shirt and table cut away
    out = Image.open(tmp_path / "out.jpg")
    assert max(out.size) == 1600 and info["scale"] > 1 and out.size == (info["width"], info["height"])


def test_flow2_keeps_the_whole_photo_when_no_print_is_found(tmp_path):
    flat = Image.new("RGB", (800, 600), (120, 130, 140))
    assert locate_design(flat) == ((0, 0, 800, 600), "whole")
    src = tmp_path / "flat.png"
    flat.save(src)
    info = preprocess(src, tmp_path / "out.jpg", Flow2Params(target_side=1200))
    assert info["method"] == "whole" and info["crop"] == [0, 0, 800, 600] and info["width"] == 1200


def test_flow2_sharpens_without_changing_colours(tmp_path):
    src = tmp_path / "photo.png"
    _shirt_photo().save(src)
    preprocess(src, tmp_path / "out.jpg", Flow2Params(target_side=1600))
    out = np.asarray(Image.open(tmp_path / "out.jpg").convert("RGB"), dtype=np.float32)
    h, w = out.shape[:2]
    middle = out[int(h * 0.45):int(h * 0.55), int(w * 0.45):int(w * 0.55)].mean(axis=(0, 1))
    assert np.abs(middle - (200, 30, 60)).max() < 12  # the red disc keeps its colour


# -- the web app: lessons in the first prompt, Luồng 2 batches ----------------------------
@pytest.fixture
def client(tmp_path):
    settings = Settings(storage_dir=tmp_path / "storage", upscale_engine="lanczos", upscale_prewarm=False,
                        lessons_window=10, lessons_threshold=2)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _upload(client, image, **form):
    form.setdefault("start", "true")
    return client.post("/api/design-jobs", files={"file": ("mau.png", encode_png(image), "image/png")}, data=form)


def _design() -> str:
    image = Image.new("RGB", (256, 256), (255, 0, 255))
    ImageDraw.Draw(image).ellipse([56, 56, 200, 200], fill=(30, 120, 200))
    return base64.b64encode(encode(image, "PNG")).decode()


def _teach(client, n=2):
    lessons = client.app.state.lessons
    for i in range(n):
        lessons.record(_job(1000 + i), _result(_issue("colour_tone_stroke", "Màu rực hơn")))


def test_first_prompt_carries_active_lessons_and_a_redo_does_not(client):
    _teach(client)
    created = _upload(client, Image.new("RGB", (64, 64), "red")).json()
    job = client.get(NEXT_JOB).json()["job"]
    assert job["lessonsApplied"] == ["colour_fade"]
    assert job["prompt"].startswith(created["prompt"]) and job["prompt"].endswith(job["lessonsText"])
    assert PROMPT_HEAD in job["prompt"] and PROMPT_HEAD in job["backgroundInstruction"]
    # A tab that dies and a new claim: the lessons are never added twice.
    store = client.app.state.design_jobs
    store.release(job["jobId"], "prof1-1", "test")
    again = client.get(NEXT_JOB).json()["job"]
    assert again["prompt"].count(PROMPT_HEAD) == 1 and again["backgroundInstruction"].count(PROMPT_HEAD) == 1

    client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "workerId": "prof1-1",
                                                      "image": _design()})
    pair = client.get(QA_JOB).json()["job"]
    client.post("/api/extension/qa-result", json={"jobId": pair["jobId"], "workerId": "prof1-q1", "result": {
        "score": 70, "issues": [_issue("layout_proportion", "Phóng sát mép")]}})
    event = client.app.state.lessons.status()["recent"][0]
    assert event["jobId"] == job["jobId"] and event["lessons"] == ["colour_fade"] and event["firstPass"]
    assert event["groups"] == ["layout_margin"]

    store.requeue_for_regeneration(job["jobId"], "QA chưa đạt")
    redo = client.get(NEXT_JOB).json()["job"]
    assert redo["lessonsApplied"] == [] and PROMPT_HEAD not in redo["prompt"]
    assert "PREVIOUS ATTEMPT REJECTED" in redo["prompt"]  # Gemini's own notes on this design instead


def test_prompt_2_stage_prompts_carry_the_lessons(client):
    _teach(client)
    _upload(client, Image.new("RGB", (64, 64), "red"), prompt_mode="prompt_2")
    job = client.get(NEXT_JOB).json()["job"]
    assert PROMPT_HEAD in job["analysisPrompt"] and PROMPT_HEAD in job["imagePromptTemplate"]


def test_no_lessons_leaves_prompt_1_exactly_as_before(client):
    created = _upload(client, Image.new("RGB", (64, 64), "red")).json()
    job = client.get(NEXT_JOB).json()["job"]
    assert job["prompt"] == created["prompt"] and job["lessonsApplied"] == []


def test_lessons_api(client):
    _teach(client)
    status = client.get("/api/lessons").json()
    assert status["settings"]["threshold"] == 2 and "colour_fade" in status["promptBlock"] or PROMPT_HEAD in status[
        "promptBlock"]
    assert client.post("/api/lessons/colour_fade/mode", json={"mode": "off"}).json()["promptBlock"] == ""
    assert client.post("/api/lessons/nope/mode", json={"mode": "off"}).status_code == 404
    assert client.post("/api/lessons/colour_fade/mode", json={"mode": "maybe"}).status_code == 400
    assert client.post("/api/lessons/settings", json={"threshold": 0}).status_code == 400
    assert client.post("/api/lessons/settings", json={"window": 30}).json()["settings"]["window"] == 30


def test_flow2_batch_sends_the_prepared_photo_and_runs_at_most_twice(client):
    batch = client.post("/api/batches", json={"total": 1, "flow": 2}).json()
    assert batch["flow"] == 2 and batch["maxRuns"] == 2
    assert client.post("/api/batches", json={"total": 1, "flow": 3}).status_code == 400
    created = _upload(client, _shirt_photo(), batch_id=batch["batchId"], index="0").json()
    assert created["flow"] == 2 and created["flow2"]["method"] == "detected"
    prepared = client.get(f"/api/design-jobs/{created['jobId']}/flow2-image")
    assert prepared.status_code == 200
    job = client.get(NEXT_JOB).json()["job"]
    sent = base64.b64decode(job["image"]["base64"])
    assert sent == prepared.content and Image.open(io.BytesIO(sent)).size == (job["image"]["width"],
                                                                              job["image"]["height"])
    # Gemini QA still compares with the original photo.
    original = client.get(f"/api/design-jobs/{created['jobId']}/image").content
    for run in (1, 2):
        client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "workerId": "prof1-1",
                                                          "image": _design()})
        pair = client.get(QA_JOB).json()["job"]
        assert base64.b64decode(pair["mockupBase64"]) == original
        res = client.post("/api/extension/qa-result", json={"jobId": pair["jobId"], "workerId": "prof1-q1",
                                                            "result": {"score": 70}}).json()
        assert res["regenerated"] is (run == 1)
        if run == 1:
            job = client.get(NEXT_JOB).json()["job"]
            assert base64.b64decode(job["image"]["base64"]) == prepared.content  # the redo too
    summary = client.get(f"/api/batches/{batch['batchId']}").json()
    assert summary["batch"]["runsDone"] is True and summary["batch"]["run"] == 2
    assert client.get(NEXT_JOB).json()["job"] is None  # no 3rd run


def test_flow1_is_unchanged(client):
    batch = client.post("/api/batches", json={"total": 1}).json()
    assert batch["flow"] == 1 and batch["maxRuns"] == 3
    created = _upload(client, _shirt_photo(), batch_id=batch["batchId"], index="0").json()
    assert created["flow"] == 1 and created["flow2"] is None
    assert client.get(f"/api/design-jobs/{created['jobId']}/flow2-image").status_code == 404
    job = client.get(NEXT_JOB).json()["job"]
    assert base64.b64decode(job["image"]["base64"]) == client.get(f"/api/design-jobs/{created['jobId']}/image").content
