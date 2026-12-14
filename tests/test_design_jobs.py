"""Batch queue for "Tách Design qua ChatGPT" (web app side of the
extension's multi-tab worker pool)."""
from __future__ import annotations

import base64
import io
import json
from datetime import datetime, timedelta, timezone
import threading
import zipfile

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from pod_studio.core.config import Settings
from pod_studio.main import create_app
from pod_studio.services.chroma_cutout import CHROMA_KEYS
from pod_studio.services.design_jobs import design_prompt
from tests.conftest import encode, encode_png


def next_job_url(worker="prof1-1", version="2.0.0"):
    return f"/api/extension/next-job?version={version}&workerId={worker}&providers=chatgpt"


NEXT_JOB = next_job_url()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    # Own storage dir: next-job claims jobs, so never touch real storage/jobs.
    # Lanczos: no model download in tests (tests/test_upscaler.py covers the AI path).
    settings = Settings(storage_dir=tmp_path_factory.mktemp("storage"), upscale_engine="lanczos", upscale_prewarm=False)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def empty_queue(client):
    # Each test starts with no profile holding the single-profile lock,
    # and the batches of earlier tests never start a new run (Lượt chạy).
    client.app.state.active_profile = None
    for old in client.app.state.design_jobs._batches.values():
        old["runsDone"] = True
    while client.get(NEXT_JOB).json()["job"] is not None:
        pass
    client.app.state.active_profile = None


def _upload(client, data: bytes, name="mau.png", **form):
    """Upload straight into the ChatGPT queue (``start=false``: waits as DRAFT)."""
    form.setdefault("start", "true")
    return client.post("/api/design-jobs", files={"file": (name, data, "image/png")}, data=form)


def _design() -> Image.Image:
    """Flat design on white, like ChatGPT returns."""
    image = Image.new("RGB", (256, 256), "white")
    ImageDraw.Draw(image).ellipse([56, 56, 200, 200], fill=(200, 30, 40))
    return image


def _b64(image: Image.Image, fmt="PNG") -> str:
    return base64.b64encode(encode(image, fmt)).decode()


def _claimed_job(client, worker="prof1-1") -> dict:
    created = _upload(client, encode_png(Image.new("RGB", (64, 64), "red"))).json()
    job = client.get(next_job_url(worker)).json()["job"]
    assert job["jobId"] == created["jobId"]
    return job


def _age(client, job_id, seconds_ago="2000-01-01T00:00:00Z"):
    store = client.app.state.design_jobs
    store._jobs[job_id]["claimedAt"] = seconds_ago


# ---- upload --------------------------------------------------------------

def test_create_job_is_pending_with_image_and_prompt(client):
    res = _upload(client, encode_png(Image.new("RGB", (64, 64), "red")))
    assert res.status_code == 201
    job = res.json()
    assert job["status"] == "PENDING" and job["provider"] == "chatgpt"
    assert len(job["jobId"]) == 32
    assert job["chromaKey"] in CHROMA_KEYS and job["prompt"] == design_prompt(job["chromaKey"])
    assert job["chromaKey"] in job["prompt"] and job["backgroundInstruction"] in job["prompt"]
    assert job["image"]["mimeType"] == "image/jpeg"
    assert (job["image"]["width"], job["image"]["height"]) == (64, 64)  # small: not enlarged
    sent = Image.open(io.BytesIO(client.get(job["image"]["url"]).content))
    assert sent.format == "JPEG" and sent.size == (64, 64)


def test_large_phone_photo_is_resized_to_1500_and_rotated_upright(client):
    # 3000x2000 stored sideways with EXIF orientation 6, like an iPhone photo.
    photo = Image.new("RGB", (3000, 2000), "white")
    ImageDraw.Draw(photo).rectangle([0, 0, 1499, 1999], fill=(0, 0, 200))
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    photo.save(buffer, format="JPEG", quality=95, exif=exif)
    job = client.post(
        "/api/design-jobs", files={"file": ("IMG_0025.jpeg", buffer.getvalue(), "image/jpeg")}
    ).json()

    assert (job["image"]["width"], job["image"]["height"]) == (1000, 1500)
    assert job["image"]["filename"] == "IMG_0025.jpeg"
    sent = Image.open(io.BytesIO(client.get(job["image"]["url"]).content))
    assert sent.size == (1000, 1500)
    assert sent.getexif().get(0x0112, 1) == 1
    assert sent.getpixel((500, 200))[2] > 150 and sent.getpixel((500, 1300))[0] > 200


def test_transparent_png_is_flattened_on_white(client):
    job = _upload(client, encode_png(Image.new("RGBA", (40, 40), (0, 0, 0, 0)))).json()
    sent = Image.open(io.BytesIO(client.get(job["image"]["url"]).content))
    assert sent.getpixel((20, 20))[0] > 245


def test_upload_that_is_not_an_image_is_rejected(client):
    res = client.post("/api/design-jobs", files={"file": ("fake.png", b"not an image", "image/png")})
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "invalid_image"


def test_prompt_hint_is_appended(client):
    job = _upload(client, encode_png(Image.new("RGB", (32, 32))), prompt_hint="giữ chữ SUMMER").json()
    assert job["prompt"].startswith(design_prompt(job["chromaKey"]))
    assert "giữ chữ SUMMER" in job["prompt"]


def test_gemini_is_gone(client):
    res = _upload(client, encode_png(Image.new("RGB", (32, 32))), provider="gemini")
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "invalid_provider"
    assert client.get(NEXT_JOB).json() ["job"] is None


def test_job_from_the_gemini_era_is_never_handed_out(client):
    job = _upload(client, encode_png(Image.new("RGB", (32, 32)))).json()
    client.app.state.design_jobs._jobs[job["jobId"]]["provider"] = "gemini"
    assert client.get(NEXT_JOB).json() ["job"] is None


# ---- handing out work ------------------------------------------------------

def test_next_job_hands_out_oldest_pending_once_with_worker_id(client):
    assert client.get(NEXT_JOB).json() ["job"] is None
    data = encode_png(Image.new("RGB", (32, 32), "green"))
    first = _upload(client, data).json()
    second = _upload(client, data).json()

    got = client.get(next_job_url("prof1-5")).json()["job"]
    assert got["jobId"] == first["jobId"]
    assert (got["status"], got["workerId"], got["attempts"]) == ("PROCESSING", "prof1-5", 1)
    assert got["startedAt"] and got["prompt"] == design_prompt(got["chromaKey"])
    assert base64.b64decode(got["image"]["base64"]) == client.get(first["image"]["url"]).content

    assert client.get(next_job_url("prof1-6")).json()["job"]["jobId"] == second["jobId"]
    assert client.get(NEXT_JOB).json() ["job"] is None

    status = client.get("/api/extension/status").json()
    workers = {w["workerId"]: w for w in status["workers"]}
    assert workers["prof1-5"]["version"] == "2.0.0"


def test_old_extension_gets_no_jobs_and_is_reported(client):
    job = _upload(client, encode_png(Image.new("RGB", (32, 32)))).json()
    assert client.get("/api/extension/next-job").json()["job"] is None
    old = client.get("/api/extension/next-job?version=1.3.3&providers=gemini,chatgpt&workerId=x-1").json()
    assert old == {"job": None, "outdated": True}
    assert client.get(f"/api/design-jobs/{job['jobId']}").json()["status"] == "PENDING"
    assert client.get("/api/extension/status").json()["legacy"]["version"] == "1.3.3"
    assert client.get(next_job_url("w", "x")).json()["job"] is None  # unparsable version
    assert client.get(next_job_url("bad id!")).status_code == 400


def test_parallel_tabs_never_get_the_same_job(client):
    data = encode_png(Image.new("RGB", (16, 16)))
    created = {_upload(client, data).json()["jobId"] for _ in range(30)}
    store = client.app.state.design_jobs
    claimed: list[str] = []
    barrier = threading.Barrier(12)

    def tab(n):
        barrier.wait()
        while True:
            job = store.claim_next(f"prof{n % 3}-{n}", "2.0.0")
            if job is None:
                return
            claimed.append(job["jobId"])

    threads = [threading.Thread(target=tab, args=(n,)) for n in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(claimed) == sorted(created)  # every job once, none twice


# ---- results, errors, recovery ----------------------------------------------

@pytest.mark.parametrize("as_data_url", [False, True])
def test_result_completes_then_cutout_and_post_processing(client, as_data_url):
    job = _claimed_job(client)
    b64 = _b64(_design(), "JPEG")
    if as_data_url:
        b64 = "data:image/jpeg;base64," + b64
    res = client.post("/api/extension/submit-result",
                      json={"jobId": job["jobId"], "workerId": "prof1-1", "image": b64})
    assert res.json() == {"jobId": job["jobId"], "status": "COMPLETED"}

    done = client.get(f"/api/design-jobs/{job['jobId']}").json()
    assert done["completedBy"] == "prof1-1"
    result = Image.open(io.BytesIO(client.get(done["result"]["url"]).content))
    assert result.format == "PNG" and result.size == (256, 256)  # full size kept
    cutout = done["cutout"]
    # default Chroma-Key; this design is on white → the white method is used
    assert cutout["status"] == "DONE" and cutout["method"] == "chroma" and cutout["chroma_fallback"]
    png = Image.open(io.BytesIO(client.get(cutout["download_url"]).content))
    assert png.getpixel((5, 5))[3] == 0 and png.getpixel((128, 128))[3] == 255

    # Post-processing ran too: auto-cropped around the circle (+24 px), 300 DPI.
    final = cutout["final"]
    out = Image.open(io.BytesIO(client.get(final["download_url"]).content))
    assert out.mode == "RGBA" and out.size == (final["width"], final["height"])
    assert 190 <= out.width <= 200 and round(out.info["dpi"][0]) == 300
    assert final["defringe"] and final["edge_refined"]


def test_submit_result_rejections(client):
    job = _claimed_job(client)
    not_image = base64.b64encode(b"definitely not an image").decode()
    assert client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "image": not_image}).status_code == 400
    assert client.post("/api/extension/submit-result", json={"jobId": job["jobId"]}).status_code == 400
    assert client.get(f"/api/design-jobs/{job['jobId']}").json()["status"] == "PROCESSING"
    img = _b64(_design())
    assert client.post("/api/extension/submit-result", json={"jobId": "0" * 32, "image": img}).status_code == 404


def test_tab_error_requeues_twice_then_fails_and_retry_button(client):
    job = _claimed_job(client, "p-1")
    job_id = job["jobId"]
    for attempt, worker in ((1, "p-1"), (2, "p-2"), (3, "p-3")):
        if attempt > 1:
            got = client.get(next_job_url(worker)).json()["job"]
            assert got["jobId"] == job_id and got["attempts"] == attempt
        res = client.post("/api/extension/submit-result",
                          json={"jobId": job_id, "workerId": worker, "error": f"lỗi {attempt}"})
        assert res.json()["status"] == ("PENDING" if attempt < 3 else "FAILED")
    failed = client.get(f"/api/design-jobs/{job_id}").json()
    assert failed["error"] == "lỗi 3" and failed["retries"] == 2

    retried = client.post(f"/api/design-jobs/{job_id}/retry").json()
    assert (retried["status"], retried["retries"], retried["error"]) == ("PENDING", 0, None)
    assert client.post(f"/api/design-jobs/{job_id}/retry").status_code == 409  # not FAILED


def test_stuck_job_is_recovered_after_the_timeout(client):
    job = _claimed_job(client, "alive-9")
    job_id = job["jobId"]
    for n in (1, 2):
        _age(client, job_id)
        again = client.get(next_job_url(f"alive-{n}")).json()["job"]
        assert again["jobId"] == job_id  # handed to another tab
        rec = client.get(f"/api/design-jobs/{job_id}").json()
        assert rec["retries"] == n and "5.5 phút" in rec["lastError"]  # 2 ChatGPT messages per design
    _age(client, job_id)
    failed = client.get(f"/api/design-jobs/{job_id}").json()
    assert failed["status"] == "FAILED" and "5.5 phút" in failed["error"]

    # A late but valid image (e.g. 📤) still completes it; a second one is refused.
    late = client.post("/api/extension/submit-result", json={"jobId": job_id, "image": _b64(_design())})
    assert late.json()["status"] == "COMPLETED"
    again = client.post("/api/extension/submit-result", json={"jobId": job_id, "image": _b64(_design())})
    assert again.status_code == 409


def test_slow_tab_cannot_undo_the_tab_that_took_over(client):
    job = _claimed_job(client, "slow-1")
    _age(client, job["jobId"])
    assert client.get(next_job_url("slow-2")).json()["job"]["jobId"] == job["jobId"]
    res = client.post("/api/extension/submit-result",
                      json={"jobId": job["jobId"], "workerId": "slow-1", "error": "timeout"})
    assert res.status_code == 409 and res.json()["error"]["code"] == "job_reassigned"
    # Its image would still be accepted: first valid result wins.
    ok = client.post("/api/extension/submit-result",
                     json={"jobId": job["jobId"], "workerId": "slow-1", "image": _b64(_design())})
    assert ok.json()["status"] == "COMPLETED"


def test_rate_limited_tab_releases_job_without_using_a_retry(client):
    job = _claimed_job(client, "busy-1")
    res = client.post("/api/extension/release",
                      json={"jobId": job["jobId"], "workerId": "busy-1", "reason": "Too many requests"})
    assert res.json()["status"] == "PENDING"
    rec = client.get(f"/api/design-jobs/{job['jobId']}").json()
    assert rec["retries"] == 0 and rec["lastError"] == "Too many requests"
    assert client.get(next_job_url("busy-2")).json()["job"]["jobId"] == job["jobId"]


def test_cors_allows_extension_and_localhost_only(client):
    for origin in ("chrome-extension://abcdefghijklmnop", "http://localhost:3000", "http://127.0.0.1:8000"):
        res = client.options(
            "/api/extension/submit-result",
            headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
        )
        assert res.headers.get("access-control-allow-origin") == origin
    res = client.get(NEXT_JOB, headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in res.headers


# ---- batches ----------------------------------------------------------------

def _colored_design(color) -> Image.Image:
    image = Image.new("RGB", (300, 200), "white")
    ImageDraw.Draw(image).rectangle([60, 50, 240, 150], fill=color)
    return image


def test_batch_dashboard_and_zip_keep_original_names(client):
    batch = client.post("/api/batches", json={"total": 4, "options": {"tolerance": 25}}).json()
    batch_id = batch["batchId"]
    assert batch["options"]["tolerance"] == 25 and batch["options"]["auto_crop"] is True
    names = ["IMG_0001.jpeg", "áo đỏ.png", "IMG_0001.png", "IMG_0004.jpg"]
    colors = [(200, 0, 0), (0, 150, 0), (0, 0, 200), (200, 200, 0)]
    for index, name in enumerate(names):
        res = _upload(client, encode_png(Image.new("RGB", (40, 40), colors[index])), name=name,
                      batch_id=batch_id, index=str(index))
        assert res.status_code == 201 and res.json()["batchId"] == batch_id

    # Two tabs work in parallel; results come back out of order.
    claims = [client.get(next_job_url(f"prof1-{n}")).json()["job"] for n in (1, 2, 3)]
    assert [c["image"]["filename"] for c in claims] == names[:3]
    summary = client.get(f"/api/batches/{batch_id}").json()
    assert summary["counts"]["PROCESSING"] == 3 and summary["counts"]["PENDING"] == 1
    assert {w["workerId"] for w in summary["workers"]} >= {"prof1-1", "prof1-2", "prof1-3"}
    for claim in reversed(claims):
        color = colors[names.index(claim["image"]["filename"])]
        client.post("/api/extension/submit-result",
                    json={"jobId": claim["jobId"], "image": _b64(_colored_design(color))})
    client.post("/api/extension/submit-result",
                json={"jobId": client.get(next_job_url("prof1-4")).json()["job"]["jobId"], "error": "x"})

    summary = client.get(f"/api/batches/{batch_id}").json()
    assert [j["image"]["filename"] for j in summary["jobs"]] == names  # upload order
    assert summary["counts"]["COMPLETED"] == 3 and summary["counts"]["PENDING"] == 1
    assert all(j["cutout"]["tolerance"] == 25 for j in summary["jobs"][:3])

    res = client.get(f"/api/batches/{batch_id}/zip")
    assert res.status_code == 200 and res.headers["content-type"] == "application/zip"
    archive = zipfile.ZipFile(io.BytesIO(res.content))
    assert archive.namelist() == ["IMG_0001.png", "áo đỏ.png", "IMG_0001 (2).png"]
    for job, name in zip(summary["jobs"], archive.namelist()):
        png = Image.open(io.BytesIO(archive.read(name)))
        assert png.mode == "RGBA" and png.size == (job["print"]["width"], job["print"]["height"]) == (4500, 5100)
        expected = colors[names.index(job["image"]["filename"])]
        assert png.getpixel((png.width // 2, png.height // 2))[:3] == expected  # each file is its own design


def test_batch_validation(client):
    assert client.post("/api/batches", json={"total": 0}).status_code == 400
    assert client.post("/api/batches", json={"total": 101}).status_code == 400
    assert client.post("/api/batches", json={"total": 5, "options": {"tolerance": 99}}).status_code == 400
    assert client.post("/api/batches", json={"total": 5, "options": {"method": "magic"}}).status_code == 400
    assert client.get(f"/api/batches/{'0' * 32}").status_code == 404
    assert _upload(client, encode_png(Image.new("RGB", (8, 8))), batch_id="0" * 32).status_code == 404
    batch_id = client.post("/api/batches", json={"total": 1}).json()["batchId"]
    assert client.get(f"/api/batches/{batch_id}/zip").status_code == 404  # nothing finished yet


def test_batch_reprocess_and_retry_failed(client):
    batch_id = client.post("/api/batches", json={"total": 2}).json()["batchId"]
    for index in range(2):
        _upload(client, encode_png(Image.new("RGB", (40, 40))), batch_id=batch_id, index=str(index))
    first = client.get(NEXT_JOB).json()["job"]
    client.post("/api/extension/submit-result", json={"jobId": first["jobId"], "image": _b64(_design())})
    old = client.get(f"/api/design-jobs/{first['jobId']}").json()["cutout"]

    res = client.post(f"/api/batches/{batch_id}/reprocess",
                      json={"options": {"tolerance": 40, "holes": "keep", "auto_crop": False}})
    assert res.json()["reprocessing"] == 1
    new = client.get(f"/api/design-jobs/{first['jobId']}").json()["cutout"]
    assert (new["status"], new["tolerance"], new["holes"]) == ("DONE", 40, "keep")
    assert (new["final"]["width"], new["final"]["height"]) == (256, 256)  # no auto-crop now
    assert client.get(old["final"]["download_url"]).status_code == 404  # replaced
    assert client.get(old["download_url"]).status_code == 404

    second = client.get(NEXT_JOB).json()["job"]
    store = client.app.state.design_jobs
    store._jobs[second["jobId"]]["retries"] = 2
    client.post("/api/extension/submit-result", json={"jobId": second["jobId"], "error": "boom"})
    assert client.get(f"/api/batches/{batch_id}").json()["counts"]["FAILED"] == 1
    assert client.post(f"/api/batches/{batch_id}/retry-failed").json() == {"retried": 1, "reprocessed": 0}
    rec = client.get(f"/api/design-jobs/{second['jobId']}").json()
    assert rec["status"] == "PENDING" and rec["options"]["tolerance"] == 40  # new batch options


# ---- background removal of AI designs (colour key + flood fill) -------------

def _design_with_text() -> Image.Image:
    """White background; small thin text, a ring like the letter O, and a
    black head with white eyes."""
    image = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(image)
    draw.text((20, 15), "CAT WILL SAVE THE WORLD", fill="black")  # tiny bitmap font
    draw.line([(20, 40), (380, 40)], fill=(30, 30, 30), width=1)  # 1 px stroke
    draw.ellipse([40, 80, 100, 160], outline="black", width=5)  # "O": thin wall
    draw.ellipse([180, 70, 360, 250], fill="black")  # head
    draw.ellipse([220, 130, 250, 160], fill="white")  # eyes, deep inside
    draw.ellipse([290, 130, 320, 160], fill="white")
    return image


def _cutout_of(client, image: Image.Image) -> tuple[dict, Image.Image]:
    job = _claimed_job(client)
    b64 = _b64(image)
    client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "image": b64})
    done = client.get(f"/api/design-jobs/{job['jobId']}").json()
    png = Image.open(io.BytesIO(client.get(done["cutout"]["download_url"]).content))
    return done, png


def test_design_cutout_keeps_text_and_white_details(client):
    image = _design_with_text()
    done, png = _cutout_of(client, image)
    cutout = done["cutout"]
    assert (cutout["method"], cutout["model"], cutout["tolerance"], cutout["holes"]) == (
        "chroma", "design-colorkey", 26, "auto")
    assert cutout["chroma_fallback"] is True
    assert cutout["background_color"] == "#FFFFFF" and cutout["background_uniform"]

    alpha = png.getchannel("A")
    # Every text pixel survives with full colour (nothing like isnet's erasing).
    ink = [(x, y) for x in range(20, 200) for y in range(15, 26) if max(image.getpixel((x, y))) < 20]
    assert len(ink) > 50
    assert all(alpha.getpixel(p) >= 230 for p in ink)  # solid strokes stay solid
    # Back on white, the text area looks exactly like the original: no
    # letter, stroke or anti-aliased edge is lost.
    on_white = Image.new("RGBA", png.size, "white")
    on_white.alpha_composite(png)
    on_white = on_white.convert("RGB")
    for x in range(20, 380):
        for y in range(10, 45):
            a, b = image.getpixel((x, y)), on_white.getpixel((x, y))
            # at most the tolerance (26) lighter: that much is cut by definition
            assert max(abs(i - j) for i, j in zip(a, b)) <= 26, (x, y, a, b)
    assert alpha.getpixel((200, 40)) >= 200  # 1 px line kept
    assert alpha.getpixel((5, 5)) == 0  # background gone
    assert alpha.getpixel((70, 120)) == 0  # inside of the "O" is see-through
    # Pure white enclosed areas are punched out in "auto" (even deep inside
    # a shape); "keep" keeps them (see test_recut_...).
    assert png.getpixel((235, 145))[3] == 0
    assert cutout["holes_removed"] >= 3 and cutout["white_holes_removed"] >= 3


def test_design_cutout_edges_have_no_white_halo(client):
    image = Image.new("RGB", (200, 200), "white")
    ImageDraw.Draw(image).ellipse([40, 40, 160, 160], fill="black")
    # Anti-aliased edge: downscale a sharp 4x drawing.
    big = Image.new("RGB", (800, 800), "white")
    ImageDraw.Draw(big).ellipse([160, 160, 640, 640], fill="black")
    image = big.resize((200, 200), Image.LANCZOS)
    _, png = _cutout_of(client, image)
    edge = [png.getpixel((x, 100)) for x in range(35, 45)]
    soft = [p for p in edge if 0 < p[3] < 255]
    assert soft, "anti-aliased edge keeps partial alpha"
    assert all(max(p[:3]) <= 40 for p in soft)  # un-mixed to black, not grey/white


def test_recut_with_tolerance_holes_and_ai(client):
    image = _design_with_text()
    # Off-white (ivory) background with slight noise, like some AI outputs.
    image = Image.eval(image, lambda v: v if v < 128 else 238)
    done, png = _cutout_of(client, image)
    job_id = done["jobId"]
    assert png.getchannel("A").getpixel((5, 5)) == 0  # sampled from the corners
    old_url = done["cutout"]["download_url"]

    res = client.post(f"/api/design-jobs/{job_id}/cutout", json={"tolerance": 50, "holes": "keep"})
    assert res.status_code == 200, res.text
    cutout = res.json()["cutout"]
    assert (cutout["tolerance"], cutout["holes"], cutout["holes_removed"]) == (50, "keep", 0)
    png = Image.open(io.BytesIO(client.get(cutout["download_url"]).content))
    assert png.getchannel("A").getpixel((70, 120)) == 255  # "O" hole kept on request
    assert client.get(old_url).status_code == 404  # previous cutout replaced

    removed = client.post(f"/api/design-jobs/{job_id}/cutout", json={"holes": "remove"}).json()["cutout"]
    png = Image.open(io.BytesIO(client.get(removed["download_url"]).content))
    assert png.getchannel("A").getpixel((235, 145)) == 0  # eyes removed too

    for bad in ({"tolerance": 4}, {"tolerance": 51}, {"method": "magic"}, {"holes": "x"}):
        assert client.post(f"/api/design-jobs/{job_id}/cutout", json=bad).status_code == 400

    ai = client.post(f"/api/design-jobs/{job_id}/cutout", json={"method": "ai"})
    assert ai.status_code == 200, ai.text
    assert ai.json()["cutout"]["method"] == "ai"
    ai_png = Image.open(io.BytesIO(client.get(ai.json()["cutout"]["download_url"]).content))
    assert ai_png.mode == "RGBA"


def test_recut_needs_completed_job(client):
    pending = _upload(client, encode_png(Image.new("RGB", (32, 32)))).json()
    res = client.post(f"/api/design-jobs/{pending['jobId']}/cutout", json={})
    assert res.status_code == 409
    assert client.post(f"/api/design-jobs/{'0' * 32}/cutout", json={}).status_code == 404


def test_version_from_header_is_accepted(client, empty_queue):
    job = _upload(client, encode_png(_design())).json()
    res = client.get("/api/extension/next-job?workerId=hdr1-1", headers={"X-Extension-Version": "2.0.1"})
    assert res.json()["job"]["jobId"] == job["jobId"]


def test_version_compare_is_numeric_not_text(client, empty_queue):
    # "10.0.0" < "2.0.0" as text; must still count as newer.
    _upload(client, encode_png(_design()))
    assert client.get(next_job_url("num1-1", "10.0.0")).json()["job"] is not None
    assert client.get(next_job_url("num1-2", "1.9.9")).json() == {"job": None, "outdated": True}


def test_heartbeat_shows_paused_extension_and_legacy_is_separate(client):
    res = client.post("/api/extension/heartbeat", json={"profileId": "abc123", "running": False, "tabCount": 4},
                      headers={"X-Extension-Version": "2.0.1"})
    assert res.json()["ok"] is True and res.json()["supported"] is True
    client.get("/api/extension/next-job", headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X) Chrome/120"})
    status = client.get("/api/extension/status").json()
    prof = next(p for p in status["profiles"] if p["profileId"] == "abc123")
    assert prof["version"] == "2.0.1" and prof["running"] is False and prof["tabCount"] == 4
    assert status["legacy"]["version"] == "≤1.1.0" and "Chrome/120" in status["legacy"]["userAgent"]
    # a newer heartbeat replaces the old state (no stale version kept)
    client.post("/api/extension/heartbeat", json={"profileId": "abc123", "version": "2.0.2", "running": True})
    prof = next(p for p in client.get("/api/extension/status").json()["profiles"] if p["profileId"] == "abc123")
    assert prof["version"] == "2.0.2" and prof["running"] is True



def test_only_one_chrome_profile_gets_jobs(client):
    first = _upload(client, encode_png(_design())).json()
    second = _upload(client, encode_png(_design())).json()
    one = client.get(next_job_url("aaa111-1")).json()
    assert one["job"]["jobId"] == first["jobId"] and one["pending"] == 1
    # another profile is refused while the first one is active
    other = client.get(next_job_url("bbb222-1")).json()
    assert other == {"job": None, "locked": True, "activeProfile": "aaa111", "pending": 1}
    hb = client.post("/api/extension/heartbeat", json={"profileId": "bbb222", "version": "2.0.2", "running": True}).json()
    assert hb["locked"] is True and hb["activeProfile"] == "aaa111" and hb["pending"] == 1
    # the first profile pauses with no busy tab → lock free → second can run
    client.post("/api/extension/heartbeat", json={"profileId": "aaa111", "version": "2.0.2", "running": False})
    took = client.get(next_job_url("bbb222-1")).json()
    assert took["job"]["jobId"] == second["jobId"] and took["pending"] == 0
    assert client.get("/api/extension/status").json()["activeProfile"] == "bbb222"


def test_profile_lock_lapses_when_the_holder_goes_silent(client):
    client.get(next_job_url("ccc333-1"))
    client.app.state.active_profile["ts"] -= 31
    assert "locked" not in client.get(next_job_url("ddd444-1")).json()


def test_web_app_wake_up_moves_the_lock_to_its_profile(client):
    client.get(next_job_url("eee555-1"))
    hb = client.post("/api/extension/heartbeat",
                     json={"profileId": "fff666", "version": "2.2.0", "running": True, "takeover": True}).json()
    assert hb["locked"] is False and hb["activeProfile"] == "fff666"
    assert client.get(next_job_url("eee555-1")).json()["locked"] is True


# ---- Gemini QA queue --------------------------------------------------------
def qa_url(worker="prof1-q1", version="2.3.0"):
    return f"/api/extension/next-qa-job?version={version}&workerId={worker}"


def _finished_batch(client, colors, auto_retry=False):
    batch = client.post("/api/batches", json={"total": len(colors), "autoRetryQaFail": auto_retry}).json()
    ids = []
    for index, color in enumerate(colors):
        _upload(client, encode_png(Image.new("RGB", (60, 80), color)), name=f"IMG_{index + 1}.jpg",
                batch_id=batch["batchId"], index=str(index))
    for _ in colors:
        job = client.get(NEXT_JOB).json()["job"]
        color = colors[int(job["image"]["filename"][4]) - 1]
        client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "image": _b64(_colored_design(color))})
        ids.append(job["jobId"])
    return batch["batchId"], ids


@pytest.fixture
def empty_qa_queue(client):
    while client.get(qa_url()).json()["job"] is not None:
        pass
    client.app.state.active_profile = None


def test_finished_design_waits_for_qa_with_mockup_and_design_on_grey(client, empty_qa_queue):
    batch_id, ids = _finished_batch(client, [(200, 0, 0)])
    summary = client.get(f"/api/batches/{batch_id}").json()
    assert summary["qaCounts"]["QA_PENDING"] == 1 and summary["jobs"][0]["qa"]["status"] == "QA_PENDING"
    assert client.get(qa_url(version="2.2.0")).json() == {"job": None, "outdated": True}

    reply = client.get(qa_url()).json()
    job = reply["job"]
    assert job["jobId"] == ids[0] and reply["qaPending"] == 0
    # One paragraph (no line break to lose), the JSON with "score" first, the task after it.
    assert job["prompt"].startswith("SYSTEM OVERRIDE: You are a strict JSON-only print quality-control API.") and "\n" not in job["prompt"]
    assert job["prompt"].index('"score"') < job["prompt"].index("TASK:") and '"summaryVi"' in job["prompt"]
    assert "\n" not in job["followupPrompt"] and '"score"' in job["followupPrompt"]
    assert job["prompt"].rstrip().endswith('after "}".') and job["followupPrompt"].startswith("SYSTEM OVERRIDE")
    mockup = base64.b64decode(job["mockupBase64"])
    assert mockup == client.get(f"/api/design-jobs/{ids[0]}/image").content
    grey = Image.open(io.BytesIO(base64.b64decode(job["designOnGrayBase64"]))).convert("RGB")
    assert grey.getpixel((0, 0)) == (128, 128, 128)            # transparent → grey
    assert grey.getpixel((grey.width // 2, grey.height // 2)) == (200, 0, 0)
    assert client.get(qa_url("prof1-q2")).json()["job"] is None  # never twice
    assert client.get(f"/api/design-jobs/{ids[0]}").json()["qa"]["status"] == "QA_PROCESSING"


def test_parallel_gemini_tabs_never_get_the_same_pair(client, empty_qa_queue):
    _finished_batch(client, [(10 * i, 0, 0) for i in range(1, 9)])
    got, lock = [], threading.Lock()

    def tab(n):
        while (job := client.get(qa_url(f"prof1-q{n}")).json()["job"]) is not None:
            with lock:
                got.append(job["jobId"])

    threads = [threading.Thread(target=tab, args=(n,)) for n in range(1, 5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(got) == 8 and len(set(got)) == 8


def test_qa_result_from_gemini_text_and_passed_only_zip(client, empty_qa_queue):
    batch_id, _ids = _finished_batch(client, [(200, 0, 0), (0, 0, 200)])
    first, second = client.get(qa_url()).json()["job"], client.get(qa_url("prof1-q2")).json()["job"]
    raw = 'Đây là kết quả:\n```json\n{"score": 96, "status": "PASS", "textNote": "ok", "visualNote": "sạch", "summaryVi": "Đạt."}\n```'
    res = client.post("/api/extension/qa-result", json={"jobId": first["jobId"], "workerId": "prof1-q1", "raw": raw})
    assert res.json()["verdict"] == "PASS" and res.json()["regenerated"] is False
    res = client.post("/api/extension/qa-result", json={"jobId": second["jobId"], "workerId": "prof1-q2",
                                                         "result": {"score": "80", "status": "WARN", "summaryVi": "Lệch chữ"}})
    assert res.json()["verdict"] == "WARN"
    # the slow tab cannot overwrite
    again = client.post("/api/extension/qa-result", json={"jobId": first["jobId"], "workerId": "prof1-q9", "raw": raw})
    assert again.status_code == 409

    summary = client.get(f"/api/batches/{batch_id}").json()
    # Runs are always on: the 80 (not > 90) is sent back to ChatGPT for run 2/3, the PASS stays.
    assert summary["qaCounts"]["PASS"] == 1 and summary["batch"]["run"] == 2
    redo = next(j for j in summary["jobs"] if j["jobId"] == second["jobId"])
    assert redo["status"] == "PENDING" and redo["run"] == 2
    full = client.get(f"/api/design-jobs/{second['jobId']}").json()
    assert "Lệch chữ" in full["prompt"]  # Gemini's notes go along
    assert client.post(f"/api/design-jobs/{second['jobId']}/print", json={"promptMode": "prompt_2"}).status_code == 200
    claimed = client.get(next_job_url("prof1-7")).json()["job"]
    assert claimed["jobId"] == second["jobId"]
    assert "Lệch chữ" in claimed["analysisPrompt"] and "Lệch chữ" in claimed["imagePromptTemplate"]  # both stages
    qa = next(j for j in summary["jobs"] if j["jobId"] == first["jobId"])["qa"]
    assert qa["status"] == "QA_DONE" and qa["result"]["score"] == 96 and qa["result"]["summaryVi"] == "Đạt."
    archive = zipfile.ZipFile(io.BytesIO(client.get(f"/api/batches/{batch_id}/zip?only=passed").content))
    assert archive.namelist() == [first["fileName"].rsplit(".", 1)[0] + ".png"]


def _grade(client, score, worker="prof1-q1"):
    pair = client.get(qa_url(worker)).json()["job"]
    res = client.post("/api/extension/qa-result", json={"jobId": pair["jobId"], "workerId": worker,
                                                        "result": {"score": score, "summaryVi": f"{score} điểm"}})
    return pair["jobId"], res.json()


def _redo(client, job_id, color=(0, 150, 0)):
    job = client.get(NEXT_JOB).json()["job"]
    assert job["jobId"] == job_id
    client.post("/api/extension/submit-result", json={"jobId": job_id, "image": _b64(_colored_design(color))})


def test_new_batches_run_up_to_3_times_by_default(client):
    batch = client.post("/api/batches", json={"total": 1}).json()
    assert batch["autoRetryQaFail"] is True and batch["run"] == 1 and batch["maxRuns"] == 3
    client.app.state.design_jobs._batches[batch["batchId"]]["runsDone"] = True


def test_only_a_score_above_90_passes():
    from pod_studio.services.design_jobs import qa_verdict

    assert [qa_verdict(s) for s in (100, 91, 90, 89, 75, 74, 0)] == ["PASS", "PASS", "WARN", "WARN", "WARN", "FAIL", "FAIL"]


def test_runs_redo_unpassed_photos_after_the_whole_run_then_stop_after_3_keeping_the_best(client, empty_qa_queue):
    batch_id, ids = _finished_batch(client, [(0, 150, 0), (150, 0, 0)], auto_retry=True)
    assert client.get(f"/api/batches/{batch_id}").json()["batch"]["run"] == 1
    first, res = _grade(client, 95)
    assert res["verdict"] == "PASS" and res["regenerated"] is False
    second, res = _grade(client, 90)  # exactly 90: not passed
    assert res["verdict"] == "WARN" and res["regenerated"] is True  # the whole run 1 is graded → run 2
    summary = client.get(f"/api/batches/{batch_id}").json()
    assert summary["batch"]["run"] == 2 and summary["batch"]["runsDone"] is False
    job = client.get(f"/api/design-jobs/{second}").json()
    assert job["status"] == "PENDING" and job["run"] == 2 and job["runAttempts"][0]["qa"]["result"]["score"] == 90
    assert client.get(f"/api/design-jobs/{first}").json()["status"] == "COMPLETED"  # the PASS photo stays

    _redo(client, second)
    _, res = _grade(client, 70)
    assert res["verdict"] == "FAIL" and res["regenerated"] is True
    assert client.get(f"/api/batches/{batch_id}").json()["batch"]["run"] == 3

    _redo(client, second)
    _, res = _grade(client, 85)
    assert res["regenerated"] is False  # run 3 was the last one
    summary = client.get(f"/api/batches/{batch_id}").json()
    assert summary["batch"]["run"] == 3 and summary["batch"]["runsDone"] is True
    job = client.get(f"/api/design-jobs/{second}").json()
    # Stopped: the best of the 3 attempts (90, run 1) is kept, the others stay in "runAttempts".
    assert job["status"] == "COMPLETED" and job["runsExhausted"] is True
    assert job["qa"]["result"]["score"] == 90 and job["run"] == 1
    assert sorted(a["qa"]["result"]["score"] for a in job["runAttempts"]) == [70, 85]
    assert client.get(job["cutout"]["final"]["download_url"]).status_code == 200  # the kept design file is there
    assert client.get(NEXT_JOB).json()["job"] is None  # nothing more


def test_runs_wait_for_the_whole_run_and_can_be_switched_off(client, empty_qa_queue):
    batch_id, ids = _finished_batch(client, [(0, 150, 0), (150, 0, 0)], auto_retry=True)
    _, res = _grade(client, 60)
    assert res["regenerated"] is False  # the other photo is not graded yet
    assert client.get(f"/api/batches/{batch_id}").json()["batch"]["run"] == 1
    client.post(f"/api/batches/{batch_id}/qa-settings", json={"autoRetryQaFail": False})
    _, res = _grade(client, 50)
    assert res["regenerated"] is False and client.get(NEXT_JOB).json()["job"] is None


def test_qa_errors_retry_then_error_and_rate_limit_and_stuck(client, empty_qa_queue):
    _, ids = _finished_batch(client, [(0, 0, 0)])
    from pod_studio.services.design_jobs import QA_MAX_RETRIES

    assert QA_MAX_RETRIES == 3
    for n in range(QA_MAX_RETRIES + 1):  # graded again 3 times, then QA_ERROR (never a PASS)
        pair = client.get(qa_url()).json()["job"]
        assert pair["jobId"] == ids[0]
        r = client.post("/api/extension/qa-result", json={"jobId": ids[0], "workerId": "prof1-q1", "raw": "không có JSON"})
        assert r.json()["qa"] == ("QA_PENDING" if n < QA_MAX_RETRIES else "QA_ERROR")
    qa = client.get(f"/api/design-jobs/{ids[0]}").json()["qa"]
    assert qa["errorKind"] == "parse" and "không trả điểm số" in qa["errorLabel"] and qa["result"] is None
    assert client.post(f"/api/design-jobs/{ids[0]}/qa-retry").json()["qa"]["status"] == "QA_PENDING"
    # Signed out of Gemini ("fatal"): QA_ERROR at once with the clear message.
    client.get(qa_url())
    r = client.post("/api/extension/qa-result", json={"jobId": ids[0], "workerId": "prof1-q1", "fatal": True,
                                                       "error": "Tài khoản Google chưa đăng nhập Gemini trên trình duyệt này"})
    assert r.json()["qa"] == "QA_ERROR"
    qa = client.get(f"/api/design-jobs/{ids[0]}").json()["qa"]
    assert "chưa đăng nhập Gemini" in qa["error"] and qa["errorKind"] == "login"
    assert client.post(f"/api/design-jobs/{ids[0]}/qa-retry").json()["qa"]["status"] == "QA_PENDING"
    client.get(qa_url())
    r = client.post("/api/extension/qa-result", json={"jobId": ids[0], "workerId": "prof1-q1", "rateLimited": True,
                                                       "error": "limit"})
    assert r.json()["qa"] == "QA_PENDING"
    client.get(qa_url())
    client.app.state.design_jobs._jobs[ids[0]]["qa"]["claimedAt"] = "2000-01-01T00:00:00Z"
    hb = client.post("/api/extension/heartbeat", json={"profileId": "prof1", "version": "2.3.0", "running": True}).json()
    assert hb["qaPending"] == 1


def test_prose_verdict_is_read_when_gemini_gives_no_json(client, empty_qa_queue):
    _batch_id, _ids = _finished_batch(client, [(1, 2, 3), (4, 5, 6)])
    first, second = client.get(qa_url()).json()["job"], client.get(qa_url("prof1-q2")).json()["job"]
    # A verdict word without a number is no score: graded again, never guessed (no blind PASS / FAIL).
    for prose in ("Inspection Verdict: REJECTED (Do Not Print)\nThe word SAVE is missing.", "Verdict: APPROVED"):
        r = client.post("/api/extension/qa-result", json={"jobId": first["jobId"], "workerId": "prof1-q1", "raw": prose}).json()
        assert r["qa"] == "QA_PENDING"
        assert client.get(qa_url()).json()["job"]["jobId"] == first["jobId"]
    assert client.get(f"/api/design-jobs/{first['jobId']}").json()["qa"]["result"] is None
    r = client.post("/api/extension/qa-result", json={"jobId": second["jobId"], "workerId": "prof1-q2",
                                                       "raw": "Inspection Verdict: REJECTED\n\n=== FOLLOW-UP ANSWER ===\n\n"
                                                              "Inspection Verdict: APPROVED\nScore: 94/100"}).json()
    res = client.get(f"/api/design-jobs/{second['jobId']}").json()["qa"]["result"]
    assert r["verdict"] == "PASS" and res["score"] == 94 and res["estimated"] is False
    assert "APPROVED" in res["summaryVi"] and "REJECTED" not in res["summaryVi"]
    # "85/100" as the JSON score works too
    from pod_studio.services.design_jobs import normalize_qa_result
    assert normalize_qa_result({"score": "85/100"})["score"] == 85


def test_gemini_own_nested_json_schema_is_read(client, empty_qa_queue):
    _finished_batch(client, [(1, 2, 3), (4, 5, 6)])
    first, second = client.get(qa_url()).json()["job"], client.get(qa_url("prof1-q2")).json()["job"]
    raw = ('JSON\n{"inspection": {"mockup_image": "1_mockup_goc.jpg", "garment": {"type": "t-shirt"},'
           ' "overall_score": "9/10", "verdict": "APPROVED", "summary": "Khớp bản gốc"}}')
    r = client.post("/api/extension/qa-result", json={"jobId": first["jobId"], "workerId": "prof1-q1", "raw": raw}).json()
    res = client.get(f"/api/design-jobs/{first['jobId']}").json()["qa"]["result"]
    assert r["verdict"] == "WARN" and res["score"] == 90 and res["summaryVi"] == "Khớp bản gốc"  # 90 is not > 90
    raw = '{"comparison": {"identical": false, "verdict": "REJECTED (Do Not Print)"}}'
    r = client.post("/api/extension/qa-result", json={"jobId": second["jobId"], "workerId": "prof1-q2", "raw": raw}).json()
    assert r["qa"] == "QA_PENDING"  # Gemini's own JSON without a score: graded again
    # The JSON describing the images (what Gemini answered when it ignored the schema): no score → no grade.
    client.get(qa_url("prof1-q2"))
    raw = ('JSON\n{"mockup_image": "1_mockup_goc.jpg", "extracted_design_image": "2_design_da_tach.jpg", '
           '"match": true, "elements": {"text": "radiohead"}}')
    r = client.post("/api/extension/qa-result", json={"jobId": second["jobId"], "workerId": "prof1-q2", "raw": raw}).json()
    assert r["qa"] == "QA_PENDING"
    assert client.get(f"/api/design-jobs/{second['jobId']}").json()["qa"]["result"] is None


def _floral(width=400) -> Image.Image:
    """Brown branches enclosing pure-white gaps, leaves 3 px apart, a warm
    ivory body with shading and a cream petal, drawn 4x and downscaled
    (anti-aliased), saved as JPEG like an AI output."""
    k = 4
    big = Image.new("RGB", (width * k, width * k), "white")
    d = ImageDraw.Draw(big)
    s = lambda *v: [x * k for x in v]
    for box in [(20, 20, 380, 20), (20, 20, 20, 380), (380, 20, 380, 380), (20, 380, 380, 380), (20, 160, 380, 160)]:
        d.line(s(*box), fill=(110, 70, 35), width=6 * k)
    for x in range(40, 340, 23):
        d.ellipse(s(x, 30, x + 20, 50), fill=(40, 110, 50))  # leaves, 3 px gaps
    body = Image.new("RGB", (200 * k, 120 * k))
    bd = ImageDraw.Draw(body)
    for y in range(120 * k):
        t = y / (120 * k)
        bd.line([(0, y), (200 * k, y)], fill=(int(250 - 20 * t), int(244 - 24 * t), int(232 - 30 * t)))
    mask = Image.new("L", body.size, 0)
    ImageDraw.Draw(mask).ellipse([0, 0, 200 * k, 120 * k], fill=255)
    big.paste(body, s(100, 220), mask)
    d.ellipse(s(100, 220, 300, 340), outline=(90, 60, 40), width=4 * k)
    d.ellipse(s(280, 70, 340, 130), fill=(246, 236, 214))  # cream petal
    small = big.resize((width, width), Image.LANCZOS)
    return Image.open(io.BytesIO(encode(small, "JPEG"))).convert("RGB")


def test_auto_removes_enclosed_white_gaps_keeps_shaded_ivory_and_cleans_leaf_gaps(client):
    image = _floral()
    done, png = _cutout_of(client, image)
    cut = done["cutout"]
    alpha = png.getchannel("A")
    assert alpha.getpixel((200, 100)) == 0      # white gap enclosed by branches
    assert alpha.getpixel((60, 300)) == 0       # big enclosed white area beside the body
    assert alpha.getpixel((200, 280)) == 255    # shaded ivory body kept
    assert alpha.getpixel((310, 100)) == 255    # cream petal kept
    assert cut["white_holes_removed"] >= 2 and cut["fringe_pixels_cleaned"] > 0
    # Leaf gaps: no pale, mostly opaque pixel left between the leaves.
    rgba = np.array(png)
    gaps = rgba[30:50, 40:340]
    pale = (gaps[..., :3].min(axis=2) > 190) & (gaps[..., 3] > 128)
    assert pale.sum() <= 3, pale.sum()


def test_keep_mode_still_keeps_enclosed_white(client):
    job = _claimed_job(client)
    client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "image": _b64(_floral())})
    res = client.post(f"/api/design-jobs/{job['jobId']}/cutout", json={"holes": "keep"}).json()["cutout"]
    png = Image.open(io.BytesIO(client.get(res["download_url"]).content))
    assert png.getchannel("A").getpixel((200, 100)) == 255


def test_thin_mode_keeps_big_white_fills_but_removes_letter_counters(client):
    job = _claimed_job(client)
    client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "image": _b64(_design_with_text())})
    res = client.post(f"/api/design-jobs/{job['jobId']}/cutout", json={"holes": "thin"}).json()["cutout"]
    png = Image.open(io.BytesIO(client.get(res["download_url"]).content))
    assert res["holes"] == "thin" and res["white_holes_removed"] == 0
    assert png.getpixel((235, 145)) == (255, 255, 255, 255)  # white eye kept
    assert png.getchannel("A").getpixel((70, 120)) == 0      # inside of the "O" removed



# ---- Chroma-Key (#FF00FF / #00FF00 background drawn by ChatGPT) ---------------

def _chroma_design(key: str) -> Image.Image:
    """White body, white letters, cream petal, white eye in a black head,
    green leaves and enclosed gaps, on a key background (anti-aliased, noisy)."""
    k = 4
    big = Image.new("RGB", (400 * k, 400 * k), key)
    d = ImageDraw.Draw(big)
    s = lambda *v: [x * k for x in v]
    for box in [(20, 20, 380, 20), (20, 20, 20, 380), (380, 20, 380, 380), (20, 380, 380, 380), (20, 160, 380, 160)]:
        d.line(s(*box), fill=(110, 70, 35), width=6 * k)
    for x in range(40, 340, 23):
        d.ellipse(s(x, 30, x + 20, 50), fill=(40, 110, 50))
    d.ellipse(s(100, 220, 300, 340), fill=(255, 255, 255), outline=(90, 60, 40), width=3 * k)
    d.ellipse(s(280, 70, 340, 130), fill=(255, 253, 208))
    d.ellipse(s(40, 200, 90, 250), fill=(10, 10, 10))
    d.ellipse(s(58, 218, 72, 232), fill="white")
    d.ellipse(s(150, 60, 230, 140), outline="white", width=12 * k)  # white "O"
    small = np.asarray(big.resize((400, 400), Image.LANCZOS)).astype(np.int16)
    noise = np.random.default_rng(1).integers(-4, 5, small.shape)
    return Image.fromarray(np.clip(small + noise, 0, 255).astype(np.uint8))


@pytest.mark.parametrize("key", ["#FF00FF", "#00FF00"])
def test_chroma_key_removes_every_gap_and_keeps_all_white_details(client, key):
    done, png = _cutout_of(client, _chroma_design(key))
    cut = done["cutout"]
    assert (cut["method"], cut["chroma_key"], cut["chroma_fallback"]) == ("chroma", key, False)
    rgba = np.array(png)
    # (post-processing auto-crops: find the offset via the frame's corner)
    ys, xs = np.nonzero(rgba[..., 3] > 0)
    oy, ox = ys.min() - 17, xs.min() - 17
    at = lambda x, y: rgba[y + oy, x + ox]
    assert at(200, 100)[3] == 0 and at(190, 100)[3] == 0     # enclosed gap; inside the white "O"
    assert at(60, 300)[3] == 0 and at(153, 40)[3] == 0      # big enclosed area; 3 px gap between leaves
    assert tuple(at(200, 280)) == (255, 255, 255, 255) or min(at(200, 280)[:3]) >= 250  # white body
    assert at(200, 280)[3] == 255 and at(310, 100)[3] == 255 and at(65, 225)[3] == 255  # body, cream, eye
    assert min(at(65, 225)[:3]) >= 245 and at(310, 100)[2] < 225   # eye stays white; cream stays cream
    assert at(155, 100)[3] == 255 and min(at(155, 100)[:3]) >= 245  # white letter stroke kept
    # No key-coloured rim on semi-transparent edges.
    semi = (rgba[..., 3] > 0) & (rgba[..., 3] < 255)
    rgb = rgba[..., :3].astype(int)
    if key == "#FF00FF":
        tint = np.minimum(rgb[..., 0], rgb[..., 2]) - rgb[..., 1]
    else:
        tint = rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2])
    assert semi.sum() > 50 and (tint[semi] > 20).mean() < 0.02


def test_chroma_key_is_picked_from_the_photo_and_sent_in_the_prompt(client):
    leafy = Image.new("RGB", (300, 300), (235, 230, 220))
    ImageDraw.Draw(leafy).rectangle([80, 80, 220, 220], fill=(70, 110, 50))  # olive / green artwork
    pink = Image.new("RGB", (300, 300), (235, 230, 220))
    ImageDraw.Draw(pink).rectangle([80, 80, 220, 220], fill=(200, 60, 160))  # magenta / pink artwork
    for image, expected in ((leafy, "#FF00FF"), (pink, "#00FF00")):
        res = client.post("/api/design-jobs", files={"file": ("a.jpg", encode(image, "JPEG"), "image/jpeg")})
        job = res.json()
        assert job["chromaKey"] == expected, (expected, job["chromaKey"])
        assert expected in job["prompt"] and "MANDATORY BACKGROUND RULE" in job["backgroundInstruction"]


def test_white_method_batch_keeps_white_prompt(client):
    batch = client.post("/api/batches", json={"total": 1, "options": {"method": "design"}}).json()
    image = Image.new("RGB", (200, 200), "white")
    job = client.post("/api/design-jobs", data={"batch_id": batch["batchId"]},
                      files={"file": ("a.jpg", encode(image, "JPEG"), "image/jpeg")}).json()
    assert job["chromaKey"] is None and "#FFFFFF" in job["prompt"] and job["backgroundInstruction"] is None


# ---- Lượt chạy (QA > 90, tối đa 3 lượt) ----------------------------------------
def _run_batch(client, colors):
    batch = client.post("/api/batches", json={"total": len(colors)}).json()
    assert batch["autoRetryQaFail"] is True and "flow" not in batch and "autoListingOnPass" not in batch
    for index, color in enumerate(colors):
        _upload(client, encode_png(Image.new("RGB", (60, 80), color)), name=f"IMG_{index + 1}.jpg",
                batch_id=batch["batchId"], index=str(index))
    for _ in colors:
        job = client.get(NEXT_JOB).json()["job"]
        client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "image": _b64(_colored_design((0, 150, 0)))})
    return batch["batchId"]


def test_unpassed_photo_is_redone_in_the_next_run_then_the_batch_stops(client, empty_qa_queue):
    batch_id = _run_batch(client, [(10, 10, 10), (20, 20, 20)])
    _grade(client, 95)
    redo, res = _grade(client, 82)
    assert res["regenerated"] is True
    assert client.get(f"/api/batches/{batch_id}").json()["batch"]["run"] == 2
    _redo(client, redo)
    _grade(client, 96)
    batch = client.get(f"/api/batches/{batch_id}").json()["batch"]
    assert batch["runsDone"] is True and batch["run"] == 2
    assert client.get(NEXT_JOB).json()["job"] is None  # nothing else queued after the design: no listing step


def test_photo_still_not_passed_after_3_runs_keeps_its_best_attempt(client, empty_qa_queue):
    batch_id = _run_batch(client, [(30, 30, 30), (40, 40, 40)])
    _grade(client, 93)
    bad, _ = _grade(client, 80)
    for score in (86, 84):  # runs 2 and 3 still not > 90
        _redo(client, bad)
        _grade(client, score)
    summary = client.get(f"/api/batches/{batch_id}").json()
    assert summary["batch"]["runsDone"] is True and summary["batch"]["run"] == 3
    jobs = {j["jobId"]: j for j in summary["jobs"]}
    assert jobs[bad]["runsExhausted"] is True and jobs[bad]["qa"]["result"]["score"] == 86  # best of the 3 runs
    assert client.get(NEXT_JOB).json()["job"] is None


def test_listing_endpoints_are_gone(client):
    for method, url in (("get", "/api/listing-options"), ("post", "/api/listings/x/rerun"),
                        ("get", "/api/batches/" + "0" * 32 + "/full-zip")):
        assert getattr(client, method)(url).status_code in (404, 405)


def test_extension_reload_releases_every_job_of_that_profile(client, empty_qa_queue):
    other = _claimed_job(client, worker="fff999-1")
    client.app.state.active_profile = None  # single-profile lock: let the second profile in
    mine = _claimed_job(client, worker="abc123-2")
    res = client.post("/api/extension/release-profile", json={"profileInstanceId": "abc123"}).json()
    assert res["released"] == [mine["jobId"]]
    assert client.get(f"/api/design-jobs/{mine['jobId']}").json()["status"] == "PENDING"
    assert client.get(f"/api/design-jobs/{other['jobId']}").json()["status"] == "PROCESSING"
    assert client.post("/api/extension/release-profile", json={"profileInstanceId": "../x"}).status_code == 400
    client.post("/api/extension/release-profile", json={"profileInstanceId": "fff999"})


def test_design_prompt_demands_open_counters_clean_edges_and_a_final_check():
    from pod_studio.services.design_jobs import DESIGN_PROMPT, chroma_instruction

    for phrase in ("region by region", "NEGATIVE SPACE", "O, A, B, D, P, Q, R, a, b, d, e, g", "never bridge it",
                   "never leave the shirt's fabric colour", "CLEAN EDGES", "no halo", "letter by letter",
                   "FINAL CHECK"):
        assert phrase in DESIGN_PROMPT
    for key in CHROMA_KEYS:
        prompt = design_prompt(key)
        assert f"({key}) background" in prompt and "white (#FFFFFF)" not in prompt
        rule = chroma_instruction(key)  # also appended to a custom popup prompt by the extension
        assert f"these must be {key}, never filled solid" in rule and "e, g, o, p, q" in rule


def test_design_prompt_keeps_tiny_marks_true_tones_and_the_whole_design():
    from pod_studio.services.design_jobs import DESIGN_PROMPT, qa_feedback

    for phrase in ("™", "faded", "never invert", "never thicker", "never crop", "knocked out of a dark shape"):
        assert phrase in DESIGN_PROMPT
    note = qa_feedback({"result": {"score": 82, "textNote": "Thiếu ký hiệu TM", "visualNote": "Màu tươi hơn", "summaryVi": ""}})
    assert "82/100" in note and "Thiếu ký hiệu TM" in note and "Fix every one" in note
    assert qa_feedback({"status": "QA_ERROR"}) == ""


# ---- Chọn Design → tải PNG chuẩn Photoshop -----------------------------------------
def test_photoshop_png_and_selected_zip(client, empty_qa_queue):
    batch_id, ids = _finished_batch(client, [(200, 0, 0), (0, 0, 200), (0, 150, 0)])
    jobs = {j["jobId"]: j for j in client.get(f"/api/batches/{batch_id}").json()["jobs"]}
    first = jobs[ids[0]]
    stem = first["image"]["filename"].rsplit(".", 1)[0]

    res = client.get(f"/api/design-jobs/{ids[0]}/photoshop-png")
    assert res.status_code == 200 and res.headers["content-type"] == "image/png"
    assert f'{stem}_design_transparent.png' in res.headers["content-disposition"]
    png = Image.open(io.BytesIO(res.content))
    assert png.format == "PNG" and png.mode == "RGBA"
    assert png.size == (4500, 5100)  # canvas of the default nhà in (MKP, Front)
    assert round(png.info["dpi"][0]) == 300 and round(png.info["dpi"][1]) == 300
    alpha = np.asarray(png.getchannel("A"))
    assert alpha.min() == 0 and alpha.max() == 255  # a real alpha channel, not a white / checker background

    # Only the chosen designs, each named after its photo; an id sent twice is counted once.
    names = zipfile.ZipFile(io.BytesIO(client.get(
        f"/api/design-jobs/photoshop-zip?ids={ids[0]},{ids[2]}").content)).namelist()
    assert len(names) == 2 and all(n.endswith("_design_transparent.png") for n in names)
    assert names[0] == f"{stem}_design_transparent.png"
    same = zipfile.ZipFile(io.BytesIO(client.get(
        f"/api/design-jobs/photoshop-zip?ids={ids[0]},{ids[0]},{ids[1]}").content))
    assert len(same.namelist()) == 2
    inside = Image.open(io.BytesIO(same.read(same.namelist()[0])))
    assert inside.mode == "RGBA" and round(inside.info["dpi"][0]) == 300 and inside.size == png.size

    assert client.get("/api/design-jobs/photoshop-zip?ids=").status_code == 400
    assert client.get("/api/design-jobs/photoshop-zip?ids=../etc").status_code == 400


def test_photoshop_export_never_has_a_filled_background(client, empty_qa_queue, tmp_path):
    from pod_studio.services.design_jobs import CUTOUT_DONE

    batch_id, ids = _finished_batch(client, [(200, 0, 0)])
    store = client.app.state.design_jobs
    job = store.get(ids[0])
    path = client.app.state.settings.output_dir / f"{job['cutout']['final']['id']}.png"
    assert job["cutout"]["status"] == CUTOUT_DONE
    keep = path.read_bytes()
    try:
        # A design file left with a solid black background (and a magenta-free check of hidden colours).
        solid = Image.new("RGBA", (300, 300), (0, 0, 0, 255))
        ImageDraw.Draw(solid).ellipse([80, 80, 220, 220], fill=(230, 200, 40, 255))
        solid.save(path)
        res = client.get(f"/api/design-jobs/{ids[0]}/photoshop-png")
        assert res.headers["content-type"] == "image/png" and res.headers["x-content-type-options"] == "nosniff"
        assert res.content[:8] == b"\x89PNG\r\n\x1a\n" and ".png" in res.headers["content-disposition"]
        png = Image.open(io.BytesIO(res.content))
        assert png.mode == "RGBA" and round(png.info["dpi"][0]) == 300
        alpha = np.asarray(png.getchannel("A"))
        assert png.size == (4500, 5100)
        assert alpha[0, 0] == 0 and alpha[2550, 2250] == 255  # black background → alpha 0, artwork kept
        # Hidden colour of transparent pixels = nearest artwork colour, never the chroma magenta.
        keyed = Image.new("RGBA", (200, 200), (255, 0, 255, 0))
        ImageDraw.Draw(keyed).rectangle([60, 60, 140, 140], fill=(10, 10, 10, 255))
        keyed.save(path)
        arr = np.asarray(Image.open(io.BytesIO(client.get(f"/api/design-jobs/{ids[0]}/photoshop-png").content)))
        magenta = (arr[..., 0] > 200) & (arr[..., 2] > 200) & (arr[..., 1] < 80)
        assert arr[0, 0, 3] == 0 and not magenta.any() and tuple(arr[2550, 2250]) == (10, 10, 10, 255)
    finally:
        path.write_bytes(keep)


# ---- Xuất cố định 4x (AI Real-ESRGAN / Lanczos dự phòng) + file nền trắng ----------
def test_download_fits_the_print_canvas_with_clean_alpha_and_300_dpi(client, empty_qa_queue):
    batch_id, ids = _finished_batch(client, [(200, 0, 0)])
    client.post(f"/api/design-jobs/{ids[0]}/print", json={"provider": "Burger", "area": "back"})
    job = next(j for j in client.get(f"/api/batches/{batch_id}").json()["jobs"] if j["jobId"] == ids[0])
    final = Image.open(io.BytesIO(client.get(job["cutout"]["final"]["download_url"]).content)).convert("RGBA")
    assert job["print"] == {"provider": "Burger", "area": "back", "width": 4200, "height": 4800}
    assert (job["upscale"]["width"], job["upscale"]["height"]) == (4200, 4800)  # shown before downloading

    png = Image.open(io.BytesIO(client.get(f"/api/design-jobs/{ids[0]}/photoshop-png").content))
    assert png.size == (4200, 4800) and png.mode == "RGBA"
    assert round(png.info["dpi"][0]) == 300 and round(png.info["dpi"][1]) == 300
    alpha = np.asarray(png.getchannel("A"))
    assert not ((alpha > 0) & (alpha < 3)).any()  # no faint ghost pixels from resampling
    # Fitted, never stretched: the design's box keeps its aspect ratio and is centred.
    ys, xs = np.nonzero(alpha > 127)
    box_w, box_h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    src = np.asarray(final.getchannel("A")) > 127
    sy, sx = np.nonzero(src)
    src_w, src_h = sx.max() - sx.min() + 1, sy.max() - sy.min() + 1
    assert abs(box_w / box_h - src_w / src_h) < 0.02
    assert abs((xs.min() + xs.max()) / 2 - 2100) < 30 and abs((ys.min() + ys.max()) / 2 - 2400) < 30
    scale = min(4200 / final.width, 4800 / final.height)
    assert abs(box_w - src_w * scale) < 12  # as large as the canvas allows
    # Opaque artwork keeps its colour.
    centre = np.asarray(png)[(ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2]
    assert centre[3] == 255 and np.abs(centre[:3].astype(int) - [200, 0, 0]).max() <= 6
    info = client.get("/api/output-settings").json()
    assert info["scale"] == 4 and info["dpi"] == 300 and info["engine"] == "lanczos"


def test_design_without_print_provider_is_still_exported_at_4x(client, empty_qa_queue):
    _batch_id, ids = _finished_batch(client, [(200, 0, 0)])
    client.app.state.design_jobs._jobs[ids[0]]["print"] = None  # made before print providers existed
    job = client.get(f"/api/design-jobs/{ids[0]}").json()
    final = Image.open(io.BytesIO(client.get(job["cutout"]["final"]["download_url"]).content)).convert("RGBA")
    png = Image.open(io.BytesIO(client.get(f"/api/design-jobs/{ids[0]}/photoshop-png").content))
    assert png.size == (final.width * 4, final.height * 4) and png.mode == "RGBA"
    alpha, src_alpha = np.asarray(png.getchannel("A")), np.asarray(final.getchannel("A"))
    far = cv2.dilate((src_alpha > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
    assert (alpha[np.repeat(np.repeat(far, 4, 0), 4, 1)] == 0).all()


def test_white_background_png_and_zip(client, empty_qa_queue):
    _batch_id, ids = _finished_batch(client, [(200, 0, 0), (0, 0, 200)])
    transparent = Image.open(io.BytesIO(client.get(f"/api/design-jobs/{ids[0]}/photoshop-png").content))
    res = client.get(f"/api/design-jobs/{ids[0]}/photoshop-png?bg=white")
    assert res.status_code == 200 and "_white_bg.png" in res.headers["content-disposition"]
    white = Image.open(io.BytesIO(res.content))
    assert white.mode == "RGB" and white.size == transparent.size and round(white.info["dpi"][0]) == 300
    arr, alpha = np.asarray(white), np.asarray(transparent.getchannel("A"))
    assert (arr[alpha == 0] == 255).all()  # background pure #FFFFFF, never black
    solid = alpha == 255
    assert np.array_equal(arr[solid], np.asarray(transparent)[solid][:, :3])  # same design pixels

    archive = zipfile.ZipFile(io.BytesIO(client.get(
        f"/api/design-jobs/photoshop-zip?ids={ids[0]},{ids[1]}&bg=both").content))
    names = archive.namelist()
    assert len(names) == 4
    assert sum(n.endswith("_white_bg.png") for n in names) == 2
    assert sum(n.endswith("_design_transparent.png") for n in names) == 2
    for n in names:
        im = Image.open(io.BytesIO(archive.read(n)))
        assert im.mode == ("RGB" if n.endswith("_white_bg.png") else "RGBA") and round(im.info["dpi"][0]) == 300
        assert im.width % 4 == 0 and im.height % 4 == 0
    assert client.get(f"/api/design-jobs/{ids[0]}/photoshop-png?bg=both").status_code == 400


# ---- Chọn nhà in + vùng in, rồi mới bấm Tách design -------------------------
def test_print_provider_catalog_matches_the_required_sizes(client):
    data = client.get("/api/print-providers").json()
    sizes = {(p["id"], a["id"]): (a["width"], a["height"]) for p in data["providers"] for a in p["areas"]}
    assert sizes == {
        ("MKP", "front"): (4500, 5100), ("MKP", "back"): (4500, 5100),
        ("Pressify", "front"): (4500, 5100), ("Pressify", "back"): (4500, 5100),
        ("Burger", "front"): (4200, 4800), ("Burger", "back"): (4200, 4800),
    }
    assert data["defaultProvider"] == "MKP" and data["defaultArea"] == "front" and data["dpi"] == 300


def test_upload_waits_for_print_config_and_the_start_button(client, empty_queue):
    batch = client.post("/api/batches", json={"total": 2}).json()
    png = encode_png(Image.new("RGB", (64, 64), "red"))
    a = _upload(client, png, "a.png", batch_id=batch["batchId"], index="0", start="false").json()
    b = _upload(client, png, "b.png", batch_id=batch["batchId"], index="1", start="false").json()
    assert a["status"] == b["status"] == "DRAFT"
    assert a["print"] == {"provider": "MKP", "area": "front", "width": 4500, "height": 5100}
    # Nothing is extracted on upload: the extension gets no job.
    assert client.get(NEXT_JOB).json()["job"] is None
    summary = client.get(f"/api/batches/{batch['batchId']}").json()
    assert summary["counts"]["DRAFT"] == 2 and summary["counts"]["PENDING"] == 0

    # "Áp dụng cho tất cả", then one design changed on its own.
    res = client.post(f"/api/batches/{batch['batchId']}/print", json={"provider": "Pressify", "area": "back"})
    assert res.json() == {"updated": 2}
    b = client.post(f"/api/design-jobs/{b['jobId']}/print", json={"provider": "Burger", "area": "front"}).json()
    assert b["print"] == {"provider": "Burger", "area": "front", "width": 4200, "height": 4800}
    assert client.get(f"/api/design-jobs/{a['jobId']}").json()["print"]["provider"] == "Pressify"
    bad = client.post(f"/api/design-jobs/{a['jobId']}/print", json={"provider": "Printful", "area": "front"})
    assert bad.status_code == 400
    bad = client.post(f"/api/design-jobs/{a['jobId']}/print", json={"provider": "MKP", "area": "sleeve"})
    assert bad.status_code == 400

    # "Tách design này": only that one is queued.
    started = client.post(f"/api/design-jobs/{a['jobId']}/start").json()
    assert started["status"] == "PENDING"
    job = client.get(NEXT_JOB).json()["job"]
    assert job["jobId"] == a["jobId"] and client.get(NEXT_JOB).json()["job"] is None
    # "Tách tất cả": the remaining draft only; pressing again queues nothing twice.
    assert client.post(f"/api/batches/{batch['batchId']}/start").json()["started"] == 1
    assert client.post(f"/api/batches/{batch['batchId']}/start").json()["started"] == 0
    assert client.post(f"/api/design-jobs/{a['jobId']}/start").json()["status"] == "PROCESSING"
    assert client.get(NEXT_JOB).json()["job"]["jobId"] == b["jobId"]


def test_upload_rejects_an_unknown_print_provider(client):
    res = _upload(client, encode_png(Image.new("RGB", (64, 64), "red")), print_provider="Nope")
    assert res.status_code == 400 and res.json()["error"]["code"] == "invalid_print_provider"


def test_runs_ignore_designs_not_started_yet(client, empty_queue):
    store = client.app.state.design_jobs
    batch = client.post("/api/batches", json={"total": 2}).json()
    png = encode_png(Image.new("RGB", (64, 64), "red"))
    _upload(client, png, "a.png", batch_id=batch["batchId"], index="0", start="false")
    _upload(client, png, "b.png", batch_id=batch["batchId"], index="1", start="false")
    jobs = store.batch_jobs(batch["batchId"])
    assert store._run_over(store.get_batch(batch["batchId"]), jobs) is False  # nothing started: no run yet


# ---- Chế độ Prompt: Prompt 1 (luồng cũ, 1 tin nhắn) / Prompt 2 (2 chặng, JSON đặc tả) ----
_SPEC_REPLY = """json
Copy code
{
  "layout": {"aspect_ratio": "4:5", "blocks": [{"name": "title", "kind": "text", "top_pct": 5}]},
  "text_lines": [{"text": "HOUSES & HUMANS", "case": "upper"}],
  "negative_spaces": [{"where": "inside the O and the U", "note": "shirt shows through"}],
  "must_not": ["do not add an outline to the letters"],
  "tailored_prompt": "Redraw the print: line 1 \\"HOUSES & HUMANS\\" ... on a flat #FF00FF background.",
}
"""


def test_prompt_mode_catalog_is_extensible_config():
    from pod_studio.core.prompt_modes import PROMPT_MODES, catalog, prompt_mode

    data = catalog()
    assert data["defaultMode"] == "prompt_1" and [m["id"] for m in data["modes"]] == ["prompt_1", "prompt_2"]
    assert PROMPT_MODES["prompt_1"].stages == 1 and PROMPT_MODES["prompt_2"].stages == 2
    assert PROMPT_MODES["prompt_2"].chroma_key == "#FF00FF"
    assert prompt_mode(None).id == prompt_mode("").id == "prompt_1"  # designs made before modes existed


def test_prompt_1_keeps_the_single_message_flow(client, empty_queue):
    created = _upload(client, encode_png(Image.new("RGB", (64, 64), "red"))).json()
    assert created["promptMode"] == "prompt_1"
    job = client.get(next_job_url("prof1-1")).json()["job"]
    assert job["jobId"] == created["jobId"] and job["prompt"] == created["prompt"]
    assert not {"analysisPrompt", "imagePromptTemplate", "tailoredPlaceholder"} & set(job)  # extension: 1 message


def test_prompt_2_job_carries_both_stage_prompts_for_its_print_area(client, empty_queue):
    from pod_studio.services.design_jobs import TAILORED_PLACEHOLDER

    created = _upload(client, encode_png(Image.new("RGB", (64, 64), "red")), print_provider="Burger",
                      print_area="back", prompt_mode="prompt_2", prompt_hint="giữ nguyên ngôi sao").json()
    job = client.get(next_job_url("prof1-1")).json()["job"]
    assert job["jobId"] == created["jobId"] and job["promptMode"] == "prompt_2"
    analysis, image = job["analysisPrompt"], job["imagePromptTemplate"]
    for key in ('"layout"', '"text_lines"', '"symbols"', '"graphics"', '"palette"', '"surface"',
                '"negative_spaces"', '"must_not"', '"tailored_prompt"'):
        assert key in analysis
    assert "text only" in analysis and "top to bottom and from left to right" in analysis
    assert "about 5% on every side" in analysis and "solid #FF00FF background that also fills every negative space" in analysis
    assert "back of the garment" in analysis and "4200x4800" in analysis and "giữ nguyên ngôi sao" in analysis
    assert image.count(TAILORED_PLACEHOLDER) == 1 and job["tailoredPlaceholder"] == TAILORED_PLACEHOLDER
    assert "#FF00FF" in image and "MANDATORY BACKGROUND RULE" in image  # standing rules + magenta, always
    assert job["prompt"] and TAILORED_PLACEHOLDER not in job["prompt"]  # popup custom prompt / old extension


def test_prompt_mode_is_chosen_per_design_and_for_the_whole_batch(client, empty_queue):
    batch = client.post("/api/batches", json={"total": 2}).json()
    ids = [_upload(client, encode_png(Image.new("RGB", (64, 64), c)), batch_id=batch["batchId"], start="false").json()["jobId"]
           for c in ("red", "blue")]
    res = client.post(f"/api/batches/{batch['batchId']}/print", json={"promptMode": "prompt_2"})
    assert res.json() == {"updated": 2}
    one = client.post(f"/api/design-jobs/{ids[0]}/print", json={"provider": "Burger", "area": "back"}).json()
    assert one["promptMode"] == "prompt_2" and one["print"]["width"] == 4200  # a value left out is kept
    back = client.post(f"/api/design-jobs/{ids[1]}/print", json={"promptMode": "prompt_1"}).json()
    assert back["promptMode"] == "prompt_1" and back["print"]["provider"] == "MKP"
    assert client.post(f"/api/design-jobs/{ids[1]}/print", json={"promptMode": "prompt_9"}).status_code == 400
    assert client.get(next_job_url("prof1-1")).json()["job"] is None  # still DRAFT: nothing runs before Tách
    client.post(f"/api/batches/{batch['batchId']}/start", json={})
    first = client.get(next_job_url("prof1-1")).json()["job"]
    second = client.get(next_job_url("prof1-2")).json()["job"]
    assert first["jobId"] == ids[0] and "analysisPrompt" in first and "4200x4800" in first["analysisPrompt"]
    assert second["jobId"] == ids[1] and "analysisPrompt" not in second
    assert client.get("/api/prompt-modes").json()["defaultMode"] == "prompt_1"


def test_upload_rejects_an_unknown_prompt_mode(client, empty_queue):
    res = _upload(client, encode_png(Image.new("RGB", (64, 64), "red")), prompt_mode="prompt_x")
    assert res.status_code == 400 and res.json()["error"]["code"] == "invalid_prompt_mode"


def test_parse_analysis_reply():
    from pod_studio.services.design_jobs import parse_analysis_reply

    spec, tailored = parse_analysis_reply(_SPEC_REPLY)  # code-box label + trailing comma
    assert tailored.startswith("Redraw the print") and "tailored_prompt" not in spec
    assert spec["negative_spaces"][0]["where"] == "inside the O and the U"
    old = "<<<TAILORED_IMAGE_PROMPT\n1. LAYOUT: 4:5\nTAILORED_IMAGE_PROMPT>>>"
    assert parse_analysis_reply(old) == (None, "1. LAYOUT: 4:5")
    assert parse_analysis_reply("Sorry, I can't.") == (None, None)


def test_analysis_spec_and_tailored_prompt_are_stored_per_attempt(client, empty_queue):
    created = _upload(client, encode_png(Image.new("RGB", (64, 64), "red")), prompt_mode="prompt_2").json()
    job = client.get(next_job_url("prof1-1")).json()["job"]
    assert job["jobId"] == created["jobId"]
    res = client.post("/api/extension/tailored-prompt", json={"jobId": job["jobId"], "workerId": "prof1-1",
                                                              "reply": _SPEC_REPLY})
    assert res.status_code == 200 and res.json()["tailoredPrompt"].startswith("Redraw") and res.json()["hasSpec"]
    data = client.get(f"/api/design-jobs/{job['jobId']}/tailored-prompt").json()
    assert data["current"]["mode"] == "prompt_2" and data["current"]["spec"]["layout"]["aspect_ratio"] == "4:5"
    folder = client.app.state.settings.jobs_dir / job["jobId"]
    assert "HOUSES" in next(folder.glob("tailored_prompt_run1_*.txt")).read_text(encoding="utf-8")
    assert json.loads(next(folder.glob("analysis_spec_run1_*.json")).read_text(encoding="utf-8"))["must_not"]
    bad = client.post("/api/extension/tailored-prompt", json={"jobId": job["jobId"], "reply": "no prompt"})
    assert bad.status_code == 422


def test_batch_dashboard_stays_light(client, empty_queue):
    batch = client.post("/api/batches", json={"total": 1}).json()
    _upload(client, encode_png(Image.new("RGB", (64, 64), "red")), batch_id=batch["batchId"], prompt_mode="prompt_2")
    job_id = client.get(next_job_url("prof1-1")).json()["job"]["jobId"]
    client.post("/api/extension/tailored-prompt", json={"jobId": job_id, "reply": _SPEC_REPLY})
    job = client.get(f"/api/batches/{batch['batchId']}").json()["jobs"][0]
    assert job["twoStage"] is True and job["tailoredPrompt"]["hasSpec"] is True and "spec" not in job["tailoredPrompt"]
    assert not {"analysisPrompt", "imagePromptTemplate", "prompt", "history"} & set(job)


# ---- Design kẹt "Đang tách… 273s": bước thật, tự giao lại, giao lại tay, nhận ảnh muộn ----
def _hb(client, active, profile="prof1"):
    return client.post("/api/extension/heartbeat", json={
        "profileId": profile, "version": "3.3.0", "running": True, "tabCount": 1, "busyTabs": len(active),
        "activeJobs": active})


def _recent(store, job_id, key, seconds):
    store._jobs[job_id][key] = (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")


def test_heartbeat_steps_are_timed_and_shown(client, empty_queue):
    job = _claimed_job(client, "prof1-1")
    _hb(client, [{"jobId": job["jobId"], "workerId": "prof1-1", "step": "Đang chờ kết quả..."}])
    rec = client.get(f"/api/design-jobs/{job['jobId']}").json()
    assert rec["stage"]["name"] == "Đang chờ kết quả..." and rec["stageSeenAt"]
    assert [s["name"] for s in rec["steps"]] == ["Đã nhận job (ChatGPT)", "Đang chờ kết quả..."]
    assert rec["steps"][0]["seconds"] is not None and rec["status"] == "PROCESSING"


def test_design_the_extension_lost_goes_back_to_the_queue_in_seconds(client, empty_queue):
    store = client.app.state.design_jobs
    job = _claimed_job(client, "prof1-1")
    _hb(client, [])  # just claimed: the tab may not have reported it yet
    assert store.get(job["jobId"])["status"] == "PROCESSING"
    _recent(store, job["jobId"], "claimedAt", 40)
    _hb(client, [])  # first heartbeat without it: noted
    assert store.get(job["jobId"])["status"] == "PROCESSING" and store.get(job["jobId"])["missingSince"]
    _hb(client, [], profile="other")  # another profile's heartbeat says nothing about it
    _recent(store, job["jobId"], "missingSince", 31)
    _hb(client, [])
    rec = store.get(job["jobId"])
    assert rec["status"] == "PENDING" and "không còn giữ Design này" in rec["lastError"] and rec["retries"] == 1


def test_listed_design_is_not_requeued_and_old_extensions_are_left_alone(client, empty_queue):
    store = client.app.state.design_jobs
    job = _claimed_job(client, "prof1-1")
    _recent(store, job["jobId"], "claimedAt", 200)
    _hb(client, [{"jobId": job["jobId"], "workerId": "prof1-1", "step": "Đang gửi kết quả về Web App"}])
    client.post("/api/extension/heartbeat", json={"profileId": "prof1", "version": "3.2.0", "running": True})
    assert store.get(job["jobId"])["status"] == "PROCESSING"  # no activeJobs field: no orphan check


def test_user_can_requeue_a_stuck_design_and_a_late_image_is_still_taken(client, empty_queue):
    job = _claimed_job(client, "prof1-1")
    res = client.post(f"/api/design-jobs/{job['jobId']}/requeue")
    assert res.status_code == 200 and res.json()["status"] == "PENDING" and "giao lại" in res.json()["lastError"]
    assert client.post(f"/api/design-jobs/{job['jobId']}/requeue").status_code == 409  # not PROCESSING any more
    late = client.post("/api/extension/submit-result", json={
        "jobId": job["jobId"], "workerId": "prof1-1", "image": _b64(_design()), "late": True})
    assert late.status_code == 200 and late.json()["status"] == "COMPLETED"  # ChatGPT's image is not lost


# ---- Gemini QA khắt khe: tiêu chí, kiểm tra kỹ thuật, PASS / RETRY / FAIL ----
_GOOD = {"text_accuracy": 98, "layout_proportion": 95, "colour_tone_stroke": 94, "sharpness_edges": 93,
         "negative_space_background": 96}


def _answer(scores=None, issues=(), overall=95):
    return {"score": overall, "status": "PASS",
            "criteria": {k: {"score": v, "note": "ok"} for k, v in (scores or _GOOD).items()},
            "issues": list(issues), "textNote": "Chữ đúng", "visualNote": "Sạch", "summaryVi": "Đạt"}


def _checks(ok=True):
    from pod_studio.services.qa_checks import _check
    return {"ok": ok, "checks": [_check("export_size", ok, "critical", "Kích thước nhà in",
                                        "Xuất 4500x5000 px, chuẩn MKP front là 4500x5100 px",
                                        "Re-export at exactly 4500x5100 px.")]}


def test_strict_qa_passes_only_a_clean_print_ready_design():
    from pod_studio.services.design_jobs import normalize_qa_result

    good = normalize_qa_result(_answer(), _checks())
    assert good["verdict"] == "PASS" and good["decision"] == "PASS" and good["blockers"] == []
    assert good["weightedScore"] == 96 and good["score"] == 95  # stricter of Gemini's grade and the weights
    typo = normalize_qa_result(_answer(issues=[{"criterion": "text_accuracy", "severity": "critical",
                                                "where": "chữ HUMANS", "problem": "thiếu chữ N", "fix": "Write HUMANS"}]))
    assert typo["decision"] == "RETRY" and typo["verdict"] == "FAIL" and "thiếu chữ N" in typo["blockers"][0]
    text_low = normalize_qa_result(_answer({**_GOOD, "text_accuracy": 93}))
    assert text_low["decision"] == "RETRY" and "cần ≥ 95" in text_low["blockers"][0]
    hole = normalize_qa_result(_answer({**_GOOD, "negative_space_background": 70}))
    assert hole["decision"] == "RETRY" and hole["score"] <= 90  # weighted score drags it down
    minor = normalize_qa_result(_answer(issues=[{"criterion": "sharpness_edges", "severity": "minor",
                                                 "where": "góc dưới", "problem": "hơi mờ", "fix": "sharper"}]))
    assert minor["decision"] == "PASS"  # a barely visible defect alone does not block
    wrong_size = normalize_qa_result(_answer(), _checks(ok=False))
    assert wrong_size["decision"] == "RETRY" and "Kích thước nhà in" in wrong_size["blockers"][0]
    legacy = normalize_qa_result({"score": 94, "status": "PASS", "textNote": "", "visualNote": "", "summaryVi": ""})
    assert legacy["verdict"] == "PASS"  # old 5-key answer still understood


def test_retry_feedback_lists_each_defect_with_its_fix():
    from pod_studio.services.design_jobs import normalize_qa_result, qa_feedback

    result = normalize_qa_result(_answer(issues=[{"criterion": "negative_space_background", "severity": "critical",
                                                  "where": "chữ O trong HOUSES", "problem": "lỗ bị tô kín",
                                                  "fix": "Open the hole inside the O"}]), _checks(ok=False))
    text = qa_feedback({"result": result})
    assert "chữ O trong HOUSES" in text and "FIX: Open the hole inside the O" in text
    assert "Re-export at exactly 4500x5100 px." in text and text.startswith("PREVIOUS ATTEMPT REJECTED")


def test_technical_checks_catch_size_tint_and_empty_designs(tmp_path):
    from pod_studio.services.qa_checks import run_checks

    spec = {"provider": "Burger", "area": "back", "width": 4200, "height": 4800}
    clean = Image.new("RGBA", (1050, 1200), (0, 0, 0, 0))
    ImageDraw.Draw(clean).rectangle([200, 200, 850, 1000], fill=(20, 40, 160, 255))
    clean.save(tmp_path / "clean.png")
    ok = run_checks(tmp_path / "clean.png", spec, (4200, 4800), "#FF00FF")
    assert ok["ok"] and all(c["ok"] for c in ok["checks"])
    bad_size = run_checks(tmp_path / "clean.png", spec, (4500, 5100), "#FF00FF")
    assert not bad_size["ok"] and next(c for c in bad_size["checks"] if c["id"] == "export_size")["severity"] == "critical"
    halo = clean.copy()
    ImageDraw.Draw(halo).rectangle([196, 196, 854, 1004], outline=(255, 0, 255, 128), width=4)
    halo.save(tmp_path / "halo.png")
    tinted = run_checks(tmp_path / "halo.png", spec, (4200, 4800), "#FF00FF")
    assert not tinted["ok"] and not next(c for c in tinted["checks"] if c["id"] == "key_residue")["ok"]
    Image.new("RGBA", (500, 500), (0, 0, 0, 0)).save(tmp_path / "empty.png")
    assert not run_checks(tmp_path / "empty.png", spec, (4200, 4800), "#FF00FF")["ok"]
    small = run_checks(tmp_path / "clean.png", {**spec, "width": 9000, "height": 10000}, (9000, 10000), None)
    assert next(c for c in small["checks"] if c["id"] == "source_resolution")["severity"] == "warn"


def test_qa_prompt_carries_print_context_and_result_is_logged(client, empty_qa_queue):
    batch_id, ids = _finished_batch(client, [(200, 0, 0)])
    client.post(f"/api/design-jobs/{ids[0]}/print", json={"provider": "Burger", "area": "back", "promptMode": "prompt_2"})
    job = client.get(qa_url()).json()["job"]
    prompt = job["prompt"]
    assert "Burger, back print area, exported at exactly 4200x4800 px" in prompt and "prompt_2" in prompt
    assert "O A B D P R Q 0 4 6 8 9" in prompt and "Measured by the system" in prompt and '"issues"' in prompt
    rec = client.get(f"/api/design-jobs/{ids[0]}").json()
    assert {c["id"] for c in rec["qa"]["checks"]["checks"]} >= {"export_size", "coverage", "soft_edges", "specks"}
    answer = _answer(issues=[{"criterion": "text_accuracy", "severity": "critical", "where": "dòng 2",
                              "problem": "sai chính tả", "fix": "Spell it exactly"}])
    res = client.post("/api/extension/qa-result", json={"jobId": ids[0], "workerId": "prof1-q1", "result": answer})
    assert res.status_code == 200, res.text
    redo = client.get(f"/api/design-jobs/{ids[0]}").json()  # RETRY: the run loop sent it back to ChatGPT
    done = redo["previousAttempt"]["qa"]["result"]
    assert redo["status"] == "PENDING" and redo["run"] == 2
    assert done["decision"] == "RETRY" and done["issues"][0]["where"] == "dòng 2" and done["criteria"]
    assert "dòng 2: sai chính tả → FIX: Spell it exactly" in redo["prompt"]  # the fix list goes to ChatGPT
    logs = list((client.app.state.settings.jobs_dir / ids[0]).glob("qa_run1_try*.json"))
    assert len(logs) == 1 and json.loads(logs[0].read_text(encoding="utf-8"))["result"]["decision"] == "RETRY"
    assert client.get("/api/qa-policy").json()["passScore"] == 90


# ---- image did not come back from ChatGPT: chat id, 📥 refetch, dead profiles ----

CHAT = "6a1b2c3d-1111-2222-3333-444455556666"


def test_heartbeat_remembers_the_chatgpt_chat_of_each_try(client, empty_queue):
    job = _claimed_job(client, "prof1-1")
    _hb(client, [{"jobId": job["jobId"], "workerId": "prof1-1", "step": "Đã gửi prompt", "conversationId": CHAT}])
    _hb(client, [{"jobId": job["jobId"], "workerId": "prof1-1", "step": "Đã gửi prompt", "conversationId": CHAT}])
    _hb(client, [{"jobId": job["jobId"], "workerId": "prof1-1", "conversationId": "bad id!"}])
    rec = client.get(f"/api/design-jobs/{job['jobId']}").json()
    assert [c["id"] for c in rec["conversations"]] == [CHAT]
    assert rec["conversations"][0]["workerId"] == "prof1-1"


def test_refetch_needs_a_known_chat_and_an_unfinished_design(client, empty_queue):
    job = _claimed_job(client, "prof1-1")
    res = client.post(f"/api/design-jobs/{job['jobId']}/refetch")
    assert res.status_code == 409 and res.json()["error"]["code"] == "no_conversation"


def test_refetch_is_handed_to_the_extension_and_a_late_image_completes(client, empty_queue):
    store = client.app.state.design_jobs
    job = _claimed_job(client, "prof1-1")
    _hb(client, [{"jobId": job["jobId"], "workerId": "prof1-1", "step": "Đang chờ ảnh", "conversationId": CHAT}])
    # the tab gave up (image never showed on the page) → back to the queue
    client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "workerId": "prof1-1",
                                                      "error": "Hết thời gian chờ ảnh"})
    assert store.get(job["jobId"])["status"] == "PENDING"

    rec = client.post(f"/api/design-jobs/{job['jobId']}/refetch").json()
    assert rec["refetch"]["status"] == "requested" and rec["refetch"]["conversations"] == [CHAT]
    reply = _hb(client, []).json()
    assert reply["refetch"] == [{"jobId": job["jobId"], "conversations": [CHAT]}]

    client.post("/api/extension/refetch-status", json={"jobId": job["jobId"], "workerId": "prof1-r", "state": "running"})
    assert _hb(client, []).json()["refetch"] == []  # running: not handed out twice
    _recent(store, job["jobId"], "claimedAt", 0)
    store._jobs[job["jobId"]]["refetch"]["startedAt"] = "2000-01-01T00:00:00Z"
    store._jobs[job["jobId"]]["refetch"]["requestedAt"] = (
        datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat().replace("+00:00", "Z")
    assert len(_hb(client, []).json()["refetch"]) == 1  # never reported back: handed out again

    res = client.post("/api/extension/submit-result", json={
        "jobId": job["jobId"], "workerId": "prof1-r", "image": _b64(_design(), "PNG"), "late": True})
    assert res.json()["status"] == "COMPLETED"
    done = store.get(job["jobId"])
    assert done["refetch"]["status"] == "done"
    assert _hb(client, []).json()["refetch"] == []
    assert client.post(f"/api/design-jobs/{job['jobId']}/refetch").status_code == 409


def test_refetch_failure_is_shown_and_can_be_asked_again(client, empty_queue):
    store = client.app.state.design_jobs
    job = _claimed_job(client, "prof1-1")
    store.note_conversation(job["jobId"], CHAT, "prof1-1")
    client.post(f"/api/design-jobs/{job['jobId']}/refetch")
    client.post("/api/extension/refetch-status", json={
        "jobId": job["jobId"], "state": "failed", "error": "chat 6a1b…: ảnh chưa tạo xong"})
    rec = store.get(job["jobId"])
    assert rec["refetch"]["status"] == "failed" and "chưa tạo xong" in rec["refetch"]["error"]
    assert _hb(client, []).json()["refetch"] == []
    assert client.post(f"/api/design-jobs/{job['jobId']}/refetch").json()["refetch"]["status"] == "requested"
    assert client.post("/api/extension/refetch-status", json={"jobId": job["jobId"], "state": "x"}).status_code == 400


def test_design_held_by_a_silent_profile_goes_back_to_the_queue(client, empty_queue):
    store = client.app.state.design_jobs
    job = _claimed_job(client, "dead01-1")
    _hb(client, [], profile="dead01")
    _hb(client, [], profile="live01")
    assert store.get(job["jobId"])["status"] == "PROCESSING"
    _recent(store, job["jobId"], "claimedAt", 120)
    client.app.state.extension_profiles["dead01"]["ts"] -= 120  # no heartbeat for 2 minutes
    _hb(client, [], profile="live01")
    rec = store.get(job["jobId"])
    assert rec["status"] == "PENDING" and "ngừng báo về" in rec["lastError"]


def test_pending_cards_show_their_place_in_the_queue(client, empty_queue):
    old = client.post("/api/batches", json={"total": 1}).json()["batchId"]
    new = client.post("/api/batches", json={"total": 2}).json()["batchId"]
    _upload(client, encode_png(Image.new("RGB", (40, 40), "red")), batch_id=old, index="0")
    for i in range(2):
        _upload(client, encode_png(Image.new("RGB", (40, 40), "blue")), batch_id=new, index=str(i))
    first = client.get(f"/api/batches/{old}").json()["jobs"][0]
    jobs = client.get(f"/api/batches/{new}").json()["jobs"]
    places = sorted(j["queuePosition"] for j in jobs)
    # right behind the older batch in the ChatGPT queue (claim order)
    assert places == [first["queuePosition"] + 1, first["queuePosition"] + 2]
    assert all(j["queueTotal"] >= 3 for j in jobs)


# ---- a new batch runs alone: older designs are paused ------------------------

def test_new_batch_pauses_older_designs_and_refuses_their_late_images(client, empty_queue, empty_qa_queue):
    store = client.app.state.design_jobs
    old_qa_batch, old_qa = _finished_batch(client, [(10, 10, 10)])        # QA pair waiting for Gemini
    running = _claimed_job(client, "prof1-1")                              # a ChatGPT tab is drawing it
    waiting = _upload(client, encode_png(Image.new("RGB", (40, 40), "green"))).json()  # still queued
    assert store.get(waiting["jobId"])["status"] == "PENDING"

    new = client.post("/api/batches", json={"total": 1}).json()["batchId"]
    mine = _upload(client, encode_png(Image.new("RGB", (40, 40), "blue")), batch_id=new, index="0").json()
    res = client.post("/api/queue/isolate", json={"keepBatchId": new}).json()
    assert res["paused"] >= 2 and res["qaPaused"] >= 1 and res["stoppedTabs"] >= 1

    for job_id in (running["jobId"], waiting["jobId"]):
        rec = store.get(job_id)
        assert rec["status"] == "DRAFT" and rec["pausedAt"] and "Tạm dừng" in rec["lastError"]
    qa = store.get(old_qa[0])["qa"]
    assert qa["status"] == "QA_ERROR" and qa["errorLabel"] == "tạm dừng"
    assert client.get(qa_url()).json()["job"] is None            # Gemini gets no old pair
    assert store.get(mine["jobId"])["status"] in ("DRAFT", "PENDING") and not store.get(mine["jobId"]).get("pausedAt")

    # the tab still drawing the old design is told to stop; its late image is refused
    reply = _hb(client, [{"jobId": running["jobId"], "workerId": "prof1-1"}]).json()
    assert running["jobId"] in reply["stop"]
    late = client.post("/api/extension/submit-result", json={
        "jobId": running["jobId"], "workerId": "prof1-1", "image": _b64(_design(), "PNG"), "late": True})
    assert late.status_code == 409 and late.json()["error"]["code"] == "job_paused"
    assert store.get(running["jobId"])["status"] == "DRAFT"

    # only the new design is handed to ChatGPT
    client.post(f"/api/batches/{new}/start", json={})
    claimed = client.get(next_job_url("prof1-1")).json()["job"]
    assert claimed["jobId"] == mine["jobId"]
    assert client.get(next_job_url("prof1-2")).json()["job"] is None

    # ▶ Tách on a paused design runs it again (pause flag cleared)
    store.start([waiting["jobId"]])
    rec = store.get(waiting["jobId"])
    assert rec["status"] == "PENDING" and not rec.get("pausedAt") and not rec["lastError"]
