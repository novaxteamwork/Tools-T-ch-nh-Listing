"""Batch queue for "Tách Design qua ChatGPT" (web app side of the
extension's multi-tab worker pool)."""
from __future__ import annotations

import base64
import io
import threading
import zipfile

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
    settings = Settings(storage_dir=tmp_path_factory.mktemp("storage"))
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


def test_stuck_job_is_recovered_after_3_minutes(client):
    job = _claimed_job(client, "alive-9")
    job_id = job["jobId"]
    for n in (1, 2):
        _age(client, job_id)
        again = client.get(next_job_url(f"alive-{n}")).json()["job"]
        assert again["jobId"] == job_id  # handed to another tab
        rec = client.get(f"/api/design-jobs/{job_id}").json()
        assert rec["retries"] == n and "3 phút" in rec["lastError"]
    _age(client, job_id)
    failed = client.get(f"/api/design-jobs/{job_id}").json()
    assert failed["status"] == "FAILED" and "3 phút" in failed["error"]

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
        assert png.mode == "RGBA" and png.size == (job["cutout"]["final"]["width"], job["cutout"]["final"]["height"])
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
    assert job["prompt"].startswith("SYSTEM OVERRIDE: You are a strict JSON-only grading API.") and "\n" not in job["prompt"]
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
    assert redo["status"] == "PENDING" and redo["run"] == 2 and "Lệch chữ" in redo["prompt"]  # Gemini's notes go along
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


# ---- Listings (flow 1 Auto-Clone, flow 2 Custom Variant Studio) --------------
SEO_ANSWER = (
    'Here you go:\n```json\n{"title": "Vintage Floral Shirt Gift", "tags": ["floral tee", "gift for her", "floral tee"],'
    ' "description": "Soft cotton tee."}\n```'
)


def _passed_batch(client, auto_listing=False):
    batch_id, ids = _finished_batch(client, [(180, 20, 160)])
    if auto_listing:
        client.post(f"/api/batches/{batch_id}/listing-settings", json={"autoListingOnPass": True})
    pair = client.get(qa_url()).json()["job"]
    res = client.post("/api/extension/qa-result", json={"jobId": pair["jobId"], "workerId": "prof1-q1",
                                                         "result": {"score": 95, "status": "PASS", "summaryVi": "Đạt"}})
    assert res.json()["verdict"] == "PASS"
    return batch_id, ids[0]


def test_qa_pass_with_switch_on_queues_auto_clone_with_two_images(client, empty_qa_queue):
    batch_id, design_id = _passed_batch(client, auto_listing=True)
    listings = client.get(f"/api/batches/{batch_id}").json()["jobs"][0]["listings"]
    assert [l["kind"] for l in listings] == ["LISTING_AUTO_CLONE"] and listings[0]["status"] == "PENDING"

    reply = client.get(NEXT_JOB).json()
    job = reply["job"]
    assert job["kind"] == "LISTING_AUTO_CLONE" and job["jobId"] == listings[0]["listingId"]
    assert [i["filename"] for i in job["images"]] == ["1_design.png", "2_mockup_goc.jpg"]
    assert "Image 1" in job["prompt"] and "Image 2" in job["prompt"] and '"tags"' in job["seoPrompt"]
    # The image prompt itself asks for the SEO JSON under the image: 1 title, 3 tags, short description.
    assert '{"title": "...", "tags": ["...", "...", "..."], "description": "..."}' in job["prompt"]
    assert "EXACTLY 3 tags" in job["prompt"] and "at most 140 characters" in job["prompt"]
    design = Image.open(io.BytesIO(base64.b64decode(job["images"][0]["base64"])))
    assert design.mode == "RGBA" and design.getpixel((0, 0))[3] == 0

    photo = _b64(Image.new("RGB", (300, 400), (30, 30, 30)))
    res = client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "workerId": "prof1-1",
                                                            "image": photo, "text": SEO_ANSWER})
    assert res.json() == {"jobId": job["jobId"], "status": "COMPLETED"}
    item = client.get(f"/api/batches/{batch_id}").json()["jobs"][0]["listings"][0]
    assert item["seo"] == {"title": "Vintage Floral Shirt Gift", "tags": ["floral tee", "gift for her"],
                           "description": "Soft cotton tee."}
    assert Image.open(io.BytesIO(client.get(item["result"]["url"]).content)).size == (300, 400)
    jpg = client.get(f"/api/listings/{item['listingId']}/image?format=jpg&download=true")
    assert jpg.headers["content-type"] == "image/jpeg" and "attachment" in jpg.headers["content-disposition"]
    # The design itself was not touched (no cutout / QA for listings).
    assert client.get(f"/api/design-jobs/{design_id}").json()["qa"]["result"]["verdict"] == "PASS"


def test_switch_off_no_auto_listing_and_design_jobs_go_first(client, empty_qa_queue):
    batch_id, design_id = _passed_batch(client)
    assert client.get(f"/api/batches/{batch_id}").json()["jobs"][0]["listings"] == []
    res = client.post(f"/api/design-jobs/{design_id}/listings", json={"kind": "custom", "choices": {
        "garment": ["Hoodie", "Crop Top"], "color": ["Black", "Sand / Cream"], "brand": ["Comfort Colors"],
        "scene": ["Người mẫu mặc"]}})
    assert res.status_code == 201
    created = res.json()["created"]
    assert len(created) == 4 and created[0]["label"] == "Hoodie · Black · Comfort Colors · Người mẫu mặc"
    assert "garment-dyed" in created[0]["prompt"] and "worn by a model" in created[0]["prompt"]
    assert "Crop Top" in created[2]["prompt"]

    # A new design photo is handed out before the waiting listings.
    upload = _upload(client, encode_png(Image.new("RGB", (64, 64), "blue"))).json()
    assert client.get(NEXT_JOB).json()["job"]["jobId"] == upload["jobId"]
    job = client.get(NEXT_JOB).json()["job"]
    assert job["kind"] == "LISTING_CUSTOM" and len(job["images"]) == 1

    # Tab error → back in the queue; rate limit → released.
    client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "workerId": "prof1-1", "error": "x"})
    assert client.get(f"/api/design-jobs/{design_id}").status_code == 200
    again = client.get(NEXT_JOB).json()["job"]
    assert again["kind"] == "LISTING_CUSTOM"
    rel = client.post("/api/extension/release", json={"jobId": again["jobId"], "workerId": "prof1-1", "reason": "rl"})
    assert rel.json()["status"] == "PENDING"


def test_seo_edit_rerun_delete_and_product_zip(client, empty_qa_queue):
    batch_id, design_id = _passed_batch(client)
    client.post(f"/api/design-jobs/{design_id}/listings", json={"kind": "auto"})
    client.post(f"/api/design-jobs/{design_id}/listings", json={"kind": "custom",
                                                                 "choices": {"garment": ["T-Shirt"], "color": ["Navy"]}})
    for _ in range(2):
        job = client.get(NEXT_JOB).json()["job"]
        client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "workerId": "prof1-1",
                                                          "image": _b64(Image.new("RGB", (200, 200), "navy")),
                                                          "text": "no json here"})
    items = client.get(f"/api/batches/{batch_id}").json()["jobs"][0]["listings"]
    assert all(i["status"] == "COMPLETED" and not i["seoFound"] for i in items)
    custom = next(i for i in items if i["kind"] == "LISTING_CUSTOM")
    edited = client.patch(f"/api/listings/{custom['listingId']}",
                          json={"title": "Navy Tee", "tags": ["navy", "tee"], "description": "Nice"}).json()
    assert edited["seo"]["title"] == "Navy Tee" and edited["seoEdited"]

    rerun = client.post(f"/api/listings/{custom['listingId']}/rerun").json()
    assert rerun["status"] == "PENDING" and rerun["result"]  # old image kept until the new one
    job = client.get(NEXT_JOB).json()["job"]
    client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "workerId": "prof1-1",
                                                      "image": _b64(Image.new("RGB", (210, 200), "navy")),
                                                      "text": '{"title": "AI title", "tags": [], "description": ""}'})
    after = client.get(f"/api/listings/{custom['listingId']}" + "/image")
    assert Image.open(io.BytesIO(after.content)).size == (210, 200)
    assert client.app.state.listings.get(custom["listingId"])["seo"]["title"] == "Navy Tee"  # hand edits win

    archive = zipfile.ZipFile(io.BytesIO(client.get(f"/api/design-jobs/{design_id}/product-zip").content))
    names = archive.namelist()
    assert names[0].endswith("_Design_300DPI.png") and "listing_info.csv" in names
    assert any(n.endswith("_Listing_Auto.png") for n in names) and any("_Variant_01_T-Shirt-Navy" in n for n in names)
    csv_text = archive.read("listing_info.csv").decode("utf-8-sig")
    assert "Navy Tee" in csv_text and "navy, tee" in csv_text

    full = zipfile.ZipFile(io.BytesIO(client.get(f"/api/batches/{batch_id}/full-zip").content))
    assert len([n for n in full.namelist() if n.endswith(".png")]) == 3 and "listing_info.csv" in full.namelist()

    assert client.delete(f"/api/listings/{custom['listingId']}").status_code == 200
    assert len(client.get(f"/api/batches/{batch_id}").json()["jobs"][0]["listings"]) == 1


def test_apply_config_to_all_passed_designs_and_limits(client, empty_qa_queue):
    batch_id, design_id = _passed_batch(client)
    res = client.post(f"/api/batches/{batch_id}/listings", json={"kind": "custom", "choices": {
        "garment": ["T-Shirt"], "color": ["Black", "White"], "style": ["Retro"]}})
    assert res.json() == {"designs": 1, "created": 2}
    too_many = {"garment": list("ABCD"), "color": ["Black", "White", "Navy", "Gray"], "style": ["Retro", "Basic"]}
    assert client.post(f"/api/design-jobs/{design_id}/listings",
                       json={"kind": "custom", "choices": too_many}).status_code == 400
    assert client.post(f"/api/design-jobs/{design_id}/listings",
                       json={"kind": "custom", "choices": {"garment": ["T-Shirt"]}}).status_code == 400
    assert client.post(f"/api/design-jobs/{design_id}/listings",
                       json={"kind": "custom", "choices": {"garment": ["T-Shirt"], "color": ["Purple"]}}).status_code == 400


def test_auto_flow_batch_never_stops_after_qa_and_missing_seo_is_written_from_the_photo(client, empty_qa_queue):
    batch = client.post("/api/batches", json={"total": 2, "flow": "auto"}).json()
    assert batch["flow"] == "auto" and batch["autoListingOnPass"]
    for index, color in enumerate([(200, 0, 0), (0, 0, 200)]):
        _upload(client, encode_png(Image.new("RGB", (60, 80), color)), name=f"IMG_{index + 1}.jpg",
                batch_id=batch["batchId"], index=str(index))
    for _ in range(2):
        job = client.get(NEXT_JOB).json()["job"]
        client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "image": _b64(_colored_design((200, 0, 0)))})
    first = client.get(qa_url()).json()["job"]
    client.post("/api/extension/qa-result", json={"jobId": first["jobId"], "workerId": "prof1-q1",
                                                  "result": {"score": 95, "status": "PASS", "summaryVi": "Tốt"}})
    second = client.get(qa_url()).json()["job"]
    client.post("/api/extension/qa-result", json={"jobId": second["jobId"], "workerId": "prof1-q1",
                                                  "error": "Gemini chưa đăng nhập", "fatal": True})
    jobs = {j["jobId"]: j for j in client.get(f"/api/batches/{batch['batchId']}").json()["jobs"]}
    assert [l["kind"] for l in jobs[first["jobId"]]["listings"]] == ["LISTING_AUTO_CLONE"]  # PASS → listing
    assert jobs[second["jobId"]]["listings"] == []  # QA could not grade → no listing, no PASS
    assert jobs[second["jobId"]]["qa"]["errorKind"] == "login"

    # Image answered without SEO → an SEO job shows ChatGPT the listing photo.
    job = client.get(NEXT_JOB).json()["job"]
    client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "workerId": "prof1-1",
                                                      "image": _b64(Image.new("RGB", (300, 300), "gray")), "text": "Sure!"})
    item = client.app.state.listings.get(job["jobId"])
    assert item["status"] == "COMPLETED" and item["seoStatus"] == "PENDING"
    seo_job = client.get(NEXT_JOB).json()["job"]
    assert seo_job["kind"] == "LISTING_SEO" and seo_job["jobId"] == job["jobId"] and len(seo_job["images"]) == 1
    assert "product photo" in seo_job["prompt"] and "EXACTLY 3 tags" in seo_job["prompt"]
    long_title = "Funny Cat Shirt " * 12
    res = client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "workerId": "prof1-1", "text":
                      '{{"title": "{}", "tags": {}, "description": "Nice"}}'.format(long_title, str([f"t{i}" for i in range(16)]).replace("'", '"'))})
    assert res.json()["seoStatus"] == "DONE"
    seo = client.app.state.listings.get(job["jobId"])["seo"]
    assert len(seo["title"]) <= 140 and not seo["title"].endswith(" ") and seo["tags"] == ["t0", "t1", "t2"]

    # ✨ Viết lại → asked again.
    assert client.post(f"/api/listings/{job['jobId']}/seo").json()["seoStatus"] == "PENDING"
    assert client.get(NEXT_JOB).json()["job"]["kind"] == "LISTING_SEO"


def test_studio_flow_batch_stops_at_the_design(client, empty_qa_queue):
    batch_id, _design_id = _passed_batch(client)
    assert client.get(f"/api/batches/{batch_id}").json()["batch"]["flow"] == "studio"
    assert client.get(f"/api/batches/{batch_id}").json()["jobs"][0]["listings"] == []
    # Switching the batch to Luồng 1 queues the passed designs.
    res = client.post(f"/api/batches/{batch_id}/listing-settings", json={"flow": "auto"}).json()
    assert res["queued"] == 1 and res["batch"]["flow"] == "auto"


def test_extension_reload_releases_every_job_of_that_profile(client, empty_qa_queue):
    other = _claimed_job(client, worker="fff999-1")
    client.app.state.active_profile = None  # single-profile lock: let the second profile in
    mine = _claimed_job(client, worker="abc123-2")
    res = client.post("/api/extension/release-profile", json={"profileInstanceId": "abc123"}).json()
    assert res["released"] == [mine["jobId"]] and res["listingsReleased"] == []
    assert client.get(f"/api/design-jobs/{mine['jobId']}").json()["status"] == "PENDING"
    assert client.get(f"/api/design-jobs/{other['jobId']}").json()["status"] == "PROCESSING"
    assert client.post("/api/extension/release-profile", json={"profileInstanceId": "../x"}).status_code == 400
    client.post("/api/extension/release-profile", json={"profileInstanceId": "fff999"})


def test_seo_parser_takes_one_title_three_tags_and_ignores_the_prompt_template():
    from pod_studio.services.listings import parse_seo

    template_echo = 'After the image... {"title": "...", "tags": ["...", "...", "..."], "description": "..."}'
    assert parse_seo(template_echo) is None
    answer = template_echo + (
        '\nHere is your listing:\n```json\n{"title": "Retro Cat Mom Shirt, Funny Cat Lover Gift",'
        ' "tags": ["Cat Mom", "#retro cat", "cat lover gift", "fourth tag"],'
        ' "description": "Soft ring-spun cotton tee.\nBold retro print. Relaxed unisex fit."}\n```'
    )
    assert parse_seo(answer) == {
        "title": "Retro Cat Mom Shirt, Funny Cat Lover Gift",
        "tags": ["cat mom", "retro cat", "cat lover gift"],
        "description": "Soft ring-spun cotton tee.\nBold retro print. Relaxed unisex fit.",
    }


def test_custom_listing_prompt_asks_for_the_seo_json_under_the_image():
    from pod_studio.services.listings import LISTING_CUSTOM, _prompts_for

    prompts = _prompts_for(LISTING_CUSTOM, {"garment": "Hoodie", "color": "Black", "brand": None, "style": None,
                                            "scene": None})
    assert "black pullover hoodie" in prompts["prompt"]
    assert prompts["prompt"].rstrip().endswith("the style of the printed design and the fit.")
    assert "After the image is generated, write right below it ONE JSON block" in prompts["prompt"]
    assert "The product is a Black Hoodie." in prompts["seoPrompt"]


def test_transparent_listing_image_is_rejected_as_the_design_and_requeued(client, empty_qa_queue):
    """The uploaded design echoed back by ChatGPT (transparent PNG) is never stored as the mockup."""
    _batch_id, _ = _passed_batch(client, auto_listing=True)
    job = client.get(NEXT_JOB).json()["job"]
    assert job["kind"] == "LISTING_AUTO_CLONE"
    assert "complete product MOCKUP photo" in job["prompt"] and "Never return the design image" in job["prompt"]
    design = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
    design.paste(Image.new("RGBA", (120, 120), (200, 30, 30, 255)), (90, 90))
    res = client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "workerId": "prof1-1",
                                                            "image": _b64(design), "text": SEO_ANSWER})
    body = res.json()
    assert res.status_code == 200 and body["status"] == "PENDING" and "nền trong suốt" in body["rejected"]
    item = client.app.state.listings.get(job["jobId"])
    assert item["result"] is None and item["retries"] == 1  # slot 3 stays "đang tạo", job goes back to the queue

    again = client.get(NEXT_JOB).json()["job"]
    assert again["jobId"] == job["jobId"]
    photo = Image.new("RGBA", (300, 400), (40, 40, 40, 255))  # opaque product photo, even with an alpha band
    ok = client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "workerId": "prof1-1",
                                                           "image": _b64(photo), "text": SEO_ANSWER})
    assert ok.json()["status"] == "COMPLETED"
    assert client.app.state.listings.get(job["jobId"])["result"]["width"] == 300


def test_description_is_kept_whole_capitalised_and_ends_with_a_full_stop():
    from pod_studio.services.listings import parse_seo

    seo = parse_seo('{"title": "Cat Tee", "tags": ["cat"], "description": "soft cotton tee.  bold retro print, '
                    'relaxed unisex fit"}')
    assert seo["description"] == "Soft cotton tee. Bold retro print, relaxed unisex fit."
    full = ("This washed charcoal T-shirt features soft fabric with a vintage-inspired finish. "
            "The graphic shows six players with printed signatures. Its relaxed unisex fit is perfect for game days.")
    assert parse_seo(f'{{"title": "T", "tags": [], "description": "{full}"}}')["description"] == full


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


def _auto_batch(client, colors):
    batch = client.post("/api/batches", json={"total": len(colors), "flow": "auto", "autoRetryQaFail": False}).json()
    assert batch["autoRetryQaFail"] is True  # runs are always on, whatever an old page sends
    for index, color in enumerate(colors):
        _upload(client, encode_png(Image.new("RGB", (60, 80), color)), name=f"IMG_{index + 1}.jpg",
                batch_id=batch["batchId"], index=str(index))
    for _ in colors:
        job = client.get(NEXT_JOB).json()["job"]
        client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "image": _b64(_colored_design((0, 150, 0)))})
    return batch["batchId"]


def test_listings_wait_for_the_whole_phase_1_then_come_all_at_once(client, empty_qa_queue):
    batch_id = _auto_batch(client, [(10, 10, 10), (20, 20, 20)])
    listings = lambda: {j["jobId"]: j["listings"] for j in client.get(f"/api/batches/{batch_id}").json()["jobs"]}  # noqa: E731
    passed, _ = _grade(client, 95)
    assert all(v == [] for v in listings().values())  # Pha 1: a PASS does not jump to its listing
    redo, res = _grade(client, 82)
    assert res["regenerated"] is True and all(v == [] for v in listings().values())  # still Pha 1 (run 2/3)
    _redo(client, redo)
    _, res = _grade(client, 96)
    batch = client.get(f"/api/batches/{batch_id}").json()["batch"]
    assert batch["runsDone"] is True and batch["run"] == 2 and batch["listingsQueuedAt"]
    got = listings()
    assert [l["kind"] for l in got[passed]] == ["LISTING_AUTO_CLONE"] and [l["kind"] for l in got[redo]] == ["LISTING_AUTO_CLONE"]


def test_photo_still_not_passed_after_3_runs_never_blocks_phase_2(client, empty_qa_queue):
    batch_id = _auto_batch(client, [(30, 30, 30), (40, 40, 40)])
    passed, _ = _grade(client, 93)
    bad, _ = _grade(client, 80)
    for score in (84, 86):  # runs 2 and 3 still not > 90
        _redo(client, bad)
        _grade(client, score)
    summary = client.get(f"/api/batches/{batch_id}").json()
    assert summary["batch"]["runsDone"] is True and summary["batch"]["run"] == 3
    jobs = {j["jobId"]: j for j in summary["jobs"]}
    assert [l["kind"] for l in jobs[passed]["listings"]] == ["LISTING_AUTO_CLONE"]  # Pha 2 ran
    assert jobs[bad]["listings"] == [] and jobs[bad]["runsExhausted"] is True and jobs[bad]["qa"]["result"]["score"] == 86
    assert client.get(NEXT_JOB).json()["job"]["kind"] == "LISTING_AUTO_CLONE"  # nothing stuck: the listing job runs
    # "Vẫn tạo Listing" still works for the unpassed photo after the runs.
    assert client.post(f"/api/design-jobs/{bad}/listings", json={"kind": "auto"}).status_code == 201


def test_design_prompt_keeps_tiny_marks_true_tones_and_the_whole_design():
    from pod_studio.services.design_jobs import DESIGN_PROMPT, qa_feedback

    for phrase in ("™", "faded", "never invert", "never thicker", "never crop", "knocked out of a dark shape"):
        assert phrase in DESIGN_PROMPT
    note = qa_feedback({"result": {"score": 82, "textNote": "Thiếu ký hiệu TM", "visualNote": "Màu tươi hơn", "summaryVi": ""}})
    assert "82/100" in note and "Thiếu ký hiệu TM" in note and "Fix every one" in note
    assert qa_feedback({"status": "QA_ERROR"}) == ""


# ---- Tạo listing dựa trên Data cào: photo → listing, no design, no QA -----------
def _product_photo(seed: int) -> bytes:
    image = Image.new("RGB", (300, 400), (240, 230, 200))
    ImageDraw.Draw(image).rectangle([60 + seed, 120, 240, 300], fill=(20 + seed, 20, 120))
    return encode_png(image)


def test_scrape_mode_skips_design_and_qa_and_makes_one_listing_per_photo(client, empty_qa_queue):
    batch = client.post("/api/batches", json={"total": 2, "flow": "scrape"}).json()
    assert batch["flow"] == "scrape" and not batch.get("maxRuns") and batch["autoListingOnPass"] is False
    ids = [_upload(client, _product_photo(i), name=f"san_pham_{i + 1}.jpg", batch_id=batch["batchId"],
                   index=str(i)).json()["jobId"] for i in range(2)]
    summary = client.get(f"/api/batches/{batch['batchId']}").json()
    assert [j["status"] for j in summary["jobs"]] == ["SCRAPE", "SCRAPE"]
    assert all(j["prompt"] is None and not j.get("qa") and not j.get("cutout") for j in summary["jobs"])
    assert [[l["kind"] for l in j["listings"]] for j in summary["jobs"]] == [["LISTING_SCRAPE"]] * 2
    assert summary["counts"]["PENDING"] == 0  # nothing for design extraction

    job = client.get(NEXT_JOB).json()["job"]  # straight to the listing: only the product photo
    assert job["kind"] == "LISTING_SCRAPE" and job["designJobId"] == ids[0]
    assert [i["filename"] for i in job["images"]] == ["anh_san_pham.jpg"]
    assert "scraped data" in job["prompt"] and "EXACTLY 3 tags" in job["prompt"] and "3-4 complete sentences" in job["prompt"]
    assert '"description"' in job["seoPrompt"]
    assert client.get(qa_url()).json()["job"] is None  # never graded by Gemini

    # ChatGPT's page echoing the uploaded photo is not a new listing photo.
    echo = base64.b64encode(client.get(f"/api/design-jobs/{ids[0]}/image").content).decode()
    res = client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "workerId": "prof1-1", "image": echo})
    assert "đúng ảnh sản phẩm" in res.json()["rejected"]

    job = client.get(NEXT_JOB).json()["job"]  # requeued (retry 1/2)
    assert job["kind"] == "LISTING_SCRAPE" and job["designJobId"] == ids[0]
    mockup = Image.new("RGB", (512, 512), (90, 90, 90))
    ImageDraw.Draw(mockup).ellipse([100, 100, 400, 400], fill=(200, 40, 40))
    text = ('```json\n{"title": "Retro Sunset Graphic Tee", "tags": ["retro tee", "sunset shirt", "gift tee"], '
            '"description": "soft cotton tee with a retro sunset print. Great gift for her"}\n```')
    res = client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "workerId": "prof1-1",
                                                            "image": _b64(mockup), "text": text})
    assert res.json()["status"] == "COMPLETED"
    item = client.get(f"/api/batches/{batch['batchId']}").json()["jobs"][0]["listings"][0]
    assert item["seo"]["title"] == "Retro Sunset Graphic Tee" and len(item["seo"]["tags"]) == 3
    assert item["seo"]["description"] == "Soft cotton tee with a retro sunset print. Great gift for her."

    # "↻ Tạo lại" makes a new version of the same listing; the product ZIP has photo + listing + csv.
    again = client.post(f"/api/design-jobs/{ids[0]}/listings", json={"kind": "auto"}).json()
    assert [l["kind"] for l in again["listings"]] == ["LISTING_SCRAPE"] and again["created"][0]["status"] == "PENDING"
    names = zipfile.ZipFile(io.BytesIO(client.get(f"/api/design-jobs/{ids[0]}/product-zip").content)).namelist()
    assert names == ["san_pham_1_Anh_mau.jpg", "san_pham_1_Listing_Data.png", "listing_info.csv"]
    full = zipfile.ZipFile(io.BytesIO(client.get(f"/api/batches/{batch['batchId']}/full-zip").content))
    assert "Data cào" in full.read("listing_info.csv").decode("utf-8-sig")
    # A Data cào batch never turns into a design batch.
    assert client.post(f"/api/batches/{batch['batchId']}/listing-settings", json={"flow": "auto"}).json()["batch"]["flow"] == "scrape"


def test_design_mode_unchanged_next_to_scrape_mode(client, empty_qa_queue):
    batch = client.post("/api/batches", json={"total": 1, "flow": "auto"}).json()
    assert batch["maxRuns"] == 3 and batch["flow"] == "auto"
    up = _upload(client, _product_photo(5), name="design.jpg", batch_id=batch["batchId"], index="0").json()
    assert up["status"] == "PENDING" and up["prompt"]
    assert client.get(NEXT_JOB).json()["job"]["jobId"] == up["jobId"]  # design extraction as before


def test_scrape_mockup_prompt_is_a_real_photo_with_free_varied_settings():
    from pod_studio.services.listings import SCRAPE_IDEAS, pick_ideas, scrape_prompt

    ideas = pick_ideas()
    assert len(ideas) == 3 and set(ideas) <= set(SCRAPE_IDEAS)
    prompt = scrape_prompt(ideas)
    for phrase in ("phone or a regular camera", "Never a 3D render", "weave texture", "never a flat sticker",
                   "soft, realistic shadows", "KEEP EXACTLY", "your free choice", "not a limit", *ideas):
        assert phrase in prompt
    assert len({tuple(pick_ideas()) for _ in range(20)}) > 1  # other examples each time


def test_every_scrape_image_gets_other_example_shots(client, empty_qa_queue):
    batch = client.post("/api/batches", json={"total": 1, "flow": "scrape"}).json()
    up = _upload(client, _product_photo(7), name="ao.jpg", batch_id=batch["batchId"], index="0").json()
    prompts = []
    for _ in range(4):
        job = client.get(NEXT_JOB).json()["job"]
        assert job["kind"] == "LISTING_SCRAPE" and "EXACTLY 3 tags" in job["prompt"]
        item = client.get(f"/api/batches/{batch['batchId']}").json()["jobs"][0]["listings"][0]
        assert all(idea in job["prompt"] for idea in item["sceneIdeas"])
        prompts.append(job["prompt"])
        client.post("/api/extension/submit-result", json={"jobId": job["jobId"], "workerId": "prof1-1",
                                                          "error": "test: no image"})
        if client.get(f"/api/batches/{batch['batchId']}").json()["jobs"][0]["listings"][0]["status"] == "FAILED":
            client.post(f"/api/design-jobs/{up['jobId']}/listings", json={"kind": "scrape"})
    assert len(set(prompts)) > 1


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
    final = Image.open(io.BytesIO(client.get(first["cutout"]["final"]["download_url"]).content))
    assert png.format == "PNG" and png.mode == "RGBA" and png.size == final.size  # full resolution
    assert round(png.info["dpi"][0]) == 300 and round(png.info["dpi"][1]) == 300
    alpha = np.asarray(png.getchannel("A"))
    assert alpha.min() == 0 and alpha.max() == 255  # a real alpha channel, not a white / checker background
    got, src = np.asarray(png), np.asarray(final.convert("RGBA"))
    assert np.array_equal(got[..., 3], src[..., 3])  # same alpha, pixel for pixel
    seen = src[..., 3] > 0
    assert np.array_equal(got[seen], src[seen])  # every visible pixel lossless

    # Only the chosen designs, each named after its photo; an id sent twice is counted once.
    names = zipfile.ZipFile(io.BytesIO(client.get(
        f"/api/design-jobs/photoshop-zip?ids={ids[0]},{ids[2]}").content)).namelist()
    assert len(names) == 2 and all(n.endswith("_design_transparent.png") for n in names)
    assert names[0] == f"{stem}_design_transparent.png"
    same = zipfile.ZipFile(io.BytesIO(client.get(
        f"/api/design-jobs/photoshop-zip?ids={ids[0]},{ids[0]},{ids[1]}").content))
    assert len(same.namelist()) == 2
    inside = Image.open(io.BytesIO(same.read(same.namelist()[0])))
    assert inside.mode == "RGBA" and round(inside.info["dpi"][0]) == 300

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
        assert alpha[0, 0] == 0 and alpha[150, 150] == 255  # black background → alpha 0, artwork kept
        # Hidden colour of transparent pixels = nearest artwork colour, never the chroma magenta.
        keyed = Image.new("RGBA", (200, 200), (255, 0, 255, 0))
        ImageDraw.Draw(keyed).rectangle([60, 60, 140, 140], fill=(10, 10, 10, 255))
        keyed.save(path)
        arr = np.asarray(Image.open(io.BytesIO(client.get(f"/api/design-jobs/{ids[0]}/photoshop-png").content)))
        assert arr[0, 0, 3] == 0 and tuple(arr[0, 0, :3]) == (10, 10, 10) and tuple(arr[100, 100]) == (10, 10, 10, 255)
    finally:
        path.write_bytes(keep)
