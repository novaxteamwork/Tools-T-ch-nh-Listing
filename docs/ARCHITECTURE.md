# POD Extractor AI — Kiến trúc kỹ thuật (Giai đoạn 1–2, hậu kỳ Mode A & Mode B AI)

## 1. Mục tiêu

Web app chạy **hoàn toàn local trên Windows**, giúp người làm POD (Print-on-Demand) tách nền ảnh mockup, hậu kỳ thành file in được và trích xuất riêng họa tiết in trên áo thun.

Kiến trúc **Hybrid 2 chế độ**:

| Chế độ | Mục đích | Đầu vào điển hình | Đầu ra |
|---|---|---|---|
| **Mode A — Tách nền** | Xoá nền, giữ nguyên sản phẩm, hậu kỳ in ấn | Ảnh mockup / ảnh chụp sạch | PNG RGBA nền trong suốt → PNG 300 DPI sẵn in |
| **Mode B — Trích xuất họa tiết** | AI dựng lại họa tiết trên áo thành hình phẳng, tách nền | Ảnh áo có họa tiết | PNG RGBA nền trong suốt → PNG 300 DPI sẵn in |

Giai đoạn 2 đã hoàn thành Mode A bằng rembg + ONNX Runtime, chạy local, không dùng PyTorch, kèm **Post-Processing Engine** (auto-crop, defringe, erosion, edge refine, canvas preset, xuất 300 DPI) wired vào `POST /api/process/post` và giao diện Mode A 3 bước. Giai đoạn 4 bổ sung **Mode B**: gọi AI (OpenAI `gpt-image-1` hoặc Gemini `gemini-2.5-flash-image`, API key do người dùng truyền theo từng request) dựng artwork phẳng nền trắng, rồi nối qua bộ tách nền local và PostProcessor hiện có.

## 2. Sơ đồ thư mục

```
pod-extractor/
├── pod_studio/
│   ├── main.py                    # FastAPI app, routes, exception handlers
│   ├── core/
│   │   ├── config.py              # Settings tập trung (pydantic-settings)
│   │   ├── logging_config.py      # Console + rotating file logging
│   │   ├── errors.py              # AppError + JSON error envelope
│   │   └── schemas.py             # Pydantic response models
│   └── services/
│       ├── registry.py            # Danh mục chế độ
│       ├── local_remover.py       # Engine tách nền ONNX (Phase 2)
│       ├── post_processor.py      # Hậu kỳ Mode A: crop/defringe/erosion/refine/canvas/300 DPI
│       ├── ai_flat_extractor.py   # Mode B: gọi OpenAI/Gemini dựng artwork phẳng (Phase 4)
│       ├── background_removal.py  # Stub cũ, giữ để tương thích
│       └── pattern_extraction.py  # Stub cũ, giữ để tương thích
├── frontend/index.html            # SPA Mode A 3 bước + Mode B AI (Tailwind + Vanilla JS)
├── storage/
│   ├── temp/                      # Upload tạm, xoá ngay sau request
│   ├── output/                    # PNG kết quả theo job_id (kết quả post-process cũng nằm đây)
│   ├── models/<model-name>/       # ONNX cache (isnet ~170 MB, birefnet ~927 MB)
│   └── logs/app.log               # Log xoay vòng 5 MB × 3
├── tests/
│   ├── test_local_removal.py      # Phase 2: tách nền
│   ├── test_post_processor.py     # Hậu kỳ: engine + endpoint /api/process/post
│   └── test_mode_b.py             # Phase 4: Mode B (mock HTTP AI, không gọi API thật)
├── requirements.txt               # Runtime (rembg[cpu], opencv-python-headless, FastAPI...)
├── requirements-dev.txt           # pytest, httpx
├── pytest.ini
├── scripts/start_studio.bat
├── HUONG_DAN_SU_DUNG.txt
└── ARCHITECTURE.md
```

## 3. Luồng xử lý Mode A

```
Browser / curl
   │  POST /api/extract/local  (multipart: file, model)
   ▼
FastAPI
   │  1. Validate model theo registry rembg thực tế
   │  2. Stream upload vào storage/temp, chặn > 25 MB
   │  3. PIL: verify, kiểm tra format/kích thước/pixel, EXIF transpose → RGB
   │  4. Lấy session đã cache (hoặc tạo 1 lần, tải model nếu chưa có)
   │  5. rembg.remove(image, session=...) → RGBA
   │  6. Ép đúng kích thước gốc, đo alpha, ghi PNG optimize
   │  7. Xoá file tạm trong finally
   ▼
storage/output/<job_id>.png  +  JSON metadata (kèm job_id, download_url)
   │
   │  POST /api/process/post  (job_id | file | path + tham số hậu kỳ)
   ▼
PostProcessor (threadpool)
   │  1. Auto-crop    cắt viền alpha ≤ 2, chừa đệm crop_padding
   │  2. Defringe     lan màu vùng đặc (alpha=255) vào mép bán trong suốt
   │  3. Erosion 0-5px xói alpha, bảo vệ nét mảnh/chữ nhỏ
   │  4. Edge refine  Gaussian + LUT trên alpha, giữ nét 1-2px
   │  5. Canvas       scale giữ tỉ lệ (premultiplied), căn giữa theo preset
   │  6. Export       PNG RGBA 300 DPI, đọc lại file để xác minh
   ▼
storage/output/<post_job_id>.png  +  JSON PostProcessResult.to_dict()
```

## 3b. Luồng xử lý Mode B (Phase 4)

```
Browser (frontend/index.html — panel tùy chọn Mode B)
   │  POST /api/extract/mode-b
   │    (multipart: file, provider, api_key, model?, prompt_hint?, local_model?)
   ▼
FastAPI (threadpool — event loop không bị chặn trong lúc chờ AI)
   │  1. Validate provider/model/local_model; stream upload vào storage/temp
   │     (BMP bị chặn 415 — provider AI không nhận)
   │  2. AIFlatExtractor (httpx, timeout 180s):
   │       openai → POST /v1/images/edits (gpt-image-1, input_fidelity=high)
   │       gemini → POST /models/{model}:generateContent (inlineData base64)
   │     prompt hệ thống: dựng lại họa tiết thành flat 2D nền trắng #FFFFFF,
   │     giữ nguyên chữ/màu/bố cục; prompt_hint của người dùng nối vào nếu có
   │  3. Giải mã b64 → PNG, ghi storage/temp/<flat_job_id>.png
   │  4. LocalRemovalEngine.remove(): isnet/birefnet tách nền ảnh phẳng
   │     → storage/output/<job_id>.png (PNG RGBA)
   │  5. Ảnh phẳng trung gian được move vào storage/output/<flat_job_id>.png
   │  6. Xoá file tạm trong finally; lỗi AI ánh xạ thành AppError riêng
   ▼
JSON: metadata tách nền + job_id (cutout) + flat_job_id (ảnh phẳng) +
      download_url + flat_download_url + provider/ai_model/thời gian
   │
   │  Frontend tái dùng nguyên post-panel: POST /api/process/post (job_id)
   ▼
storage/output/<post_job_id>.png  — PNG RGBA 300 DPI sẵn in
```

## 4. API

### Nhóm hệ thống
- `GET /api/health` — `status`, phiên bản, phase, trạng thái 4 thư mục.
- `GET /api/modes` — mô tả 2 chế độ; Mode A đã `available: true`.
- `GET /api/models/local` — model khả dụng, đã cache hay chưa, runtime ONNX và providers.
- `GET /docs` — Swagger UI.

### Tách nền local
`POST /api/extract/local` — `multipart/form-data`:
- `file` (bắt buộc): `.png .jpg .jpeg .webp`; Content-Type tương ứng; ≤ 25 MB; ≥ 16 px mỗi cạnh; ≤ 8000 px; ≤ 36 MP.
- `model` (tùy chọn): `isnet-general-use` (mặc định) hoặc `birefnet-general`.

Phản hồi 200:

```json
{
  "output_path": "...",
  "model": "isnet-general-use",
  "device": "cpu",
  "providers": ["CPUExecutionProvider"],
  "model_cached": true,
  "model_load_ms": 0,
  "processing_time_ms": 2295,
  "input_format": "PNG",
  "input_width": 320, "input_height": 320,
  "output_width": 320, "output_height": 320,
  "alpha_min": 0, "alpha_max": 255,
  "transparent_ratio": 0.9986,
  "job_id": "7a4da6ff8dd04d63a6f01497a3628d6a",
  "input_size_bytes": 1459,
  "output_size_bytes": 3021,
  "download_url": "/api/extract/local/<job_id>/result"
}
```

`GET /api/extract/local/{job_id}/result` trả PNG `image/png`. `job_id` phải khớp `^[0-9a-f]{32}$` (chặn path traversal), file phải tồn tại.

### Mode B — AI flat design extraction (Phase 4)

`POST /api/extract/mode-b` — `multipart/form-data`:

| Trường | Bắt buộc | Ý nghĩa |
|---|---|---|
| `file` | Có | Ảnh mockup áo `.png .jpg .jpeg .webp` (BMP bị chặn 415) |
| `provider` | Không (mặc định `openai`) | `openai` \| `gemini` |
| `api_key` | Có | API key của provider — chỉ tồn tại trong request này, không lưu disk/log/localStorage |
| `model` | Không | Model tùy ý; bỏ trống dùng `gpt-image-1` (OpenAI) / `gemini-2.5-flash-image` (Gemini) |
| `prompt_hint` | Không | Gợi ý thêm ≤ 500 ký tự, nối vào prompt hệ thống |
| `local_model` | Không | Model tách nền local chạy sau (mặc định `isnet-general-use`) |

Pipeline: AI dựng artwork phẳng nền trắng → tách nền local → lưu cả hai kết quả vào `storage/output`. Phản hồi 200 gồm mọi trường của kết quả tách nền (`model`, `device`, `processing_time_ms`, `alpha_min/max`, `transparent_ratio`, `output_path`…) cộng thêm:

```json
{
  "mode": "mode_b",
  "job_id": "…(cutout đã tách nền — dùng cho /api/process/post)",
  "flat_job_id": "…(ảnh phẳng nền trắng để đối chiếu)",
  "download_url": "/api/extract/local/<job_id>/result",
  "flat_download_url": "/api/extract/local/<flat_job_id>/result",
  "provider": "openai",
  "ai_model": "gpt-image-1",
  "ai_generation_ms": 14321,
  "flat_width": 1024, "flat_height": 1024,
  "flat_size_bytes": 1502331,
  "input_size_bytes": 482913,
  "total_time_ms": 16820
}
```

Ảnh phẳng và cutout đều tải được qua `GET /api/extract/local/{job_id}/result` hiện có (cùng quy tắc job_id hex-32). Xuất 300 DPI: `POST /api/process/post` với `job_id` của cutout — hai endpoint cũ không đổi.

### Hậu kỳ Mode A (print-ready)

`POST /api/process/post` — `multipart/form-data`. Nhận ảnh PNG **đã tách nền** (bắt buộc có kênh alpha) từ một trong ba nguồn — **chỉ được dùng đúng một**:

| Trường | Ý nghĩa |
|---|---|
| `file` | Upload PNG RGBA (Content-Type `image/png`) |
| `job_id` | job_id của kết quả `/api/extract/local` (đọc `storage/output/<job_id>.png`) |
| `path` | Đường dẫn PNG trong `storage/output` (tuyệt đối hoặc tương đối; ngoài thư mục này bị từ chối 400) |

Tham số hậu kỳ (form fields, tất cả tùy chọn):

| Tham số | Mặc định | Ràng buộc |
|---|---|---|
| `auto_crop` | `true` | Cắt viền trong suốt (alpha ≤ 2) |
| `crop_padding` | `24` | ≥ 0 |
| `defringe` | `true` | Khử viền trắng/đen (radius nội bộ 2) |
| `erosion_px` | `0` | 0–5 (ngoài khoảng → 422, không clamp) |
| `edge_refine` | `true` | Làm mượt cạnh alpha, bảo vệ nét 1–2 px |
| `preset` | `original` | `original` \| `3600x4800` \| `4500x5400` \| `custom` |
| `width`, `height` | — | Bắt buộc ≥ 1 khi `preset=custom`; cấm khi preset khác custom |
| `canvas_padding` | `0` | ≥ 0 và < nửa cạnh ngắn canvas |

Phản hồi 200: `PostProcessResult.to_dict()` kèm `job_id`, `source` (`upload` \| `job_id` \| `path`) và `download_url`:

```json
{
  "output_path": "...",
  "source_width": 420, "source_height": 320,
  "crop_box": [0, 0, 405, 305],
  "crop_padding": 24,
  "defringe_applied": true, "defringe_radius": 2,
  "erosion_px": 0, "edge_refined": true,
  "resized": false, "canvas_width": null, "canvas_height": null,
  "content_width": 405, "content_height": 305, "content_offset": null,
  "alpha_min": 0, "alpha_max": 255, "transparent_ratio": 0.6123,
  "dpi": 300.0, "dpi_verified": true,
  "stage_timings_ms": {"auto_crop_ms": 0, "defringe_ms": 1, "edge_refine_ms": 2, "canvas_ms": 0, "export_ms": 8},
  "processing_time_ms": 14, "output_size_bytes": 45678,
  "job_id": "7a4da6ff8dd04d63a6f01497a3628d6a",
  "source": "job_id",
  "download_url": "/api/process/post/<job_id>/result"
}
```

`GET /api/process/post/{job_id}/result` trả PNG `image/png` 300 DPI (cùng quy tắc job_id như endpoint tách nền).

### Mã lỗi (cùng envelope `{"error": {...}}`)

| Mã | HTTP | Nguyên nhân |
|---|---|---|
| `missing_filename`, `empty_file` | 400 | Thiếu file / file rỗng |
| `invalid_image` | 400 | Ảnh hỏng, không giải mã được |
| `invalid_job_id` | 400 | job_id sai định dạng |
| `source_not_allowed` | 400 | `path` ngoài storage/output |
| `unsupported_extension`, `unsupported_content_type` | 415 | Sai định dạng upload |
| `unsupported_image_format` | 415 | Nội dung không phải PNG/JPEG/WEBP |
| `file_too_large`, `image_too_large`, `image_dimensions_exceeded` | 413 | Vượt giới hạn |
| `image_too_small` | 422 | Nhỏ hơn 16 px |
| `invalid_mode`, `unsupported_model`, `validation_error` | 422 | Tham số sai |
| `missing_source`, `multiple_sources` | 422 | Thiếu / thừa nguồn ảnh cho post-process |
| `invalid_postprocess_options` | 422 | Tham số hậu kỳ sai (preset, padding, erosion ngoài 0–5...) |
| `invalid_canvas_padding` | 422 | canvas_padding ≥ nửa cạnh ngắn canvas |
| `missing_alpha` | 422 | Ảnh nguồn post-process không có kênh alpha |
| `no_foreground` | 422 | Ảnh không còn vùng hiển thị (alpha rỗng) |
| `result_not_found` | 404 | Không có kết quả |
| `model_unavailable` | 501 | rembg không đăng ký model |
| `phase_not_implemented` | 501 | Endpoint `/api/extract` cũ |
| `model_load_failed`, `processing_failed`, `output_write_failed`, `output_size_mismatch` | 500 | Lỗi runtime |
| `insufficient_memory` | 507 | ONNX không đủ RAM (thường gặp với birefnet) |
| `missing_api_key` | 422 | Mode B không truyền API key |
| `unsupported_ai_provider` | 422 | `provider` ≠ `openai`/`gemini` |
| `invalid_prompt_hint` | 422 | `prompt_hint` vượt 500 ký tự |
| `ai_auth_failed` | 401 | Provider từ chối API key (HTTP 401/403) |
| `ai_quota_exceeded` | 429 | Hết hạn mức / billing (HTTP 402/429) |
| `ai_safety_blocked` | 422 | Provider chặn nội dung (content policy / safety filter) |
| `ai_timeout` | 504 | Provider không phản hồi trong `ai_timeout_seconds` (180 s mặc định) |
| `ai_provider_error`, `ai_invalid_response` | 502 | Provider trả lỗi HTTP / sai tên model (404) / không trả ảnh / JSON không hợp lệ |

## 5. Tương thích đã kiểm chứng (không giả định)

Môi trường đo thực tế: Windows 11, Python 3.13.3 (64-bit), **rembg 2.0.89**, **onnxruntime 1.32.0** (bản CPU), **opencv-python-headless 5.1.0**, numpy 2.5, Pillow 13, 7.8 GB RAM.

| Tên model yêu cầu | Có trong registry? | Class rembg | File ONNX | Kết quả chạy thật |
|---|---|---|---|---|
| `isnet-general-use` | Có | `DisSessionGeneralUse` | ~170 MB | 2.3–5.0 s/ảnh (CPU), alpha (0,255) |
| `birefnet-general` | Có | `BiRefNetSessionGeneral` | ~927 MB | ~111 s/ảnh (CPU), alpha (0,255) |

Registry được đọc động qua `rembg.sessions.sessions`, không hard-code. Nếu bản rembg khác không có model, API trả `model_unavailable` thay vì lỗi mơ hồ.

Ghi chú bộ nhớ: BiRefNet dùng đầu vào 1024×1024 và rất tốn RAM. Trên máy 7.8 GB, lần chạy đầu có thể lỗi `bad allocation` khi RAM trống thấp; engine ánh xạ thành HTTP 507 `insufficient_memory` kèm gợi ý dùng ISNet. Khi đủ RAM, model chạy bình thường.

## 6. Quyết định kỹ thuật

**rembg + ONNX Runtime, không PyTorch.** `rembg[cpu]` kéo `onnxruntime`; không có torch trong dependency tree. Model tải một lần, cache tại `storage/models/<model>/`.

**Cache model qua `U2NET_HOME`.** rembg lưu theo `<home>/models/<name>`, nên engine đặt `U2NET_HOME = storage/`. Kết quả: `storage/models/isnet-general-use/*.onnx`. Tôn trọng biến môi trường có sẵn (dùng `setdefault`).

**Session tạo một lần, dùng lại.** `LocalRemovalEngine` giữ `dict[model → session]` với `threading.Lock` quanh khâu khởi tạo. Inference chạy trong threadpool của Starlette nên không chặn event loop.

**GPU tự động, có fallback và xác minh thật.** Chọn `CUDAExecutionProvider` nếu `onnxruntime.get_available_providers()` có nó, kèm `CPUExecutionProvider` dự phòng. Sau khi tạo session, đọc `session.inner_session.get_providers()` để báo đúng thiết bị thực tế — tránh trường hợp có shim CUDA nhưng thiếu cuDNN khiến ORT âm thầm chạy CPU.

**Giữ nguyên kích thước và alpha thật.** Ảnh được EXIF-transpose rồi chuyển RGB; rembg trả mask đã resize về kích thước gốc, engine kiểm tra lại và resize phòng hờ. Đầu ra luôn PNG RGBA, alpha được đo (`alpha_min`, `alpha_max`, `transparent_ratio`) trước khi trả JSON.

**Kiểm tra ảnh trước khi inference.** `Image.verify()` phát hiện file hỏng; giới hạn 16 px–8000 px và 36 MP chặn ảnh gây tràn RAM; upload vẫn giới hạn 25 MB khi stream.

**Post-processing tách bạch và an toàn RAM.** `PostProcessor` là module độc lập (Pillow + NumPy + OpenCV lazy-import), nhận RGBA từ engine hoặc file; mọi mảng trung gian được `del` ngay khi hết dùng; resize chạy **premultiplied** (nhân alpha trước, chia sau) nên pixel trong suốt không bao giờ làm loang màu vào mép; core màu (alpha=255) luôn giữ bit-exact.

**Hậu kỳ ưu tiên nét mảnh.** Erosion 0–5 px và edge-refine cùng dùng một quy tắc bảo vệ: phần alpha mà morphological opening 3x3 xoá sạch (chữ nhỏ, nét 1–2 px) được giữ nguyên giá trị, nên chữ không biến mất hay mờ đi khi làm mượt cạnh; contour lớn vẫn được smoothed với vị trí biên 50% không đổi. Defringe chỉ lan màu từ vùng đặc ra mép bán trong suốt trong bán kính 2–10 px, không bao giờ lan ngược màu viền vào trong.

**Nguồn ảnh post-process bị khoá trong storage/output.** `path` được resolve và bắt buộc nằm trong `storage/output` (chặn path traversal); `job_id` phải khớp hex 32 ký tự. Upload post-process chỉ nhận PNG có Content-Type tương ứng.

**Giải phóng file tạm.** Upload ghi vào `storage/temp/<job_id>.<ext>` và bị xoá trong `finally`, kể cả khi inference lỗi. File kết quả dở dang cũng bị xoá nếu xử lý thất bại.

**Mode B gọi AI qua httpx; API key chỉ sống trong một request.** `AIFlatExtractor` dùng httpx (đã có trong stack, không thêm dependency nặng, không PyTorch) gọi OpenAI Images Edits hoặc Gemini generateContent. OpenAI nhận multipart và tự thêm `input_fidelity=high` khi model là `gpt-image-*` để giữ đúng chữ/màu của thiết kế gốc. API key lấy từ form field, chỉ ghép vào header per-request — không ghi disk, không vào log, không echo trong `AppError.detail`, frontend không dùng localStorage. Lỗi provider ánh xạ sang mã ổn định: 401/403→`ai_auth_failed`, 402/429→`ai_quota_exceeded`, nội dung bị chặn→`ai_safety_blocked`, timeout→`ai_timeout`, còn lại→`ai_provider_error`/`ai_invalid_response` (404 kèm gợi ý kiểm tra tên model).

**Mode B nối qua engine hiện có (phương án A).** Endpoint mới chỉ làm AI + tách nền; ảnh phẳng trung gian (`flat_job_id`) và cutout (`job_id`) cùng nằm trong `storage/output`, nên post-panel frontend và `POST /api/process/post` tái dùng nguyên vẹn. Ảnh AI (1024–1536 px) nằm gọn trong ngưỡng engine; mọi handoff trung gian qua file, base64/byte buffer được `del` ngay sau khi dùng — không giữ chồng ảnh lớn trong RAM.

**Lỗi thống nhất.** Mọi lỗi đi qua `AppError` → `{"error": {"code", "message", "detail"}}`. Lỗi OOM được nhận diện riêng (507).

## 7. Kiểm thử

### tests/test_local_removal.py — tách nền (pytest + httpx, in-process qua TestClient)

- Ảnh nền trơn, nền phức tạp (noise + gradient), artwork nhiều chi tiết.
- PNG/JPEG/WEBP; xác nhận output là PNG RGBA, đúng kích thước, alpha có giá trị 0 và 255, tỷ lệ trong suốt > 0.
- Ảnh hỏng, sai đuôi, quá nhỏ, quá lớn, model không hỗ trợ.
- Tái sử dụng session (chỉ 1 session cho nhiều request), dọn sạch temp.
- Endpoint kết quả: chặn job_id sai, trả 404 khi không tồn tại.
- Regression: `/api/extract` cũ vẫn trả 501.
- `birefnet-general` chạy khi đặt `POD_TEST_BIREFNET=1` (tải ~927 MB).

### tests/test_post_processor.py — hậu kỳ Mode A (ảnh tổng hợp thật, không mock pipeline)

- **Chữ nhỏ 1–2 px**: với mặc định (erosion=0, auto-crop, defringe, edge refine) các nét 1 px/2 px giữ nguyên alpha 255, text giữ ≥ 240; tắt edge-refine thì toàn bộ kênh alpha bit-exact.
- **Artwork nhiều chi tiết**: 6 màu viền của artwork giữ bit-exact trong vùng đặc, biên mềm của mask được giữ lại.
- **Khử viền**: viền trắng và viền đen trong dôme bán trong suốt được tô đúng màu lõi trong bán kính 2 px, vùng ngoài bán kính giữ nguyên; tắt defringe thì viền còn nguyên (test đối chứng).
- **Nền trong suốt**: mép trong suốt được giữ, auto-crop cắt đúng hộp + đệm; ảnh trong suốt 100% bị chặn 422 `no_foreground`.
- **Ảnh lớn** 2200×1600 hoàn tất, DPI 300 được xác minh khi đọc lại file.
- **Preset canvas**: 3600×4800 (đủ khung), 4500×5400 (content 4050×5400 căn giữa, offset 225), custom 1200×900, canvas_padding; kiểm tra kênh alpha RGBA và metadata DPI 300 bằng Pillow trên file thật.
- **Erosion**: xói làm thu nhỏ khối đặc nhưng nét mảnh vẫn còn; erosion ngoài 0–5 bị clamp ở service.
- **Endpoint `/api/process/post`**: upload + download, custom preset, nguồn `job_id` / `path` (tuyệt đối & tương đối), chặn `path` ngoài storage/output, thiếu/thừa nguồn, sai tham số (erosion 6/-1, preset lạ, custom thiếu size, width khi không custom), upload hỏng / không alpha / trong suốt hoàn toàn / JPEG, guard của endpoint kết quả, giới hạn kích thước canvas theo settings.
- **End-to-end**: tách nền thật bằng ISNet rồi post-process theo `job_id`, tải file kiểm tra DPI.
- Regression: `/api/health`, `/api/modes`, `/api/extract` (501) không đổi.

### tests/test_mode_b.py — Mode B (httpx.MockTransport thay toàn bộ lượt gọi AI, không gọi API thật)

- **Full chain OpenAI** (mặc định `gpt-image-1`) và **Gemini** (model tùy chỉnh): 200, cutout + ảnh phẳng đúng kích thước, alpha có cả 0 và 255, tỷ lệ trong suốt > 0, tải được qua cả hai `download_url`, pixel giữa giữ màu artwork, góc ảnh phẳng trắng tinh.
- **Prompt**: prompt hệ thống + `prompt_hint` của người dùng tới đúng provider; model đã resolve nằm trong multipart; header `Authorization`/`x-goog-api-key` đúng.
- **Validate**: thiếu API key, sai provider, sai local_model (422), BMP bị chặn (415), hint quá dài (422 `invalid_prompt_hint`).
- **Ánh xạ lỗi provider**: 401→`ai_auth_failed`, 429→`ai_quota_exceeded`, 400 content-policy→`ai_safety_blocked`, 500/404→`ai_provider_error`, timeout→`ai_timeout`, connect-error→`ai_provider_error`; Gemini `promptFeedback.blockReason`/`finishReason`→`ai_safety_blocked`; text-only/data rỗng/url-only/ảnh hỏng→`ai_invalid_response`.
- **Dọn dẹp**: khi engine fail sau bước AI (ảnh phẳng quá nhỏ), không để lại file nào trong `storage/output` hay `storage/temp`.
- **Bảo mật key**: API key giả không xuất hiện trong log (bắt mọi mức DEBUG) hay trong response, trên cả đường thành công và thất bại.
- **Regression**: `/api/modes` mở Mode B (`available: true`), `/api/health` báo phase 4.

Kết quả toàn bộ suite: **78 passed, 1 skipped** (test birefnet chỉ chạy khi bật `POD_TEST_BIREFNET=1`), 2 cảnh báo deprecation từ FastAPI/Starlette, không có lỗi — gồm 15 test tách nền + 35 test hậu kỳ/post-process + 28 test Mode B.

## 8. Ranh giới giai đoạn

Đã xong Phase 1 + Phase 2 + hậu kỳ Mode A + Phase 4 (Mode B AI):
- Khung ứng dụng, cấu hình, logging, health check.
- Tách nền local với 2 model ONNX, cache, session reuse, GPU/CPU fallback.
- API `/api/extract/local`, metadata thời gian/thiết bị/kích thước, tải PNG.
- Post-Processing Engine (auto-crop, defringe, erosion 0–5, edge refine, preset canvas, 300 DPI) + `POST /api/process/post` + tải kết quả.
- Giao diện Mode A 3 bước: tải ảnh → tách nền → chỉnh hậu kỳ → tải PNG 300 DPI.
- Mode B (Phase 4): `AIFlatExtractor` gọi OpenAI/Gemini dựng artwork phẳng nền trắng (API key per-request, không lưu log/disk), endpoint `POST /api/extract/mode-b` nối AI → tách nền local, lưu kèm `flat_job_id` để đối chiếu; UI Mode B tái dùng post-panel xuất 300 DPI.
- Kiểm thử thực tế và tài liệu.

Chưa làm (không tự ý triển khai):
- Hàng đợi job, tiến trình, Bulk Processing.
- Dọn dẹp định kỳ `storage/output`, giới hạn dung lượng cache.
