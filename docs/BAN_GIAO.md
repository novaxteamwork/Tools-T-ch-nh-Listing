# POD Extractor AI — Báo cáo bàn giao kỹ thuật (v0.4.0)

> Cập nhật: 2026-12-07. Đọc file này trước tiên. Chi tiết kiến trúc/API xem `ARCHITECTURE.md`, hướng dẫn người dùng xem `HUONG_DAN_SU_DUNG.txt`.

## 👉 Việc cần làm NGAY (bước tiếp theo)

**A/B test Mode A trên ảnh mockup thật** (mục 4, bước 1). Chưa từng kiểm chứng chất lượng trên ảnh thật — mọi số liệu hiện có đến từ ảnh tổng hợp nhỏ (< 600 px, lớn nhất 2048×2048). Mọi quyết định sau (model mặc định, thông số hậu kỳ, Bulk, Mode B) phụ thuộc kết quả bước này.

Nguyên tắc làm việc của dự án: **làm từng giai đoạn một**, xong giai đoạn nào thì dừng lại để review, không tự ý làm sang giai đoạn kế tiếp.

---

## 1. Khả năng thực tế của tool hiện tại

**Luồng Mode A chạy hoàn chỉnh end-to-end:**

1. **Upload** — PNG/JPG/WebP/BMP, ≤ 25 MB, mỗi cạnh 16–8000 px, tổng ≤ 36 MP, tự xoay theo EXIF.
2. **Tách nền local** (`pod_studio/services/local_remover.py`) — rembg 2.0.89 + ONNX Runtime CPU, không PyTorch.
   - Ảnh ≤ 4 MP được *decontaminate* (khử màu nền lẫn ở mép); nếu lỗi tự chạy lại cắt thường, không trả 500.
   - Giữ tối đa 2 model trong RAM (LRU), nạp model thứ 3 thì gỡ model cũ nhất.
   - Hết RAM → API trả HTTP **507 `insufficient_memory`**.
3. **Hậu kỳ** (`pod_studio/services/post_processor.py`) — auto-crop, defringe, erosion 0–5 px, edge-refine có bảo vệ nét mảnh, ngưỡng alpha tối thiểu 16; khổ in: giữ nguyên / 3600×4800 / 4500×5400 / tùy chỉnh (resize premultiplied).
4. **Xuất PNG 300 DPI** — ghi xong đọc lại để kiểm tra kích thước và DPI.

**Model local:**

| Model | Dung lượng | Có sẵn trong `storage/models` | Thực tế trên máy 8 GB |
|---|---|---|---|
| `isnet-general-use` (mặc định) | 170 MB | Có | ~3,2 s/ảnh (TB 91 lượt trong log) |
| `birefnet-general-lite` | ~215 MB | **Chưa** — tải khi dùng lần đầu | Chưa chạy lần nào |
| `birefnet-general` | 927 MB | Có | ~98 s/ảnh 256×256, dễ hết RAM |

**Giới hạn trên máy 8 GB RAM, không GPU:** `birefnet-general` gần như không dùng được; đường GPU (CUDA) có code nhưng chưa test; ảnh thật ≥ 4000 px chưa kiểm chứng.

## 2. Dự án đang dừng ở đâu

| Module | Trạng thái |
|---|---|
| Mode A (`POST /api/extract/local`) | ✅ Xong, có test chạy model thật. Chưa đánh giá chất lượng trên ảnh thật. |
| Hậu kỳ (`POST /api/process/post`) | ✅ Xong. Nhận đúng 1 nguồn: file upload (chỉ PNG) / `job_id` / `path` trong `storage/output`. 39 test. |
| Frontend (`frontend/index.html`) | ✅ Một trang 3 bước: upload → tách → hậu kỳ → tải. ❌ Chưa có "Studio", chưa có xem trước/sau, chưa có so sánh A/B. |
| Mode B (`POST /api/extract/mode-b`) | ⚠️ **Code xong**: OpenAI `gpt-image-1` / Gemini `gemini-2.5-flash-image` vẽ lại artwork nền trắng → tách nền local → hậu kỳ. API key nhập theo từng request, không lưu. 28 test đều **giả lập AI** — **chưa từng gọi API thật**. |
| Bulk processing / hàng đợi / tiến trình | ❌ Chưa làm (không có endpoint, ô chọn file chỉ nhận 1 file). |
| Dọn `storage/output` | ❌ Chưa có (đang có 134 file, ~40 MB). |
| Code cũ còn sót | `pod_studio/services/background_removal.py`, `pattern_extraction.py` là stub `NotImplementedError` với docstring lỗi thời; `POST /api/extract` cũ luôn trả 501. |
| Tests | 93 test (lần chạy gần nhất: 91 đạt, 2 skip, ~86 s). 2 test BiRefNet chỉ chạy khi đặt `POD_TEST_BIREFNET=1` / `POD_TEST_BIREFNET_LITE=1`. Chưa có test nào dùng ảnh thật. |

## 3. Rủi ro / lưu ý khi vận hành và bàn giao

1. **Phiên bản Python** — `scripts/start_studio.bat` chỉ kiểm tra có `python` trên PATH, không kiểm tra phiên bản. Mới kiểm chứng trên **Python 3.13.3**. numba/pymatting (dùng cho decontaminate) có thể không cài được trên bản khác.
2. **Lần đầu dùng model cần internet** — rembg tự tải model về `storage/models` (`birefnet-general` 927 MB; request đầu tiên có thể rất lâu). `storage/models` bị `.gitignore` → khi bàn giao phải copy thư mục này riêng hoặc tải trước.
3. **Model có thể lưu sai chỗ** — code dùng `os.environ.setdefault("U2NET_HOME", ...)`; nếu máy mới đã có biến môi trường `U2NET_HOME` thì model sẽ nằm ngoài `storage/models`.
4. **File `.env`** — hiện không có `.env` và không có `.env.example`. Mọi biến cấu hình phải có tiền tố `POD_` (vd `POD_DECONTAMINATE_MAX_PIXELS`, `POD_MAX_UPLOAD_MB`); biến kiểu danh sách (vd `POD_LOCAL_MODEL_CHOICES`) phải viết dạng JSON. API key Mode B **không** đọc từ `.env` — người dùng nhập trên giao diện.
5. **Giao diện cần internet** — Tailwind tải qua CDN; offline thì mất toàn bộ định dạng.
6. **Không giới hạn số tác vụ chạy đồng thời** — lock chỉ bảo vệ bước nạp model; 2 request nặng song song (vd 2 lượt BiRefNet) dễ làm máy 8 GB hết RAM.
7. **Giới hạn ảnh** — ảnh > 4 MP bỏ qua decontaminate; RAM của hậu kỳ với ảnh gần 36 MP chưa đo; hậu kỳ từ file ngoài chỉ nhận PNG; Mode B không nhận BMP.
8. **Chất lượng in Mode B** — AI trả ảnh khoảng 1–1,5K px, bước canvas sẽ **phóng to** lên 4500×5400 → bản in mờ. AI có thể vẽ sai chữ/chi tiết (prompt chỉ yêu cầu giữ nguyên, không đảm bảo).
9. **Ổ đĩa đầy dần** — kết quả trong `storage/output` không bao giờ tự xóa.
10. Thêm model mới vào `local_model_choices` thì phải thêm `<option>` tương ứng trong `frontend/index.html` (dropdown đang hardcode).

## 4. Lộ trình việc cần làm tiếp theo (theo thứ tự ưu tiên)

1. **A/B test Mode A trên ảnh thật** ← *bắt đầu từ đây*
   - Chuẩn bị 20–30 mockup thật: nền phẳng, nền phức tạp, chữ mảnh, kích thước 2K–6K.
   - So sánh `isnet-general-use` và `birefnet-general-lite` (cần tải ~215 MB), mỗi model chạy cả bật/tắt decontaminate (`POD_DECONTAMINATE_MAX_PIXELS=0` để tắt).
   - Ghi lại: thời gian xử lý, RAM cao nhất, chất lượng mép/chữ mảnh, có quầng viền hay không.
2. **Chốt thông số mặc định** theo kết quả bước 1: model mặc định, `decontaminate_max_pixels`, `alpha_visibility_floor`, mức erosion. Đo RAM hậu kỳ với ảnh 20–36 MP.
3. **Làm chắc để bàn giao/vận hành**: thêm `.env.example`; `scripts/start_studio.bat` kiểm tra phiên bản Python; script tải model trước; đặt `U2NET_HOME` cố định (không `setdefault`); giới hạn 1 tác vụ suy luận tại một thời điểm; dọn dẹp `storage/output` định kỳ; cân nhắc Tailwind offline.
4. **Dọn code thừa**: bỏ 2 service stub, `POST /api/extract` cũ và trường `handler` trong `pod_studio/services/registry.py`.
5. **Giao diện Studio**: xem trước/sau, nền ô caro (checkerboard), phóng to vùng mép, so sánh nhanh 2 model.
6. **Bulk processing**: chọn nhiều file, hàng đợi chạy tuần tự từng ảnh (phù hợp 8 GB RAM), API theo dõi tiến trình, tải kết quả dạng ZIP, lỗi ảnh nào báo riêng ảnh đó.
7. **Đưa Mode B vào dùng thật**: gọi thử API thật với chi phí nhỏ trên ~10 mockup cho cả OpenAI và Gemini; đánh giá độ đúng chữ/chi tiết; chọn cách xử lý độ phân giải (thêm bước upscale bằng ONNX, vd Real-ESRGAN, hoặc giới hạn khổ in của Mode B).
8. **Tests**: thêm bộ ảnh thật để kiểm tra hồi quy chất lượng; chạy lại toàn bộ suite kèm cả test BiRefNet.

## Phụ lục — Chạy nhanh

```bat
scripts/start_studio.bat                      :: tạo .venv, cài thư viện, chạy http://127.0.0.1:8100
.venv\Scripts\python.exe -m pytest -q          :: chạy test (~1,5 phút, ghi ảnh vào storage/output)
```

- Giao diện: http://127.0.0.1:8100 — Tài liệu API: http://127.0.0.1:8100/docs
- Log: `storage/logs/app.log` · Kết quả: `storage/output` · Model: `storage/models`
- Môi trường đã kiểm chứng: Python 3.13.3, rembg 2.0.89, onnxruntime 1.32 (CPU), opencv-python-headless 5.1, numpy 2.5, Pillow 13, Windows 11, RAM 7,8 GB.
