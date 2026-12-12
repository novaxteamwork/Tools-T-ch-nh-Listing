# POD Design Extractor

Tool chạy trên máy để **tách Design hàng loạt cho Designer**. Upload nhiều ảnh mẫu (mockup áo), tool tự tách Design thành **PNG trong suốt (RGBA, 300 DPI)**, chấm điểm QA từng mẫu, rồi cho chọn và tải hàng loạt để designer mở ra tinh chỉnh tiếp.

Gồm Web App (FastAPI, cổng **8100**) và **Chrome extension** điều khiển tab ChatGPT và Gemini đã đăng nhập sẵn. Không cần API key.

## Tool làm gì

1. **Upload hàng loạt:** kéo thả tối đa 100 ảnh mẫu, lô tự chạy ngay.
2. **Tách Design qua ChatGPT (1 tab ổn định):** ChatGPT vẽ lại Design trên nền chroma, sau đó server tách nền, cắt viền, khử viền, làm mượt cạnh, giữ độ phân giải gốc.
3. **Chấm điểm QA bằng Gemini:** so ảnh mẫu với Design đã tách.
   - 🟢 **Đạt** khi điểm **> 90**: tách sạch, dùng được ngay.
   - 🟡/🔴 **Chưa đạt** (≤ 90): tự động tách lại sau mỗi lượt, **tối đa 3 lượt**. Hết lượt mà vẫn chưa đạt thì giữ bản có điểm cao nhất và đánh dấu **cần chỉnh tay**.
4. **Chọn & tải hàng loạt cho Designer:**
   - Tích từng mẫu (giữ **Shift** để chọn cả một dải), **Chọn tất cả**, **Chọn mẫu Đạt QA**, **Chọn mẫu cần chỉnh tay**, **Bỏ chọn tất cả**. Luôn hiện số mẫu đang chọn.
   - **Tải Design đã chọn (.ZIP)**, hoặc **⚡ Tải nhanh từng file** (mỗi Design một PNG riêng; Chrome sẽ hỏi cho phép tải nhiều tệp).
   - Mỗi file là PNG 32-bit RGBA trong suốt thật, **phóng cố định 4×** bằng AI (vd `1000×1100` → `4000×4400` px), 300 DPI, đặt tên `<tên ảnh>_design_transparent.png`, mở được ngay trong Photoshop/Illustrator.
   - **Nền trắng:** mỗi mẫu có thêm nút **Nền trắng** để tải `<tên ảnh>_white_bg.png`: cùng Design đó đặt trên nền trắng tinh `#FFFFFF` (PNG không kênh alpha, nên không bao giờ hiện nền đen hay ô caro). Ở thanh chọn, ô **Loại file** chọn tải bản trong suốt, bản nền trắng hoặc cả hai.
   - Mỗi mẫu hiện sẵn kích thước thật của file sẽ tải (vd `✓ Xuất 4×: 4456 × 4972 px · ⚡ 4× AI sẵn sàng`).
   - Bấm vào ảnh để xem Design cạnh ảnh gốc (nền xám/caro/trắng/đen), đọc nhận xét QA, cho Gemini chấm lại hoặc tách nền lại riêng ảnh đó.

## Cài đặt & chạy nhanh trên máy mới

Cần: **Python 3.11+**, **Google Chrome** đã đăng nhập **chatgpt.com** và **gemini.google.com**.

```bash
# 1. Lấy code
git clone <URL-repo-của-bạn> pod-design-extractor
cd pod-design-extractor

# 2. Cài đặt (tạo .venv, cài thư viện, tạo .env từ .env.example)
./scripts/setup_mac.sh            # macOS / Linux
# Windows: bỏ qua bước này, scripts\start_studio.bat tự cài lần đầu

# 3. Chạy server cổng 8100
./scripts/start_studio.sh         # macOS / Linux (tự mở trình duyệt; NO_BROWSER=1 để tắt)
scripts\start_studio.bat          # Windows
```

Cài thủ công (mọi hệ điều hành):

```bash
python3 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install --prefer-binary -r requirements-dev.txt
cp .env.example .env                # Windows: copy .env.example .env
python -m uvicorn pod_studio.main:app --host 127.0.0.1 --port 8100
```

Mở http://127.0.0.1:8100 (tài liệu API: `/docs`).

### Load Chrome extension

1. Vào `chrome://extensions`, bật **Developer mode**.
2. Bấm **Load unpacked**, chọn thư mục `chrome-extension/`.
3. Mở popup extension, kiểm tra **Web App URL** là `http://127.0.0.1:8100`.
4. Thả ảnh vào Web App: extension tự mở tab ChatGPT để tách và tab Gemini để chấm QA.

Sau khi sửa code extension, bấm ⟳ trên thẻ extension rồi tải lại trang Web App. Chi tiết: `chrome-extension/INSTALL.md`.

## Xuất file: AI Upscale cố định 4×

Mọi file tải về, dù tải lẻ, tải nhanh hay `.ZIP`, bản trong suốt hay nền trắng, đều được **phóng đúng 4 lần**: rộng ×4, cao ×4, giữ tỷ lệ, kèm **300 DPI** trong metadata PNG.

- **AI Real-ESRGAN** (`realesr-general-x4v3`, BSD-3-Clause) chạy bằng ONNX Runtime trên CPU, giống nhau trên Windows và macOS. Không cần PyTorch.
  - Lần đầu, server tự tải model khoảng 5 MB (kiểm tra SHA-256), đổi sang `.onnx` và lưu trong `storage/models/realesrgan/`. Những lần sau không cần mạng.
  - Nếu không tải hoặc chạy được model, ảnh đó tự dùng Lanczos để không gián đoạn. Giao diện báo lỗi, và server thử lại AI sau 10 phút.
- **Kênh alpha:**
  - Màu dưới vùng trong suốt được thay bằng màu nét gần nhất trước khi đưa vào AI, nên không sinh viền xám, đen hay màu chroma quanh nét mảnh và chữ nhỏ.
  - Kênh alpha được phóng riêng.
  - Nền ngoài luôn giữ `alpha = 0`: mọi điểm cách Design quá 1 pixel gốc bị ép về 0, các điểm mờ có alpha < 3 bị xoá.
- **Tốc độ:** khoảng 25 giây cho một Design 1100×1250 px trên Apple M1. Server upscale sẵn ngầm ngay khi tách nền xong và lưu cache (`<id>_x4.png`), nên bấm tải gần như có file ngay. Mẫu nào chưa xong hiện `⏳ đang upscale 4×…`.

| Biến `.env` | Mặc định | Ý nghĩa |
|---|---|---|
| `POD_UPSCALE_ENGINE` | `ai` | `ai` = Real-ESRGAN 4×; `lanczos` = không dùng AI. |
| `POD_UPSCALE_THREADS` | `0` | Số luồng CPU cho AI (0 = tự động). |
| `POD_UPSCALE_PREWARM` | `true` | Upscale sẵn ngay sau khi tách nền. |

## Dữ liệu

- Ảnh upload, Design, log và model AI nằm trong `storage/` (tự tạo, không commit).
- Không commit `.env`. `.gitignore` đã bỏ qua `.venv/`, `storage/`, file tạm.

## Kiểm thử

```bash
.venv/bin/python -m pytest -q
```
