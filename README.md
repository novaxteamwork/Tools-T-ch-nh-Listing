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
   - Mỗi file là PNG 32-bit RGBA trong suốt thật, độ phân giải gốc, 300 DPI, đặt tên `<tên ảnh>_design_transparent.png`, mở được ngay trong Photoshop/Illustrator.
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

## Dữ liệu

- Ảnh upload, Design, log và model AI nằm trong `storage/` (tự tạo, không commit).
- Không commit `.env`. `.gitignore` đã bỏ qua `.venv/`, `storage/`, file tạm.

## Kiểm thử

```bash
.venv/bin/python -m pytest -q
```
