# AI POD Listing Tool

Công cụ POD chạy trên máy: Web App (FastAPI, cổng **8100**) + **Chrome extension** điều khiển tab ChatGPT và Gemini của bạn. Không cần API key.

- **Tách Design (ChatGPT, 1 tab) + QA Gemini:** ảnh mẫu → Design nền chroma → tách nền → Gemini chấm điểm (Đạt khi > 90). Ảnh chưa đạt tự tách lại sau mỗi lượt, tối đa 3 lượt. Listing (Mockup, Title, 3 Tags, Description) được tạo sau khi cả lô xong.
- **Chọn & tải Design cho Photoshop:** PNG 32-bit RGBA trong suốt thật, độ phân giải gốc, 300 DPI, tên `<tên ảnh>_design_transparent.png`, tải lẻ hoặc gói `.ZIP`.
- **Tạo listing dựa trên Data cào:** 1 ảnh sản phẩm → 1 listing tương tự (ảnh chụp thật, nền đa dạng + Title, 3 Tags, Description). Không tách Design, không QA.

## Cài đặt trên máy mới

Cần: **Python 3.11+**, **Google Chrome** đã đăng nhập ChatGPT và Gemini.

### 1. Clone

```bash
git clone <URL-repo-của-bạn> ai-pod-listing-tool
cd ai-pod-listing-tool
```

### 2. Tạo `.env`

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

Mặc định chạy ở `127.0.0.1:8100`; để nguyên là được.

### 3. Cài Python & thư viện

macOS / Linux:

```bash
./scripts/setup_mac.sh
```

Hoặc thủ công (mọi hệ điều hành):

```bash
python3 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install --prefer-binary -r requirements-dev.txt
```

### 4. Chạy server cổng 8100

```bash
./scripts/start_studio.sh           # macOS / Linux (tự mở trình duyệt; NO_BROWSER=1 để tắt)
scripts\start_studio.bat            # Windows (tự tạo .venv + cài thư viện lần đầu)
# hoặc: .venv/bin/python -m uvicorn pod_studio.main:app --host 127.0.0.1 --port 8100
```

Mở http://127.0.0.1:8100 (API docs: `/docs`).

### 5. Load Chrome extension

1. Vào `chrome://extensions`, bật **Developer mode**.
2. Bấm **Load unpacked** → chọn thư mục `chrome-extension/`.
3. Mở popup extension, kiểm tra **Web App URL** là `http://127.0.0.1:8100`, rồi bấm chạy.
4. Đăng nhập sẵn chatgpt.com và gemini.google.com trên Chrome đó.

Sau khi sửa code extension: bấm ⟳ trên thẻ extension rồi tải lại trang Web App.

Chi tiết: `chrome-extension/INSTALL.md`, `docs/`.

## Dữ liệu & bảo mật

- Ảnh upload, Design, Listing, log và model AI nằm trong `storage/` (tự tạo, không commit).
- Không commit `.env`. `.gitignore` đã bỏ qua `.venv/`, `__pycache__/`, `storage/`, file tạm.

## Kiểm thử

```bash
.venv/bin/python -m pytest -q
```
