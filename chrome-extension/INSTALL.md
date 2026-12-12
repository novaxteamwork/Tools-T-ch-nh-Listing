# Extension "POD Extractor – ChatGPT Worker" (v2.3.0)

Extension nhận **lô ảnh** (tối đa 100 ảnh) từ Web App POD Extractor và chạy
**nhiều tab ChatGPT song song** để tách design. Mỗi ảnh kết quả tự về Web App,
được tách nền trong suốt (giữ nguyên chữ) và hậu kỳ thành PNG 300 DPI.

Có 2 cụm tab chạy độc lập:
- **ChatGPT Worker**: tách design từ ảnh mockup.
- **Gemini QA Worker** (từ v2.3.0): so design đã tách với mockup gốc và chấm điểm 0–100, miễn phí qua giao diện web
  `gemini.google.com`, không dùng API.

## 1. Cài lần đầu / cập nhật từ bản cũ

1. Mở Chrome, vào `chrome://extensions`.
2. Bật **Developer mode** (góc trên bên phải).
3. Nếu đã có bản cũ ("POD Extractor – Gemini Worker"): bấm **Remove** để gỡ nó.
   Làm việc này ở **mọi profile Chrome** có cài bản cũ: bản cũ không nhận việc nữa.
4. Bấm **Load unpacked** → chọn thư mục `Pod-extractor-main/chrome-extension`.
5. Kiểm tra thẻ extension ghi **2.3.0**.

## 2. Chạy một lô ảnh (tự động hoàn toàn)

Extension **luôn trực chiến**: không cần mở popup hay bấm Bắt đầu.

1. Đăng nhập ChatGPT trong Chrome (chỉ cần làm một lần).
2. Mở Web App (`http://127.0.0.1:8100`) → **Tách Design qua ChatGPT (hàng loạt)** → kéo-thả
   tối đa 100 ảnh → bấm **Tách Design qua ChatGPT**.
3. Extension tự nhận ngay và mở tab ChatGPT **trong cửa sổ Chrome đang dùng**, đúng theo số ảnh:
   1 ảnh → 1 tab, 3 ảnh → 3 tab, 100 ảnh → tối đa "Số tab tối đa" (mặc định 4), chạy cuốn chiếu.
   Các tab mở lệch nhau 2–3 giây.
4. Hết ảnh: tab thừa tự đóng, giữ lại 1 tab (chọn **Tự đóng tab khi xong lô** trong popup để đóng hết).
5. Xong thì bấm **Tải tất cả file PNG trong suốt (.ZIP)**: tên file giữ đúng tên ảnh gốc.

**⏸ Tạm dừng** (trong popup) chỉ để dừng khẩn cấp: các tab không nhận ảnh mới, ảnh đang làm dở vẫn
làm xong. Extension tự chạy lại khi bạn bấm nút trên Web App, khi khởi động lại Chrome, hoặc khi bấm ⟳.

## 2b. Kiểm duyệt tự động bằng Gemini (QA)

1. Đăng nhập **Gemini** (`https://gemini.google.com/app`) trong cùng Chrome, chỉ cần một lần.
2. Mỗi design tách nền xong được đưa vào hàng đợi QA. Extension tự mở tab Gemini (tối đa **2 tab**,
   đổi ở "Số tab Gemini QA tối đa" trong popup; 0 = tắt), đính kèm 2 ảnh `1_mockup_goc.jpg` và
   `2_design_da_tach.png` (design trên nền xám #808080), rồi đọc kết quả JSON Gemini trả về.
3. Trên Web App mỗi ảnh có huy hiệu: 🟢 **Đạt** (90–100) · 🟡 **Cần xem lại** (75–89) · 🔴 **Lỗi** (< 75).
   Bấm vào ảnh để xem **so sánh song song** kèm nhận xét tiếng Việt, và nút **Gemini chấm lại**.
4. Bật **"Tự động đẩy lại cho ChatGPT tách lại nếu bị chấm FAIL (tối đa 1 lần)"** trước khi bấm tách.
5. **Chỉ tải các file Đạt chuẩn (.ZIP)**: chỉ gồm các file 90–100 điểm.

Tab Gemini chỉ mở khi có ảnh chờ chấm, giữ lại 1 tab khi ChatGPT còn đang tách, và đóng hết khi xong lô.
Sau mỗi cặp ảnh, tab mở đoạn chat Gemini mới.

## 3. Chỉ 1 profile Chrome được chạy

Server chỉ giao việc cho **1 profile Chrome** tại một thời điểm: profile nào bấm nút
trên Web App thì profile đó chạy. Profile khác (nếu cũng cài extension) tự đóng tab và
không nhận ảnh.

## 4. Tự xử lý sự cố

| Tình huống | Hệ thống làm gì |
|---|---|
| Một tab quá 175 giây chưa có ảnh | Báo lỗi, ảnh về hàng đợi cho tab khác (tối đa 2 lần chạy lại), sau đó báo **Lỗi** |
| Tab bị đóng / Chrome tắt giữa chừng | Sau 3 phút server tự trả ảnh về hàng đợi |
| ChatGPT báo giới hạn ("You've reached our limit…") | Tab đó trả ảnh về hàng đợi (không tính là lỗi) và nghỉ 30 giây |
| Ảnh báo **Lỗi** trên Web App | Bấm **Chạy lại** trên ảnh đó, hoặc **Chạy lại tất cả ảnh lỗi** |
| Ảnh đã hiện trên tab ChatGPT nhưng không tự về | Bấm nút 📤 ở góc dưới trái tab đó |

Sau mỗi ảnh, tab tự mở **đoạn chat mới** để ảnh sau không bao giờ lẫn với ảnh trước.

## 5. Xem log khi cần báo lỗi

- Log tổng (các tab): `chrome://extensions` → POD Extractor → **service worker** → tab Console.
- Log từng tab ChatGPT: mở tab đó → `Cmd + Option + J`, dòng bắt đầu bằng `[POD ChatGPT]`.
- Log từng tab Gemini QA: dòng bắt đầu bằng `[POD Gemini QA]`; thanh tím ở đầu tab: `🧪 POD QA <mã>: …`.
- Thanh trạng thái ở đầu mỗi tab ChatGPT: `🤖 POD Worker <mã>: …`, màu đỏ = lỗi kèm lý do.
