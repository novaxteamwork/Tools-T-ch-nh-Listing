# POD Design Extractor

Tool chạy trên máy để **tách Design hàng loạt cho Designer**. Upload nhiều ảnh mẫu (mockup áo), tool tự tách Design thành **PNG trong suốt (RGBA, 300 DPI)**, chấm điểm QA từng mẫu, rồi cho chọn và tải hàng loạt để designer mở ra tinh chỉnh tiếp.

Gồm Web App (FastAPI, cổng **8100**) và **Chrome extension** điều khiển tab ChatGPT và Gemini đã đăng nhập sẵn. Không cần API key.

## Tool làm gì

1. **Upload hàng loạt, chưa tách ngay:** kéo thả tối đa 100 ảnh mẫu. Ảnh chỉ được tải lên và chờ ở trạng thái `🕓 Chờ cấu hình / Sẵn sàng tách`; extension không nhận, nên không tốn lượt ChatGPT.
1b. **Chọn nhà in + vùng in, rồi bấm Tách:** mỗi Design có ô chọn **nhà in** (`MKP`, `Pressify`, `Burger`) và **vùng in** (`Front`, `Back`). Thanh **🖨️ Nhà in & vùng in** đặt giá trị mặc định cho ảnh sắp tải lên và có nút **Áp dụng cho tất cả**. Bấm **▶ Tách** trên từng Design, hoặc **▶ Tách tất cả** cho cả lô. Trạng thái: `Chờ cấu hình / Sẵn sàng tách` → `⏳ Đang tách` → `✓ Hoàn tất · Xuất MKP Front: 4500 × 5100 px`.
2. **Tách Design qua ChatGPT (1 tab ổn định):** ChatGPT vẽ lại Design trên nền chroma, sau đó server tách nền, cắt viền, khử viền, làm mượt cạnh, giữ độ phân giải gốc.
3. **Chấm điểm QA bằng Gemini:** so ảnh mẫu với Design đã tách.
   - 🟢 **Đạt** khi điểm **> 90**: tách sạch, dùng được ngay.
   - 🟡/🔴 **Chưa đạt** (≤ 90): tự động tách lại sau mỗi lượt, **tối đa 3 lượt**. Hết lượt mà vẫn chưa đạt thì giữ bản có điểm cao nhất và đánh dấu **cần chỉnh tay**.
4. **Chọn & tải hàng loạt cho Designer:**
   - Tích từng mẫu (giữ **Shift** để chọn cả một dải), **Chọn tất cả**, **Chọn mẫu Đạt QA**, **Chọn mẫu cần chỉnh tay**, **Bỏ chọn tất cả**. Luôn hiện số mẫu đang chọn.
   - **Tải Design đã chọn (.ZIP)**, hoặc **⚡ Tải nhanh từng file** (mỗi Design một PNG riêng; Chrome sẽ hỏi cho phép tải nhiều tệp).
   - Mỗi file là PNG 32-bit RGBA trong suốt thật, **đúng khổ của nhà in đã chọn** (xem bên dưới), 300 DPI, đặt tên `<tên ảnh>_design_transparent.png`, mở được ngay trong Photoshop/Illustrator.
   - **Nền trắng:** mỗi mẫu có thêm nút **Nền trắng** để tải `<tên ảnh>_white_bg.png`: cùng Design đó đặt trên nền trắng tinh `#FFFFFF` (PNG không kênh alpha, nên không bao giờ hiện nền đen hay ô caro). Ở thanh chọn, ô **Loại file** chọn tải bản trong suốt, bản nền trắng hoặc cả hai.
   - Mỗi mẫu hiện sẵn kích thước thật của file sẽ tải (vd `✓ Hoàn tất · Xuất MKP Front (mặt trước): 4500 × 5100 px · ⚡ 4× AI sẵn sàng`). Đổi nhà in / vùng in sau khi tách xong cũng được: chỉ đổi khổ file xuất, không tách lại.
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

**Khởi động lại / chạy nền (macOS):** dùng `./scripts/restart_studio.sh`. Script dừng server cũ, **chờ cổng 8100 trống
hẳn** rồi mới chạy server mới, và chỉ báo `OK` khi chính tiến trình mới đã trả lời (log ở `storage/logs/server.out`).
Đừng dùng `kill …; start_studio.sh` liền nhau: server cũ cần vài giây để tắt, nên `start_studio.sh` thấy cổng còn bị
chiếm và thoát ngay. Kết quả là không còn server nào chạy và trang web báo **"Failed to fetch"**.

**Trang báo "Không kết nối được server POD…" / "Failed to fetch":** server không chạy. Kiểm tra nhanh:

```bash
lsof -nP -iTCP:8100 -sTCP:LISTEN               # phải có một dòng Python … (LISTEN)
curl -s http://127.0.0.1:8100/api/health        # phải trả JSON
tail -20 storage/logs/server.out                # lý do server dừng / không lên
```

### Load Chrome extension

1. Vào `chrome://extensions`, bật **Developer mode**.
2. Bấm **Load unpacked**, chọn thư mục `chrome-extension/`.
3. Mở popup extension, kiểm tra **Web App URL** là `http://127.0.0.1:8100`.
4. Thả ảnh vào Web App: extension tự mở tab ChatGPT để tách và tab Gemini để chấm QA.

Sau khi sửa code extension, bấm ⟳ trên thẻ extension rồi tải lại trang Web App. Chi tiết: `chrome-extension/INSTALL.md`.

## Chế độ Prompt (Prompt 1 / Prompt 2)

Mỗi Design chọn **Nhà in**, **Vùng in** và **Chế độ Prompt** trước khi bấm **Tách**. Thanh "Áp dụng cho tất cả"
đặt cả ba cho mọi Design của lô; giá trị nào không gửi thì Design giữ giá trị của nó. Cấu hình nằm ở
`pod_studio/core/prompt_modes.py` (`GET /api/prompt-modes`). Muốn thêm Prompt 3 thì thêm một mục `PromptMode`,
và nếu cần mẫu phân tích khác thì thêm vào `ANALYSIS_TEMPLATES` trong `design_jobs.py`.

| Chế độ | Luồng |
|---|---|
| `prompt_1` (mặc định) | 1 tin nhắn: ảnh + prompt chung (`DESIGN_PROMPT` + nền chroma chọn theo màu ảnh), như trước. |
| `prompt_2` | Chặng A: ChatGPT phân tích mockup → JSON đặc tả → `tailored_prompt`. Chặng B: vẽ theo `tailored_prompt` + quy tắc cố định, nền `#FF00FF`. |

**Chặng A** (`_ANALYSIS_JSON_SPEC_V1`): ChatGPT chỉ trả lời bằng chữ, đọc ảnh từ trên xuống dưới, trái sang phải,
và trả về 1 object JSON gồm các khoá `layout`, `text_lines`, `line_spacing`, `symbols`, `graphics`,
`frames_and_borders`, `palette`, `stroke_weight`, `surface`, `negative_spaces`, `must_not`, `tailored_prompt`.
`tailored_prompt` bắt buộc khoá các điểm: bố cục và tỉ lệ giữ 100%, làm phẳng nếp vải, lề ~5%, nền `#FF00FF` phủ cả
các lỗ trong chữ và các vùng âm.

**Chặng B**: `IMAGE_PROMPT_HEAD` + `tailored_prompt` + `DESIGN_PROMPT` (nền `#FF00FF`), rồi tách nền chroma →
làm sạch viền → Gemini QA → xuất theo khổ nhà in (giữ tỉ lệ, căn giữa, Lanczos).

Server phân tích câu trả lời chặng A (`parse_analysis_reply`: đọc JSON, tha dấu phẩy thừa; nếu không có JSON thì
tìm khối `<<<TAILORED_IMAGE_PROMPT…>>>`, cuối cùng là câu trả lời dài). Nếu server không phản hồi, extension tự phân
tích. Lưu lại ở:
- Modal so sánh: mục **📝 Prompt riêng** và **🔎 JSON đặc tả mockup**.
- `GET /api/design-jobs/{id}/tailored-prompt` (tối đa 10 lượt).
- `storage/jobs/<jobId>/tailored_prompt_run<N>_attempt<M>.txt` và `analysis_spec_run<N>_attempt<M>.json`.
- Log server, dòng `tailored prompt | job=… | mode=prompt_2 | spec=yes`.

Lưu ý:
- Prompt 2 cần extension ≥ 3.2.0. Nếu đặt prompt tuỳ chỉnh trong popup extension, mọi Design chạy 1 tin nhắn.
- Lô dùng chế độ tách "Nền trắng" hoặc "AI" luôn chạy Prompt 1, vì bước tách nền của chúng cần ảnh nền trắng.
- Chế độ Prompt được đọc lúc ChatGPT nhận Design, nên đổi được trước khi Tách hoặc trước khi Chạy lại.
- Thời hạn mỗi job là 330 s ở server và 320 s ở extension, đủ cho 2 tin nhắn.

## Gemini QA khắt khe (chuẩn "in được ngay")

Chính sách nằm ở `pod_studio/core/qa_policy.py` (`GET /api/qa-policy`). Kiểm tra kỹ thuật ở
`pod_studio/services/qa_checks.py`, prompt ở `qa_prompt()` trong `design_jobs.py`.

Khi tab Gemini nhận một design:
1. Server **tự đo** trên design đã tách:
   - khổ file xuất có đúng nhà in không (MKP/Pressify 4500×5100, Burger 4200×4800);
   - design có rỗng không;
   - viền còn ánh màu chroma không;
   - tỉ lệ biên mờ;
   - số hạt bẩn lẻ;
   - ảnh nguồn có phải phóng quá nhiều không.
2. Gemini nhận mockup, design trên nền xám, nhà in / vùng in / khổ / chế độ prompt và các số đo ở bước 1. Gemini
   trả về JSON gồm `score`, `criteria` (5 tiêu chí, mỗi tiêu chí có `score` và `note`), `issues` (`criterion`,
   `severity` critical/major/minor, `where`, `problem`, `fix`), `textNote`, `visualNote`, `summaryVi`.
3. Server quyết định:

| Tiêu chí | Trọng số | Tối thiểu |
|---|---|---|
| `text_accuracy`: chữ, số, ký hiệu | 30% | 95 |
| `layout_proportion`: bố cục & tỷ lệ | 20% | 85 |
| `colour_tone_stroke`: màu, sắc độ, nét | 15% | 85 |
| `sharpness_edges`: độ sắc & biên | 15% | 85 |
| `negative_space_background`: lỗ trống & nền | 20% | 85 |

- **Điểm tổng** = giá trị thấp hơn giữa điểm Gemini và điểm theo trọng số.
- **PASS** khi đủ cả các điều kiện:
  - điểm tổng > 90;
  - mọi tiêu chí đạt mức tối thiểu;
  - không có lỗi critical hoặc major;
  - không có kiểm tra kỹ thuật nào thất bại ở mức critical.
- **RETRY:** ChatGPT tách lại ở lượt sau. Danh sách lỗi kèm cách sửa (`qa_feedback`) được gắn vào prompt, ở cả
  Prompt 1 lẫn hai chặng của Prompt 2.
- **FAIL:** hết 3 lượt mà vẫn chưa đạt. Design giữ lần thử tốt nhất và hiện "⚠️ không khuyến nghị in".

Log QA:
- mỗi lần chấm lưu `storage/jobs/<jobId>/qa_run<N>_try<M>.json` (câu trả lời gốc và kết quả đã quyết định);
- trong log server, dòng `qa job claimed … | checks …`.
Câu trả lời kiểu cũ (5 khoá, không có `criteria`) vẫn được hiểu.

## Chống kẹt "Đang tách… 273s" (extension ≥ 3.3.0)

- **Nguyên nhân đã sửa:** `endJob` (gửi kết quả, mở chat mới) chạy chồng với vòng nhận việc của cùng tab. Tab nhận
  design kế tiếp rồi bị `endJob` chuyển trang và đặt về "idle", nên job bị mất dấu.
  - Giờ tab chỉ nhận việc khi đang "idle".
  - `endJob` chỉ trả tab về "idle" nếu tab vẫn đang ở chính bước dọn dẹp của nó.
- **Heartbeat** gửi danh sách job từng tab đang giữ và bước hiện tại. Server ghi lại thời gian từng bước
  (`job.steps`, log `design step | … | +12.3s | <bước trước> 8.1s → <bước mới>`). Job không còn được tab nào nhận là
  đang giữ trong 30 s (`design_orphan_grace_seconds`) thì được giao lại ngay, không phải chờ đủ 330 s.
- **Ảnh đến muộn** cho một job tab đã thôi giữ vẫn được nộp (`late: true`), nên công ChatGPT đã làm không mất.
- **Giới hạn thời gian:**

| Bước | Giới hạn |
|---|---|
| Gọi web app | 60 s |
| Tải ảnh kết quả | 30 s |
| Chờ ảnh ChatGPT | 135 s + 20 s để bấm ⚡ |
| Prompt 2 chặng A | 120 s |
| Cả job | 320 s (extension), 330 s (server) |
| Gemini, mỗi câu trả lời | 75 s |
| Gemini, cả job QA | 170 s (extension), 200 s (server) |

- **Card trên trang:**
  - hiện bước thật và thời gian đã ở bước đó;
  - hiện "⚠️ Có thể bị kẹt" khi extension ngừng báo quá 20 s, đứng một bước quá 180 s, hoặc tổng quá 300 s;
  - nút **↻ Giao lại** (`POST /api/design-jobs/{id}/requeue`).

### ChatGPT đã vẽ xong nhưng ảnh không về Web (extension ≥ 3.4.0)

- **Nguyên nhân:** extension tìm ảnh kết quả bằng cách quét các thẻ `<img>` trên trang ChatGPT. Tab ChatGPT chạy nền
  (bị ẩn sau tab Web App) có thể chưa vẽ ảnh ra trang trong nhiều phút. Log lúc hết giờ ghi "ảnh mới trên trang: 0,
  nút Stop=false", tức ảnh đã có trên ChatGPT nhưng trang chưa hiện. Khi bạn mở tab ra xem thì ảnh hiện, nhưng job đã
  hết giờ.
- **Dự phòng qua API ChatGPT:**
  - Sau 25 s chờ mà trang chưa có ảnh, cứ 8 s extension đọc thẳng dữ liệu đoạn chat
    (`/backend-api/conversation/<id>`). Lệnh gọi chạy cùng nguồn, dùng đăng nhập của chính tab, chỉ đọc, không tạo ảnh mới.
  - Nếu thấy ảnh ChatGPT vừa tạo xong (không phải ảnh bạn tải lên), extension tải ảnh về ngay. Bước ghi
    "Đã thấy ảnh trên ChatGPT (qua API, …s)".
  - Trước khi báo hết giờ, extension còn thử một lần cuối.
- **Mã đoạn chat:** mỗi lần thử, mã đoạn chat ChatGPT (`/c/<id>`) được báo về server qua heartbeat, lưu ở
  `job.conversations` và ghi log `design chat | job=… | attempt=… | conversation=…`.
- **Nút 📥 Lấy lại ảnh trên card:**
  - Hiện khi Design lỗi, đang chờ chạy lại sau lỗi, hoặc chờ ảnh quá 90 s.
  - Extension đọc ảnh mới nhất trong các đoạn chat của Design đó rồi nộp như ảnh muộn. Design chuyển sang tách nền,
    phóng 4×, xuất khổ in và QA như bình thường.
  - Ảnh còn đang tạo thì báo "ảnh chưa tạo xong"; bấm lại sau.
  - API: `POST /api/design-jobs/{id}/refetch`.
- **Profile chết:** extension ngừng heartbeat quá 60 s (đóng profile Chrome, đóng tab Web App, gỡ extension) thì job
  nó đang giữ được giao lại ngay (`design_dead_profile_seconds`). Không còn phải chờ 330 s.
- **Hàng đợi:** card đang chờ ghi "thứ N/M trong hàng đợi". Các lô dùng chung một hàng đợi và lô tạo trước được làm
  trước, nên khi chỉ có 1 tab ChatGPT, lô mới phải chờ các lô cũ.
- **Log từng bước** (`storage/logs/app.log`, `grep "design step\|design chat\|refetch"`):
  1. Đã gửi prompt (chat …) → đang chờ ảnh…
  2. Đã thấy ảnh trên ChatGPT (… s)
  3. Đang tải ảnh về Web App
  4. Server: đã lưu ảnh ChatGPT (… KB) → tách nền + làm sạch viền

## Xuất file: khổ nhà in (AI 4× + Lanczos)

| Nhà in | Vùng in | Canvas xuất (px) |
|---|---|---|
| MKP | Front, Back | 4500 × 5100 |
| Pressify | Front, Back | 4500 × 5100 |
| Burger | Front, Back | 4200 × 4800 |

Cấu hình nằm trong `pod_studio/core/print_providers.py` (`PRINT_PROVIDERS`). Thêm nhà in hoặc vùng in ở đó là giao diện và API tự nhận (`GET /api/print-providers`).

Mọi file tải về, dù tải lẻ, tải nhanh hay `.ZIP`, bản trong suốt hay nền trắng:
1. Design được **phóng 4× bằng AI** (bên dưới).
2. Sau đó được **đặt vừa canvas của nhà in**: lớn nhất có thể mà không méo (giữ tỷ lệ), **căn giữa**, resample **Lanczos** trên alpha nhân trước (không viền tối), phần còn lại trong suốt `alpha = 0`, PNG **300 DPI**.

Design tách trước khi có tính năng nhà in vẫn xuất đúng 4× như cũ.

- **AI Real-ESRGAN** (`realesr-animevideov3`, BSD-3-Clause), model Real-ESRGAN huấn luyện cho tranh vẽ / đồ hoạ phẳng: nét viền liền, sắc, không có quầng sáng và chấm nhiễu quanh nét như model ảnh chụp. Chạy bằng ONNX Runtime trên CPU, giống nhau trên Windows và macOS. Không cần PyTorch.
  - Lần đầu, server tự tải model khoảng 2,4 MB (kiểm tra SHA-256), đổi sang `.onnx` và lưu trong `storage/models/realesrgan/`. Những lần sau không cần mạng.
  - Nếu không tải hoặc chạy được model, ảnh đó tự dùng Lanczos để không gián đoạn. Giao diện báo lỗi, và server thử lại AI sau 10 phút.
- **Kênh alpha:**
  - Màu dưới vùng trong suốt được thay bằng màu nét gần nhất trước khi đưa vào AI, nên không sinh viền xám, đen hay màu chroma quanh nét mảnh và chữ nhỏ.
  - Alpha cũng đi qua **chính model AI** (như một ảnh xám), nên đường viền sắc, liền mạch và nằm khớp với màu. Vùng đục được chốt về đúng 255.
  - Khi phải dùng Lanczos, alpha được siết dốc quanh mốc 50%: viền gọn, không mờ nhoè, vẫn giữ nguyên hình dáng.
  - Nền ngoài luôn giữ `alpha = 0`: mọi điểm cách Design quá 3 px (ở kích thước 4×, theo dải tròn mượt) bị ép về 0, các điểm mờ có alpha < 3 bị xoá.
- **Tốc độ:** khoảng 25–30 giây cho một Design 1100×1250 px trên Apple M1 (một lượt cho màu, một lượt cho alpha). Server upscale sẵn ngầm ngay khi tách nền xong và lưu cache (`<id>_x4v2.png`), nên bấm tải gần như có file ngay. Mẫu nào chưa xong hiện `⏳ đang upscale 4×…`.

### Giữ nét mảnh khi tách nền

- **Điểm không lẫn màu key** (nét mảnh, viền xám / tím nhạt…) luôn đục 100%, nên nét không mờ đi hay đứt quãng.
- **Điểm có lẫn màu key**, dù ở mép hay bên trong, nhận độ đục đúng bằng phần màu Design trong nó. Khe hở nơi áo lộ qua (nét vẽ sáng trên áo tối, hoạ tiết sờn) vẫn là khe hở, **không bao giờ bị tô thành nét tối** không có trong Design gốc. Điểm không phải pha trộn chính xác lấy màu Design sạch gần nhất, nên hết chấm hồng / cam bẩn ở mép.
- **Khung / nét đôi rỗng:** rãnh hẹp màu key bị ChatGPT tô tối (ví dụ lòng của khung viền đôi) nằm kín giữa hai nét được coi là nền, nên khung vẫn rỗng như bản in. Chỉ áp dụng khi nền key là magenta.
- **Lỗ kim:** đốm trong suốt ≤ 3 px nằm gọn trong vùng đục được lấp bằng màu xung quanh. Khe hở thật và hoạ tiết sờn lớn hơn vẫn giữ nguyên.
- **Làm mượt cạnh (hậu kỳ, chỉ cho nền trắng và AI):** chỉ làm mềm đường viền, không bao giờ đẩy một điểm qua mốc 50%. Điểm thuộc nét không thể biến mất (nét không đứt), khe hẹp không bị lấp.
- **Làm sạch viền theo màu nền (hậu kỳ cho nền chroma).** Server biết chính xác màu nền key mà ChatGPT đã vẽ, nên viền được làm sạch theo màu đó (`edgeMode: key_unmatte` trong `cutout.final`):
  1. **Lọc bụi nền:** bỏ các điểm mờ (độ đục < 50%) ngả sang màu đối của key (ví dụ đốm xanh lá trên nền hồng) và nằm cách nét thật quá 1,5 px. Bỏ cả các "đảo" mờ lẻ loi ≤ 12 px. Chấm nhỏ nhưng đục (chi tiết thật) luôn được giữ.
  2. **Khử pha trộn (unmatte):** mỗi điểm rìa bán trong suốt là trộn giữa màu Design và màu key. Hệ thống tìm trong bán kính 3 px màu Design đục nằm đúng trên đường trộn đó và trả về màu ấy. Không tạo màu mới: bộ lọc "max" cũ từng sinh đốm vàng quanh nét đen. Không giữ ánh hồng/xanh của key. Điểm không khớp màu nào, như viền khử răng cưa thật của nét đen, được giữ nguyên.
  3. **Không đổi độ đục:** độ đục (alpha) của Design giữ đúng như lúc tách, nên chuyển tiếp mềm liên tục, không bật/tắt thành chấm. Nét mảnh 1–2 px không bị mờ, và lỗ trong chữ (O A B D P R Q 0 4 6 8 9) vẫn rỗng.
  4. **Loang màu ẩn:** điểm trong suốt hoàn toàn mang màu Design gần nhất thay vì màu key, nên khi phóng 4× hoặc fit khổ in, màu key không "rỉ" ngược vào viền.

  Nền trắng và chế độ AI vẫn dùng đường cũ (defringe + làm mượt cạnh).
- **Prompt ChatGPT** yêu cầu thêm: giữ đúng kiểu và màu của nét, khung, hoa văn (không vẽ nét xám thành dải kem viền đen, không thêm viền sticker); khung đôi giữ rỗng; mảng màu phẳng sạch, không thêm lớp sần hay đốm; chừa lề khoảng 5% quanh Design. Gemini QA trừ điểm đúng các lỗi này (tiêu chí 5).
- Mẫu đã tách trước bản cập nhật này: bấm **Tách nền lại cả lô** để áp dụng (Gemini QA sẽ chấm lại).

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
