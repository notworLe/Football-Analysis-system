---
title: Kịch bản Thuyết trình 15 Phút — Football Player & Ball Detection (v4)
course: Học phần Học sâu (Deep Learning) — UTH
instructor: Ph.D. Nguyễn Thị Khánh Tiên
team: Nhóm 8
duration: "15:00 (21 slide chính + Q&A + 7 Backup Slides)"
deck_files: "SLIDES.html · SLIDES.pdf (modeling/docs/slide/v4/)"
---

# KỊCH BẢN THUYẾT TRÌNH 15 PHÚT — NHÓM 8 (V4)

> **Hướng dẫn sử dụng nhanh khi trình chiếu:**
> - Mở `SLIDES.html` bằng Chrome/Edge → nhấn **`F`** (toàn màn hình), **`← / →`** (chuyển slide), **`N`** (bật/tắt lời thoại gọn), **`B`** (nhảy thẳng sang Backup B1 khi phản biện). Hoặc trình chiếu trực tiếp `SLIDES.pdf` (`Ctrl + L`).
> - **Tốc độ nói chuẩn:** ~135–150 từ/phút (~100–115 từ cho slide 0:45). Toàn bộ 21 slide khớp **14:30–15:00**.
> - **Gợi ý chia người (nếu thuyết trình nhóm):**
>   - *Nếu 2 người:* **Người 1** nói Mở đầu + Business + EDA + Experiment + Monitor (Slide 1–12, `8:05`); **Người 2** nói Validation + Evaluation + Error + Kết luận (Slide 13–21, `6:55`).
>   - *Nếu 3 người:* **Người 1** (Slide 1–7, `4:25`); **Người 2** (Slide 8–15, `6:05`); **Người 3** (Slide 16–21, `4:30`).

---

## Bảng phân bổ thời gian (Tổng `15:00`)

| Giai đoạn | Slides | Thời lượng | Mốc đồng hồ |
|---|---:|---:|---:|
| Mở đầu | 01–02 | `0:40` | `00:00 → 00:40` |
| ① Business | 03–04 | `1:35` | `00:40 → 02:15` |
| ② EDA (`[Train]`) | 05–07 | `2:10` | `02:15 → 04:25` |
| ③ Experiment Design (`[R0–R4]`) | 08–10 | `2:05` | `04:25 → 06:30` |
| ④ Training Monitor (`[Train + Val]`) | 11–12 | `1:35` | `06:30 → 08:05` |
| ⑤ Validation — Selection & Ablation (`[Val]`) | 13–15 | `2:25` | `08:05 → 10:30` |
| ⑥ Evaluation — Held-Out Test (`[Test]`) | 16–17 | `1:40` | `10:30 → 12:10` |
| ⑦ Error Analysis (`[Val + Train]`) | 18–20 | `2:10` | `12:10 → 14:20` |
| Kết luận | 21 | `0:40` | `14:20 → 15:00` |

---

## MỞ ĐẦU (`00:00 → 00:40`)

### Slide 01 — Trang bìa (`0:15` · `00:00–00:15`)
- **Lời nói:**
  > "Em xin chào cô và các bạn. Em đại diện Nhóm 8 trình bày báo cáo đồ án Học sâu: **Xây dựng hệ thống phân tích trận bóng đá từ video truyền hình**, trọng tâm là mô hình **Object Detection** phát hiện cầu thủ và quả bóng trên bộ dữ liệu `SoccerNet_v3_H250`."
- **Chỉ tay:** Chuyển nhanh sang Slide 02 sau khi giới thiệu tên đề tài và nhóm.

### Slide 02 — Tổng quan ML Pipeline (`0:25` · `00:15–00:40`)
- **Lời nói:**
  > "Bài báo cáo đi qua đúng **7 giai đoạn** của một ML pipeline có kiểm soát: từ Business, EDA, Experiment Design, Training Monitor, Validation, qua cổng khóa 🔒 sang Evaluation trên Held-Out Test, và cuối cùng là Error Analysis.
  > Nhóm giữ đúng 3 kỷ luật xuyên suốt: **khóa toàn bộ luật chọn ở bước 3 trước khi train**, **chỉ đóng băng đúng 1 cấu hình trên Validation rồi mới chấm Test**, và **toàn bộ chẩn đoán lỗi chỉ đọc trên Train và Val** để không làm rò rỉ tập Test. Ở chân mỗi slide, nhóm luôn gắn nhãn tập dữ liệu và mã luật của từng quyết định."
- **Chỉ tay:** Chỉ vào biểu tượng **🔒 FREEZE 1 CONFIG** giữa bước 5 và bước 6, rồi chỉ xuống thanh chân slide (`→ Decision` + nhãn `[Split]`).

---

## ① BUSINESS (`00:40 → 02:15`)

### Slide 03 — Bài toán nghiệp vụ (`0:45` · `00:40–01:25`) · `[Domain Context]` · `[P0]`
- **Lời nói:**
  > "Bắt đầu từ bài toán nghiệp vụ. Sau mỗi vòng đấu, huấn luyện viên và chuyên viên phân tích phải bóc băng hình để rút kinh nghiệm chiến thuật. Trong quy trình hiện tại, bước tốn công nhất là **cắt clip và gắn thẻ thủ công**, mất nhiều giờ cho mỗi trận đấu và lặp lại hàng tuần.
  > Các phần mềm thương mại như Hudl, Catapult hay Veo thì chi phí quá cao với nhiều đội bóng và không trả ra tọa độ mở. Vì vậy, muốn tự động hóa bất kỳ chỉ số chiến thuật nào, trước hết hệ thống phải trả lời được câu hỏi cốt lõi: **ai và quả bóng đang ở đâu trong từng khung hình**.
  > Khó khăn lớn nhất nằm ở các ngoại lệ thực tế: quả bóng rất nhỏ, bay nhanh bị motion blur, thường bị cầu thủ che khuất, cùng góc máy live/replay và độ phân giải 720p/1080p thay đổi liên tục. Do đó, quyết định `[P0]` là tự động hóa bước nền tảng bằng **2D Object Detection** cho 2 lớp `person` và `ball`."
- **Chỉ tay:** Chỉ ô đỏ `2. Cắt & Tag thủ công ❌` rồi chỉ xuống câu hỏi cốt lõi ở thanh đen phía dưới.

### Slide 04 — Định nghĩa bài toán & Success Criteria (`0:50` · `01:25–02:15`) · `[Spec — Pre-experiment]` · `[P0]`
- **Lời nói:**
  > "Một hệ thống phân tích bóng đá hoàn chỉnh gồm 5 bài toán nối tiếp từ Detection đến Analytics. Vì dữ liệu chuẩn là ảnh tĩnh rời, không có Track ID hay điểm mốc sân, nhóm chốt phạm vi rõ ràng: **hoàn thiện sâu Task 1 (Object Detection)** làm mục tiêu bắt buộc và dựng **prototype cơ học cho Task 2 (Tracking)**.
  > Đầu vào là ảnh RGB `720p/1080p` xử lý offline sau trận; đầu ra là tập bounding box cho `ball` và `person`, trong đó **`ball` là lớp quyết định**. Nhóm tuân thủ 2 ràng buộc: chỉ dùng trọng số tiền huấn luyện tổng quát công khai và đảm bảo khả thi trên GPU `8 GB VRAM`.
  > Để nghiệm thu khách quan, nhóm chốt trước **4 Success Criteria**: (1) vượt rõ rệt Baseline zero-shot `E0` trên cả Val và Test; (2) giữ tỷ lệ báo nhầm trên ảnh không bóng `0-ball FP/img ≤ 0.25`; (3) cạnh tranh hoặc vượt mốc mạnh nhất `YOLOv8n @1200` của bài báo gốc trên Test; và (4) tập Test không tham gia chọn cấu hình — trong đó nhóm công khai minh bạch 1 lần chấm sớm exploratory tại `Ep 28`. Nhóm sẽ đối chiếu lại đủ 4 tiêu chí này ở Slide 17."
- **Chỉ tay:** Chỉ ô xanh `TASK 1 · BẮT BUỘC` rồi lướt qua 4 tiêu chí ①–④ bên phải.

---

## ② EDA (`02:15 → 04:25`)

### Slide 05 — Kiểm toán dữ liệu & Kỷ luật chia tập (`0:40` · `02:15–02:55`) · `[Audit Metadata: 3 tập | Clean: Train]` · `[R4]`
- **Lời nói:**
  > "Bước vào giai đoạn dữ liệu với bộ `SoccerNet_v3_H250` gồm **19,786 ảnh** từ **399 trận đấu** và gần 290,000 hộp bao.
  > Nhóm chạy kiểm toán tự động trên metadata cả 3 tập: kết quả rất sạch — **0 ảnh hỏng, 0 lỗi định dạng nhãn, và 0 rò rỉ trận đấu hay ảnh trùng chéo tập** vì dữ liệu đã chia hoàn toàn theo trận (`290 / 55 / 54`).
  > Phát hiện duy nhất là 10 ảnh trùng nội dung nội bộ ở tập Train; nhóm loại 10 bản sao này và **giữ nguyên hoàn toàn tập Val (2,726) và Test (2,692)** để bảo toàn đối chiếu công bằng với bài báo gốc. Đồng thời nhóm **giữ lại 3,187 ảnh không bóng trên Train (22.2%)** làm negative sample dạy mô hình chống báo nhầm.
  > Đặc biệt, từ slide sau, mọi thống kê về kích thước hay chồng lấn để sinh giả thuyết mô hình chỉ tính **thuần trên tập Train**."
- **Chỉ tay:** Chỉ hai ô `0` màu xanh và thanh chia tỷ trọng `14,358 / 2,726 / 2,692`.

### Slide 06 — EDA Insight #1: Ball cực nhỏ dưới Letterbox (`0:50` · `02:55–03:45`) · `[Train — 11,189 balls]` · `[R0]`
- **Lời nói:**
  > "Đây là phát hiện quan trọng nhất của EDA, tính thuần trên **11,189 quả bóng của tập Train**. Thứ nhất, tỷ lệ `person : ball` là `17.8 : 1`, nhưng quan trọng hơn là chênh lệch kích thước: quả bóng có kích thước trung vị chỉ **16.5 pixel**.
  > Nhóm mô phỏng phép co giãn giữ tỷ lệ Letterbox về đầu vào mạng và đối chiếu với bước lưới nông nhất của detector là **stride P3 bằng 8 pixel**. Như biểu đồ bên trái cho thấy: ở đầu vào chuẩn `@640`, có tới **60.2% quả bóng bị nén nhỏ hơn 8 pixel** — tức nhỏ hơn cả một ô lưới đặc trưng, khiến đặc trưng bóng dễ hòa lẫn vào cỏ hoặc giày cầu thủ.
  > Khi nâng đầu vào lên **`@1280`**, tỷ lệ này giảm mạnh **24 lần xuống chỉ còn 2.5%**, còn trung vị kích thước bóng tăng gấp đôi từ `7.3 px` lên `14.5 px`. Từ bằng chứng định lượng trên Train này, nhóm đặt **nâng độ phân giải `640 → 1280` (`E2`)** làm giả thuyết thực nghiệm ưu tiên số 1."
- **Chỉ tay:** Chỉ cột đỏ `60.2%` sang cột xanh `2.5%`, rồi chỉ đường nét đứt `8 px` ở biểu đồ phân bố bên phải.
- **Nếu giảng viên hỏi cắt ngang:** *"Báo cáo chữ ghi 59.5% sao slide ghi 60.2%?"* → *"Dạ 59.5% trong báo cáo là gộp cả 3 tập, còn trên slide nhóm tách riêng thuần tập Train (11,189 bóng) để giữ cách ly tập Test tuyệt đối ngay từ EDA — kết luận giảm 24 lần hoàn toàn giống nhau ạ."*

### Slide 07 — EDA Insight #2: Chồng lấn & Lệch giải đấu (`0:40` · `03:45–04:25`) · `[Train — 14,358 ảnh]` · `[R0, R4]`
- **Lời nói:**
  > "Phát hiện thứ hai cũng tính thuần trên tập Train: biểu đồ bên trái đo mức chồng lấn bóng–người theo chỉ số **IoA** trên diện tích quả bóng. Có tới **46.7% quả bóng chạm vào khung cầu thủ**, trong đó **30.8% chồng lấn từ một nửa diện tích trở lên (`IoA ≥ 0.5`)** và 15.6% nằm gần trọn bên trong khung người.
  > Ngoài ra, `39.8%` khung hình là góc quay replay và tỷ lệ khung hình bóng kéo dài tới `3.43` do motion blur. Bên phải, cơ cấu 6 giải đấu trên Train cũng không đồng đều — riêng Bundesliga chỉ chiếm `5.8%` so với gần `24%` của EPL và UCL.
  > Quyết định rút ra từ đây rất rõ: hậu xử lý và WBF bắt buộc **tách riêng từng lớp** để không trộn nhãn bóng với người, đồng thời nhóm định nghĩa sẵn **7 trục lát cắt lỗi** trên Val và đưa **League Shift Audit** vào bước đánh giá cuối."
- **Chỉ tay:** Chỉ ngoặc đỏ `IoA ≥ 0.5: 30.8%` bên trái và thanh đỏ `Bundesliga 5.8%` bên phải.

---

## ③ EXPERIMENT DESIGN (`04:25 → 06:30`)

### Slide 08 — Kiến trúc mô hình YOLO26n (`0:30` · `04:25–04:55`) · `[Architecture Spec]` · `[R0]`
- **Lời nói:**
  > "Bước sang giai đoạn Thiết kế thí nghiệm. Nhóm chọn kiến trúc **`YOLO26n`** bản nano chỉ **2.39 triệu tham số** sau hợp nhất tầng (`5.4 GFLOPs`), nhẹ hơn 20.5% so với `YOLOv8n` của bài báo gốc nên huấn luyện khả thi ở `1280` trên GPU `8 GB`.
  > Trọng số được tiền huấn luyện tổng quát trên `Objects365 + COCO` và fine-tune toàn mạng. Kiến trúc này có 3 cơ chế khớp trực tiếp với bài toán: **Head End-to-End NMS-free** (giảm phụ thuộc ngưỡng NMS khi cảnh đông cầu thủ), **STAL** (tạm nới sàn hộp chuẩn nhỏ khi chọn ứng viên dương), và bộ tối ưu **`MuSGD`** cố định tường minh kèm **Nominal Batch Size bằng 64** để giữ bước cập nhật đồng nhất giữa `640` và `1280`."
- **Chỉ tay:** Lướt nhanh 3 khối `Backbone → Neck → NMS-Free Head` rồi chỉ 3 thẻ cơ chế bên dưới.

### Slide 09 — Giao thức, Thước đo & Bộ luật chọn `[R0–R4]` (`0:55` · `04:55–05:50`) · `[Protocol Spec — Pre-train]` · `[R1–R4]`
- **Lời nói:**
  > "Slide này là khung kỷ luật cốt lõi của toàn bộ thí nghiệm — **toàn bộ thước đo và 5 luật chọn bên phải đều đã được lập trình cố định trong `evaluate.py` trước khi nhóm chạy train E1 và E2**.
  > Về thước đo, vì bóng chỉ cỡ 16 pixel nên như hình minh họa ở góc dưới trái, lệch chỉ 3.6 pixel là IoU tụt dưới 0.5 nhưng tâm vẫn rất sát để tracking. Vì vậy nhóm đo tách từng lớp: `AP@0.5` và `COCO mAP` kiểm tra độ khít hộp, `AP11` để so cùng định nghĩa với bài gốc, **`Center Recall / F1 (r = 5 px)`** đo đúng nhu cầu tracking, và **`0-Ball FP/img`** chặn ảo giác bóng.
  > Nhìn sang bảng 5 luật bên phải: `R0` đổi 1 biến mỗi vòng và dừng khi Val bão hòa; `R1` xếp hạng checkpoint bằng công thức **`BallRank`** có trọng số ưu tiên Recall/AP của bóng, trừ điểm báo nhầm và ràng buộc `Person AP@0.5 ≥ 0.80`; `R2` dùng lại đúng `BallRank` cho 8 chiến lược suy luận; `R3` chọn ngưỡng `conf_ball` tối đa hóa F1 trong ràng buộc `FP/img ≤ 0.25`; và `R4` yêu cầu khóa trọn 1 cấu hình trên Val rồi mới chấm Test."
- **Chỉ tay:** Chỉ hình nhỏ `IoU vs Center Distance` ở góc dưới trái, rồi chỉ dọc từ `R0` xuống `R4` ở khung bên phải.

### Slide 10 — Ma trận thí nghiệm: 1 biến / vòng (`0:40` · `05:50–06:30`) · `[Design Spec + 1.5% Smoke Probe]` · `[R0]`
- **Lời nói:**
  > "Áp dụng luật `R0`, chuỗi thí nghiệm chính bên trái chỉ đổi đúng 1 yếu tố mỗi vòng, cố định seed 42, 80 epoch, MuSGD và batch hiệu dụng 64: `E0` lập mốc đáy zero-shot ở `640`, `E1` thêm fine-tune ở `640`, `E2` nâng độ phân giải lên `1280`, rồi tối ưu suy luận không cần train lại. Mọi cấu hình đều qua smoke test 1.5% dữ liệu với 0 tràn bộ nhớ.
  > Quan trọng không kém là 3 nhánh chủ động bỏ ở cột phải, quyết định theo lý do *a priori* trước khi có kết quả Val: bỏ **Head P2** vì tăng `+61% GFLOPs` trong khi ở `1280` bóng `< 8 px` trên Train chỉ còn `2.5%`; bỏ **`YOLO26s`** vì gấp 4 lần tham số trên GPU 8 GB; và bỏ **Auto HPO** vì một vòng 80 epoch ở `1280` tốn `~8.6 giờ`, vượt ngân sách đồ án."
- **Chỉ tay:** Chỉ 4 dòng cột trái (`E0 → E1 → E2 → Inf Opt`) rồi sang 3 mục gạch bỏ cột phải.

---

## ④ TRAINING MONITOR (`06:30 → 08:05`)

### Slide 11 — Vòng 0 (`E0`) → Vòng 1 (`E1 @640`, 80 ep) (`0:45` · `06:30–07:15`) · `[Train + Val]` · `[R0]`
- **Lời nói:**
  > "Bước vào giai đoạn Training Monitor. Ở vòng 0, Baseline zero-shot `E0` chỉ đạt `0.1843` Ball AP@0.5 và sập xuống `3.2%` Recall ở nhóm bóng chồng lấn nặng.
  > Sang vòng 1, fine-tune trọn 80 epoch ở `640` trong `3.46 giờ` giúp Ball AP@0.5 tăng **2.6 lần** lên `0.4816`. Tuy nhiên, nhìn vào cả hai biểu đồ: từ **Epoch 55 đến 80**, đường Ball AP@0.5 đi ngang phẳng quanh `0.48` và Val Box Loss đứng yên ở `~1.021`, kể cả sau khi tắt Mosaic ở Epoch 71 — đường PR curve cũng chạm trần Recall khoảng `0.65`.
  > Điều này cho thấy `E1` không bị overfit mà đã **chạm trần độ phân giải ở `640`**. Theo luật `R0`, nhóm dừng nhánh `640` và chuyển sang vòng 2 ở `1280`."
- **Chỉ tay:** Chỉ vùng tô vàng `Bão hòa phẳng Ep 55–80` ở biểu đồ trái và đường `Val box_loss` nằm ngang ở biểu đồ phải.

### Slide 12 — Động học 80 Epoch của `E2 (@1280)` (`0:50` · `07:15–08:05`) · `[Train + Val]` · `[R0]`
- **Lời nói:**
  > "Ở vòng 2 (`E2 @1280`), chỉ đổi đúng 1 biến độ phân giải, kết quả khớp rất mạnh với dự báo EDA: nhìn biểu đồ bên trái, **ngay sau đúng Epoch 1**, `E2` đã đạt `Ball AP@0.5 = 0.4804` — **ngang bằng toàn bộ 80 epoch của `E1`**.
  > Phóng to từ Epoch 40 đến 80 ở biểu đồ bên phải cho thấy 3 pha rõ ràng: pha 1 hội tụ mượt và `Val Box Loss` chạm đáy toàn cục ở **Epoch 45 (`0.9392`)**; pha 2 từ **Epoch 50 đến 65** mô hình đi ngang bão hòa ổn định; và pha 3 từ **Epoch 71 đến 80**, sau khi tắt Mosaic thì Train Loss rơi mạnh do ảnh train dễ hơn, nhưng đồng thời `Val Box Loss` nhích tăng nhẹ từ `0.9419` lên `0.9442`.
  > Theo luật `R0`, 80 epoch đã khai thác hết dư địa hội tụ — nhóm dừng train, không kéo dài thêm, và đưa các checkpoint vùng hội tụ sang bước tuyển chọn trên Validation."
- **Chỉ tay:** Chỉ chấm tròn xanh tại `Ep 1` bên trái, rồi chỉ 3 vùng `Đáy Ep 45` → `Mốc 50 (Ep 51)` → vùng đỏ `Tắt Mosaic, Val ↑ nhẹ` bên phải.

---

## ⑤ VALIDATION — MODEL SELECTION & ABLATION (`08:05 → 10:30`)

### Slide 13 — Validation (1/3): Chọn Checkpoint theo `BallRank` (`0:45` · `08:05–08:50`) · `[Val — 2,726 ảnh]` · `[R1]`
- **Lời nói:**
  > "Sang giai đoạn Validation với 3 bước rõ ràng: chọn Checkpoint, chọn Strategy + Threshold, rồi mới chạy Ablation để đóng băng.
  > Bước 1: áp dụng đúng công thức `BallRank [R1]` trên 6 ứng viên vùng hội tụ từ Ep 51 đến Ep 80. Nhóm trình bày thẳng một điểm rất đáng chú ý: **Mốc 50 (Epoch 51)** có `Ball AP@0.5` (`0.6430`) **thấp nhất trong cả 6 ứng viên**, nhưng lại đứng **hạng #1 `BallRank` (`0.63000`)** vì đạt **Center F1 cao nhất (`0.7989`)**, **Precision cao nhất (`86.11%`)** và **tỷ lệ báo nhầm trên ảnh không bóng thấp nhất (`0.1756`)**.
  > Hậu kiểm thống kê bên phải cũng chỉ rõ: trên `2,205` quả bóng Val, sai số chuẩn vào khoảng `±0.9%` Recall, nên chênh lệch `0.0035` giữa 6 mốc thực chất nằm trong cùng vùng nhiễu lấy mẫu. Vì vậy, khóa **Mốc 50 (Ep 51)** theo đúng luật định trước giúp tránh chọn theo cảm tính."
- **Chỉ tay:** Chỉ dòng xanh `Mốc 50 (Epoch 51)` (chỉ rõ ô `0.6430 thấp nhất` và ô `0.1756`) rồi chỉ thẻ vàng `Hậu kiểm thống kê`.

### Slide 14 — Validation (2/3): Chọn Strategy & Threshold (`0:55` · `08:50–09:45`) · `[Val — 2,726 ảnh]` · `[R2, R3]`
- **Lời nói:**
  > "Bước 2 trên checkpoint Mốc 50: nhóm thử 8 chiến lược tối ưu suy luận không cần huấn luyện lại và xếp hạng bằng đúng `BallRank [R2]` ở biểu đồ bên trái.
  > Một phát hiện rất đáng giá là **TTA mặc định đứng bét và làm tụt điểm (`−0.45%` AP)** — lý do là nó thu nhỏ ảnh về tỷ lệ `0.83×` và `0.67×`, đẩy ngược quả bóng nhỏ xuống dưới `8 px`. Ngược lại, **3-View WBF TTA** (`1280` gốc + lật ngang + phóng `1536`, hợp nhất WBF tách riêng từng lớp) đứng **hạng #1 (`0.6546`)**, kéo tăng đồng đều cả `720p` lẫn `1080p` với độ trễ offline `92.9 ms/ảnh`. *(Nếu cô cần hỏi về phương án đơn lượt tốc độ cao `24–30 FPS`, nhóm đặt chi tiết ở Backup B2.)*
  > Bước 3 bên phải: quét ngưỡng tin cậy bóng theo luật `[R3]` trên cấu hình #1. Vùng tô xanh là miền thỏa ràng buộc `0-ball FP/img ≤ 0.25`; trong miền này, `Center F1` đạt đỉnh **`0.8184`** tại **`conf_ball = 0.20`** với `FP/img = 0.1985`."
- **Chỉ tay:** Chỉ thanh đỏ `Default TTA` và thanh xanh `3-View WBF TTA` bên trái, rồi chỉ chấm tròn `Chốt thr = 0.20` nằm ngay trong vùng xanh bên phải.

### Slide 15 — Validation (3/3): Fixed-Threshold Ablation → 🔒 Freeze (`0:45` · `09:45–10:30`) · `[Val — cùng thr = 0.20]` · `[R4]`
- **Lời nói:**
  > "Sau khi đã chọn xong, bảng Ablation này đo đóng góp ròng của từng bước trên Validation. Để so sánh công bằng cả Recall lẫn `0-ball FP/img` mà không bị trộn ngưỡng, **cả 4 dòng đều được đo ở cùng một ngưỡng khóa `0.20`**.
  > Kết quả tách bạch rất rõ: đóng góp lớn nhất đến từ **Fine-tune (`+0.297` AP, `+35.8 pts` Recall)**, kế đến là **nâng độ phân giải `1280` (`+0.163` AP, `+17.0 pts` Recall)**, và cuối cùng **3-View WBF TTA** cộng thêm `+0.030` AP và `+1.9 pts` Recall. Đặc biệt, khi cố định cùng ngưỡng `0.20`, nâng lên `1280` làm `FP/img` nhích lên `0.2176`, nhưng **3-View WBF kéo giảm `FP/img` xuống còn `0.1985`** nhờ hạ điểm các báo nhầm chỉ xuất hiện ở 1 góc nhìn.
  > Kết thúc bước Validation theo luật `[R4]`: nhóm **🔒 đóng băng đúng 1 cấu hình duy nhất** — `E2 Mốc 50 + 3-View WBF TTA + conf_ball = 0.20` — trước khi mở tập Held-Out Test."
- **Chỉ tay:** Chỉ cột `0-Ball FP/img` từ `0.2176` xuống `0.1985`, rồi chỉ thẳng vào thanh đen **`🔒 FREEZE 1 CONFIG`** ở đáy slide.

---

## ⑥ EVALUATION — HELD-OUT TEST (`10:30 → 12:10`)

### Slide 16 — Held-Out Test vs Baseline `E0` & Paper gốc (`0:55` · `10:30–11:25`) · `[Test — Frozen Config thr = 0.20]` · `[R4, P0]`
- **Lời nói:**
  > "Mở tập **Held-Out Test (`2,692` ảnh, `54` trận độc lập)** với đúng cấu hình và ngưỡng `0.20` đã khóa — kết quả giữ nguyên vẹn, không quay lại chỉnh ngưỡng. Để kiểm tra trực tiếp tiêu chí ① trên cùng tập Test, nhóm chấm thêm mốc tham chiếu `E0` sau khi đã khóa (việc này không ảnh hưởng lựa chọn).
  > Trên cùng tập Test: mô hình chốt đạt **`Ball AP@0.5 = 0.6660`** (gấp `4.1 lần` E0), **`Ball AP11 = 0.6576`** (`+0.122` so với `0.5361` của `YOLOv8n @1200`), **`Ball COCO mAP = 0.3091`** (`+0.073`), **`Center Recall r=5px = 78.27%`** (`+7.6 pts`, `F1 = 81.50%`), `0-ball FP/img = 0.1884`, và **`Person COCO mAP = 0.7254`**. Riêng **`Person AP11 = 0.9058` là hòa chứ không vượt** — đây là trần bão hòa toán học `10/11` của thước đo 11-point AP (`Person AP@0.5` thực tế đạt `0.9728`).
  > Nhóm ghi chú minh bạch về độ công bằng: bản chốt dùng 3 lượt suy luận offline (`~93 ms`), pretrain `Objects365 + COCO` và khác GPU đo với bài gốc; đối chiếu 1 lượt được công khai ở Backup B7."
- **Chỉ tay:** Chỉ cột xanh `Ours (Frozen)` đối chiếu với cột `E0` và `YOLOv8n @1200`, rồi chỉ dòng ghi chú màu vàng bên dưới.

### Slide 17 — Độ tổng quát & Nghiệm thu 4 Tiêu chí (`0:45` · `11:25–12:10`) · `[Val vs Test — cùng metric, thr = 0.20]` · `[P0]`
- **Lời nói:**
  > "Để kiểm chứng mô hình có overfit Validation hay không, bảng bên trái đối chiếu **cùng đúng 1 metric ở cùng ngưỡng `0.20`** giữa Val và Test: `Ball AP@0.5` chỉ lệch **`−0.0082`** (`0.6742 → 0.6660`), `Ball AP11` lệch `−0.0047`, trong khi Recall còn tăng nhẹ `+0.49 điểm %` và `0-ball FP/img` giảm xuống `0.1884`.
  > Biểu đồ bên phải kiểm tra độ lệch giải đấu trên Test: dù tỷ trọng Bundesliga trên Test tăng gấp đôi so với Train (`5.8% → 11.9%`), cả 5 giải cỡ mẫu lớn đều giữ `Ball AP@0.5` ổn định trong dải hẹp **`0.636–0.706`** (Ligue 1 chỉ có 1 trận 46 ảnh nên tách riêng ở Backup B4).
  > Đối chiếu lại **4 Success Criteria** đặt ra ở Slide 4: cả 4 tiêu chí ①–④ đều đạt — mô hình tổng quát hóa tốt."
- **Chỉ tay:** Chỉ cột `Δ (Test − Val)` bên trái, 4 dấu tick xanh bên dưới, rồi chỉ dải xanh `0.636–0.706` bên phải.

---

## ⑦ ERROR ANALYSIS (`12:10 → 14:20`)

### Slide 18 — Phân tích 7 lát cắt lỗi (`0:45` · `12:10–12:55`) · `[Val — 2,726 ảnh, thr = 0.20]` · `[R4]`
- **Lời nói:**
  > "Sang giai đoạn cuối là Error Analysis. Tuân thủ luật `[R4]`, toàn bộ phân tích lỗi ở Slide 18–19 chỉ đọc trên **Validation và Train**, tuyệt đối không dùng Test để dẫn hướng cải tiến vòng sau.
  > Biểu đồ bên trái cho thấy bước nhảy Recall từ `E0` lên mô hình chốt trên các lát cắt khó nhất của Validation: ảnh `1080p` tăng từ `20.4%` lên `75.0%`; riêng nhóm **bóng chồng lấn nặng (`IoA ≥ 0.5`)** tăng hơn **20 lần** từ `3.2%` lên `64.7%`.
  > Tuy nhiên, biểu đồ cột bên phải chỉ ra nút thắt còn lại: nhóm chồng lấn nặng vẫn chiếm tới **51.8% tổng số bóng bỏ sót (`254 / 490` FN)**. Điều này cho thấy phát hiện trên từng ảnh đơn lẻ đã tiệm cận giới hạn vật lý ở các pha tranh chấp bị che khuất."
- **Chỉ tay:** Chỉ thanh đỏ dưới cùng `64.7% (×20.2)` bên trái rồi chỉ cột đỏ cao nhất `51.8% (254)` bên phải.

### Slide 19 — Error Gallery & Kiểm toán nhãn Train (`0:45` · `12:55–13:40`) · `[Gallery: Val | Audit: Train]` · `[R4]`
- **Lời nói:**
  > "Soi trực quan các ca lỗi phóng to 4× trên Validation ở bên trái giúp phân rạch ròi **4 nguyên nhân gốc**: (1) bóng chồng lấn nặng chiếm `51.8%` FN; (2) báo nhầm thật trên sân chủ yếu là vật trắng tròn sát cỏ như **găng tay thủ môn** hay bàn tay mờ; (3) trên bóng cận cảnh rất lớn, mô hình bắt khít khung nhưng tiêu chí tâm cứng `r = 5 px` đánh trượt khi lệch 6–8 px — khi nới `r = 10 px` ngay trên Validation, Recall tăng từ `77.8%` lên `80.7%`; và (4) một số khung bị nhiễu nhãn GT gốc bỏ sót bóng thật.
  > Để kiểm tra xem tập Train có lỗi nhãn hệ thống không, nhóm quét mâu thuẫn độ tin cậy `> 0.60` trên toàn bộ `14,358` ảnh Train: tìm thấy **`76` ca (`0.53%`)**. Nhóm diễn giải trung thực đây là **cận dưới** (không đọc thành 'sạch 99.5%'), đủ khẳng định không có lỗi nhãn quy mô lớn → chưa cần tốn chi phí relabel thủ công."
- **Chỉ tay:** Chỉ 4 ô ảnh phóng to 4× bên trái rồi chỉ hộp xanh `LABEL AUDIT [TRAIN]` ở góc dưới phải.

### Slide 20 — Error → Prototype Tracking & Kỷ luật vòng v2 (`0:40` · `13:40–14:20`) · `[Prototype | Quy tắc vòng v2]` · `[P0, R4]`
- **Lời nói:**
  > "Vì hơn một nửa FN còn lại là che khuất và nhiều FP là vật trắng chớp tắt 1 frame, hướng xử lý đúng là bổ sung ngữ cảnh chuỗi thời gian. Nhóm đã dựng **prototype tầng Tracking** gồm 3 khối: cổng không gian **Kalman** lọc báo nhầm 1 frame xa quỹ đạo, **nội suy Hermite ngắn hạn `1–5` frame** nối mượt đoạn bóng khuất thoáng qua, và **ByteTrack** giữ ổn định ID cầu thủ.
  > Nhóm báo cáo thẳng 2 giới hạn quan trọng ở phía dưới: thứ nhất, dữ liệu hiện tại là ảnh tĩnh rời nên prototype mới kiểm chứng cơ học, **chưa có chỉ số `MOTA / IDF1 / HOTA`**; thứ hai, theo đúng kỷ luật ML, vì tập `Test` hiện tại đã mở ở v1, mọi cải tiến vòng sau bắt buộc phải đánh giá trên một tập `Val/Test` độc lập mới như *SoccerNet-Tracking*."
- **Chỉ tay:** Chỉ 3 khối phía trên rồi nhấn mạnh hai hộp `GIỚI HẠN TRUNG THỰC` và `KỶ LUẬT CHO VÒNG PHÁT TRIỂN V2`.

---

## KẾT LUẬN (`14:20 → 15:00`)

### Slide 21 — Kết luận & Hướng phát triển (`0:40` · `14:20–15:00`) · `[Summary]` · `[P0]`
- **Lời nói:**
  > "Tóm lại, nhóm đã hoàn thành trọn vẹn **Task 1** với một pipeline ML chặt chẽ và minh bạch: EDA thuần Train dự báo đúng nút thắt độ phân giải, 5 luật chọn cố định trước khi train, đóng băng 1 cấu hình trên Val, đạt đủ **4/4 tiêu chí thành công trên Held-Out Test** (`Ball AP11 = 0.6576`, `Recall 5px = 78.27%`, `0-ball FP/img = 0.1884`), và chẩn đoán lỗi khép kín không rò rỉ Test.
  > Về hướng phát triển trên tập độc lập mới: bước 1 là đánh giá định lượng `MOTA / IDF1 / HOTA` cho Tracking trên *SoccerNet-Tracking*; bước 2 là thử nghiệm ngắn `E5` chống motion blur; và bước 3 nối sang phân đội, chiếu sân Homography 2D và thống kê chiến thuật.
  > Toàn bộ tinh thần của đồ án gói gọn trong một dòng: **EDA dự báo → Validation chọn → Test xác nhận → Error dẫn hướng**. Em cảm ơn cô và các bạn đã lắng nghe, mời cô đặt câu hỏi ạ."
- **Chỉ tay:** Đọc chậm dòng kết màu xanh ở đáy slide, chuyển sang **Slide 22 (Q&A)** và dừng đúng mốc `15:00`.

---

## BỘ 10 CÂU HỎI PHẢN BIỆN CHUYÊN SÂU & CÁCH TRẢ LỜI (20 GIÂY / CÂU)

| # | Câu hỏi giảng viên dễ hỏi | Cách trả lời ngắn gọn, chặt chẽ | Bật Backup |
|---|---|---|---|
| **1** | **Tập Test thực tế bị "nhìn" mấy lần? Có data leakage không?** | Đúng **2 lần**: lần 1 chấm sớm *exploratory* tại `Ep 28` trước khi quyết định resume 80 ep; lần 2 chấm cấu hình chốt sau khi freeze. Không có leakage chọn mô hình vì checkpoint chốt cuối là **`Mốc 50 (Ep 51)`** chọn thuần bằng `BallRank` trên `Val`, không phải `Ep 28`. | **`B7`** |
| **2** | **Chọn tuần tự `Checkpoint → Strategy → Threshold` có tối ưu toàn cục không?** | Dạ không hoàn toàn — đây là tìm kiếm tham lam theo tầng (*greedy sequential*). Nếu tìm lưới đầy đủ (`6 × 8 × 8 = 384` tổ hợp) trên 2,726 ảnh Val sẽ rất dễ *overfit Validation*. Chọn theo tầng với không gian nhỏ ổn định và ít rủi ro hơn. | Slide 13–15 |
| **3** | **Sao chọn `Mốc 50 (Ep 51)` khi `Ball AP@0.5` (0.6430) thấp nhất trong 6 ứng viên?** | Vì luật `BallRank [R1]` đã lập trình cố định từ trước khi train ưu tiên cân bằng Center Recall/Precision và phạt `0-ball FP/img` (`0.1756` thấp nhất). Hậu kiểm `SE ≈ ±0.9%` cho thấy cả 6 mốc chênh chỉ `0.0035` (cùng vùng nhiễu), nên tuân theo luật định trước tránh *cherry-picking*. | Slide 13 |
| **4** | **`0-ball FP/img` tăng hay giảm khi thêm `1280` và `3-View WBF`?** | Tùy theo ngưỡng so: **(i) Tại cùng `thr = 0.20`** (Slide 15), nâng `1280` làm FP tăng (`0.1794 → 0.2176`), nhưng **`3-View WBF` kéo giảm về `0.1985`** nhờ hạ điểm báo nhầm 1 góc nhìn; **(ii) Tại ngưỡng tối ưu riêng** (`0.25` ở E1/E2 vs `0.20` ở bản chốt), FP tăng nhẹ `0.1317 → 0.1775 → 0.1985` vẫn dưới trần `0.25`. Nếu siết lên `thr = 0.25`, bản chốt chỉ còn `0.1584` mà F1 chỉ giảm `0.0016`. | **`B3`** |
| **5** | **So với `YOLOv8n @1200` của bài gốc có công bằng 1–1 không?** | Dạ không hoàn toàn ở bản chốt vì chạy 3 lượt (`~93 ms`), đầu vào `1280` vs `1200`, pretrain `Objects365 + COCO` và khác GPU đo. Vì vậy nhóm không quy kết lợi ích cho riêng STAL hay MuSGD. Nếu xét đối chiếu gần hơn ở chế độ **1 lượt** (Backup B7, `E2 Ep 28`, ít hơn `20.5%` params), mô hình vẫn vượt bài gốc (`AP11 0.6301` vs `0.5361`). | **`B6` & `B7`** |
| **6** | **Tại sao `Person AP11 = 0.9058` giống hệt bài gốc đến 4 chữ số, có chép nhầm không?** | Dạ không phải chép nhầm. `AP11` lấy trung bình 11 mốc Recall `{0.0, 0.1, ..., 1.0}`. Khi lớp `person` có Recall cực đại khoảng `0.96–0.98 < 1.0`, mốc thứ 11 tại `r = 1.0` luôn bằng `0`, tạo ra **trần toán học `10/11 ≈ 0.9091`**. Cả hai mô hình đều chạm trần này (trong khi `Person AP@0.5` theo tích phân COCO của nhóm đạt `0.9728`). | Slide 16 |
| **7** | **Thống kê EDA (`16.5 px`, `60.2% < 8 px`) có chạm vào tập Test không?** | Dạ không. Trên slide 6–7, toàn bộ thống kê kích thước và chồng lấn được tính **thuần trên tập `Train` (`14,358` ảnh, `11,189` bóng)**. Phần Audit ở slide 5 chỉ kiểm tra toàn vẹn file và chống rò rỉ trên metadata 3 tập. | Slide 5–7 |
| **8** | **Tại sao không triển khai chế độ real-time luôn trong luồng chính?** | Để giữ nhất quán 1 cấu hình khóa xuyên suốt `Chọn → Freeze → Test` cho bài toán chính là phân tích video offline sau trận. Nếu triển khai gần thời gian thực, bảng Backup B2 có sẵn hồ sơ **Single-pass `1408 / 1536`** đạt `~24–30 FPS` riêng detector (giảm nhẹ `~1.1–1.5%` AP@0.5). | **`B2`** |
| **9** | **Tại sao TTA mặc định và SAHI 1080p lại thua `3-View WBF TTA`?** | TTA mặc định thu nhỏ ảnh `0.83×/0.67×` nên ép bóng nhỏ xuống dưới `8 px` làm tụt `-0.45%` AP. SAHI 1080p kéo rất tốt riêng nhóm `1080p` (`+5.04%` Recall) nhưng phát sinh báo nhầm rìa ô cắt, buộc nâng ngưỡng lên `0.30` khiến `720p` tụt điểm. `3-View WBF` kéo tăng đều cả `720p` lẫn `1080p`. | **`B2`** |
| **10** | **Tại sao `Ball COCO mAP` (`0.3091`) thấp hơn nhiều so với `Recall r=5px` (`78.27%`)?** | Chủ yếu do tính chất hình học: với bóng nhỏ `~16 px`, chỉ cần khung bao lệch `2–3 px` là IoU đã rớt dưới ngưỡng chặt `0.75–0.95` của COCO mAP, dù tâm vẫn rất chính xác (`≤ 5 px`). Nhiễu hộp vẽ rộng trên Train (`45` ca) chỉ là yếu tố phụ. | Slide 9 & 19 |
