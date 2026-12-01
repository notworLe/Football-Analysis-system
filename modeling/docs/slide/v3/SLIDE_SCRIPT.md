---
title: Kịch bản Thuyết trình 26 Slides theo Vòng đời ML Pipeline — Nhóm 8
course: "[012012710502] - Học sâu - CNS_CS1"
instructor: "Ph.D. Nguyễn Thị Khánh Tiên"
duration: "~10–12 phút (26 slides ngắn gọn, lướt nhịp nhanh ~20–35 giây/slide)"
source_of_truth: "modeling/docs/FINAL_WORD.md & modeling/docs/OUTLINE_REPORT.md & modeling/docs/REPORT.docx"
---

# KỊCH BẢN THUYẾT TRÌNH 26 SLIDES (THEO VÒNG ĐỜI ML PIPELINE)

> **Cấu trúc chuẩn ML Pipeline (bám sát `REPORT.docx` & `OUTLINE_REPORT.md`):**
> **Business (Chương 1)** → **Dữ liệu & EDA (Chương 3)** → **ML Pipeline (Chương 2 & 4)** → **Kết quả & Phân tích lỗi (Chương 5)** → **Kết luận & Demo (Chương 6)**.
> - **Lời nói:** Ngắn gọn, dễ nhớ, đúng trọng tâm ML (không sa đà chi tiết kỹ thuật Windows/RAM/callback).
> - **Mục `W/W/W/W/H`:** Gợi ý trả lời nhanh ngay trên tay khi giảng viên đặt câu hỏi phản biện.

---

## PHẦN A — BUSINESS (CHƯƠNG 1: SLIDES 01–06)

### SLIDE 01 — Trang bìa
- **Nói:** "Em xin chào cô và các bạn. Em đại diện Nhóm 8 trình bày đề tài **Xây dựng hệ thống phân tích trận bóng đá từ video truyền hình**, trọng tâm là mô hình **Object Detection phát hiện cầu thủ và quả bóng**."
- **W/W/W/W/H:** `What`: Đồ án Học sâu — Object Detection bóng đá · `Why`: Tự động hóa phân tích trận đấu · `When`: Báo cáo tổng kết học phần · `Which`: Nhóm 8 · GVHD Ph.D. Nguyễn Thị Khánh Tiên · `How`: Trình bày theo vòng đời ML Pipeline.

### SLIDE 02 — Nội dung trình bày
- **Nói:** "Bài trình bày đi theo đúng vòng đời một dự án Machine Learning gồm 6 phần: từ bài toán nghiệp vụ Business, Dữ liệu và EDA, Pipeline mô hình, Kết quả đánh giá, Phân tích lỗi và cuối cùng là Demo trực quan."
- **W/W/W/W/H:** `What`: Lộ trình 6 phần báo cáo · `Why`: Giúp theo dõi mạch logic từ bài toán đến sản phẩm · `When`: Mở đầu (~15s) · `Which`: Bám sát Chương 1–6 báo cáo · `How`: Nói gọn từng bước, nhấn mạnh quả bóng và kết quả.

### SLIDE 03 — Ai đang gặp vấn đề gì?
- **Nói:** "Sau mỗi trận đấu, huấn luyện viên và chuyên viên phân tích phải ngồi xem lại băng hình, cắt clip và gắn thẻ bằng tay. Việc này tốn nhiều giờ cho mỗi trận, còn phần mềm thương mại như Hudl hay Catapult lại rất đắt và thiếu dữ liệu tọa độ tự động."
- **W/W/W/W/H:** `What`: Phân tích video bóng đá thủ công · `Why`: Tốn nhiều giờ và phần mềm thương mại đắt (Hudl, Catapult, Veo) · `When`: Lặp lại sau mỗi vòng đấu · `Which`: Người cần là HLV, analyst, ban quản lý CLB · `How`: Hiện tại đang làm tay, chưa tự động hóa.

### SLIDE 04 — Vấn đề cốt lõi
- **Nói:** "Muốn phân tích chiến thuật hay tốc độ gì thì trước hết hệ thống phải biết **ai và quả bóng đang ở đâu** trong từng khung hình. Bước này sai thì mọi bước sau đều sai. Khó nhất là các ngoại lệ thực tế: quả bóng rất nhỏ, bay nhanh bị nhòe, hay bị cầu thủ che khuất, cùng góc máy live/replay và độ phân giải khác nhau."
- **W/W/W/W/H:** `What`: Định vị cầu thủ và quả bóng trong từng khung hình · `Why`: Là đầu vào sống còn cho tracking, đội hình, chiến thuật · `When`: Ngay khung hình đầu vào của mọi phân tích · `Which`: Đối tượng khó nhất là bóng nhỏ, nhòe, bị che · `How`: Giải quyết bằng bài toán Object Detection 2D.

### SLIDE 05 — Phạm vi dự án
- **Nói:** "Một hệ thống phân tích bóng đá đầy đủ gồm 5 bài toán nối tiếp nhau. Vì dữ liệu được giao là ảnh tĩnh rời, không có Track ID hay điểm mốc sân, nên nhóm chốt làm sâu **Task 1 — Object Detection (`ball`, `person`)** kèm audit/EDA, huấn luyện, đánh giá Test và phân tích lỗi; các Task 2 đến 5 là hướng mở rộng."
- **W/W/W/W/H:** `What`: Phân tách phạm vi Bắt buộc (Task 1) vs Mở rộng (Task 2–5) · `Why`: Tập dữ liệu gốc chỉ có nhãn bounding box, không có ID chuỗi video hay keypoint sân · `When`: Chốt ngay từ đầu dự án · `Which`: Bắt buộc = Detection + Audit/EDA + Eval + Error Analysis · `How`: Hoàn thiện sâu Task 1 làm nền móng sạch.

### SLIDE 06 — Tuyên bố bài toán (Problem Statement)
- **Nói:** "Tóm lại bài toán rất rõ ràng: đầu vào là 1 khung hình RGB 720p hoặc 1080p, đầu ra là danh sách khung bao kèm nhãn `ball` hoặc `person` và độ tin cậy — trong đó `ball` là lớp quyết định. Nhóm chốt tiêu chí thành công bằng hai mốc khách quan: vượt xa Baseline zero-shot E0 (`0.1843`) và cạnh tranh hoặc vượt mốc mạnh nhất `YOLOv8n @ 1200` (`Ball AP11 = 0.5361`) của bài báo gốc, chấm Test đúng 1 lần."
- **W/W/W/W/H:** `What`: Input 1 ảnh RGB → Output `[x1, y1, x2, y2, class, conf]` · `Why`: Cần mốc thành công định lượng khách quan · `When`: Chốt trước khi huấn luyện · `Which`: Mốc so sánh là Baseline E0 & Paper Moutselos (2023) · `How`: Đánh giá tách biệt Validation và chấm Test đúng 1 lần.

---

## PHẦN B — DỮ LIỆU & EDA (CHƯƠNG 3: SLIDES 07–14)

### SLIDE 07 — Dataset `SoccerNet_v3_H250`
- **Nói:** "Nhóm sử dụng tập dữ liệu chuẩn `SoccerNet_v3_H250` bản gốc trên Zenodo (giấy phép CC BY 4.0) gồm **19,786 ảnh tĩnh** trích từ **399 trận đấu** của 6 giải châu Âu. Tổng cộng có gần **290,000 hộp bao** với đúng 2 lớp là bóng (`15,502`) và người (`274,188`, gộp cầu thủ, thủ môn, trọng tài, ban huấn luyện). Đặc biệt, dữ liệu được chia theo từng trận (`290 / 55 / 54`) nên không bị rò rỉ khung hình cùng trận."
- **W/W/W/W/H:** `What`: Dataset ảnh bóng đá truyền hình 2 lớp định dạng YOLO · `Why`: Có nhãn bbox chuẩn và có bài báo gốc để đối chiếu 1–1 · `When`: Bước thu thập dữ liệu · `Which`: Bản gốc Zenodo (CC BY 4.0), không dùng bản re-upload · `How`: Chia tách độc lập theo trận đấu cho train / valid / test.

### SLIDE 08 — Mẫu dữ liệu
- **Nói:** "Đây là 6 khung hình mẫu thật kèm nhãn gốc. Mọi người chú ý các tình huống rất khó: quả bóng ở góc rộng chỉ nhỏ cỡ **6×6 pixel** sát biển quảng cáo trắng, quả bóng nằm trọn bên trong khung người cầu thủ, và những khung hình hoàn toàn không có bóng đóng vai trò mẫu âm."
- **W/W/W/W/H:** `What`: Trực quan hóa mẫu ảnh gốc kèm khung bao ground-truth · `Why`: Kiểm chứng bằng mắt chất lượng nhãn và độ khó thực tế · `When`: Ngay sau khi tải dữ liệu · `Which`: Dùng OpenCV / Pillow / Matplotlib vẽ khung + ô phóng to 4× · `How`: Soi 6 tình huống điển hình (live, bóng siêu nhỏ, dính người, cảnh đông, replay mờ, 0-ball).

### SLIDE 09 — Kiểm toán và làm sạch (nói nhanh)
- **Nói:** "Nhóm chạy kiểm toán tự động toàn bộ bộ dữ liệu: kết quả rất sạch — **0 ảnh hỏng, 0 lỗi định dạng nhãn và 0 trận rò rỉ chéo**. Nhóm phát hiện 10 ảnh trùng MD5 nội bộ ở tập train nên loại bỏ, giữ nguyên tập valid (`2,726`) và test (`2,692`) để so sánh công bằng với bài báo gốc, đồng thời giữ lại `4,295` ảnh không có bóng làm mẫu âm."
- **W/W/W/W/H:** `What`: Kiểm toán chất lượng ảnh, nhãn và rò rỉ dữ liệu · `Why`: Ngăn dữ liệu lỗi hoặc data leakage làm sai lệch kết quả · `When`: Trước khi đưa dữ liệu vào huấn luyện · `Which`: Python, Pillow, hashlib (MD5), kiểm tra trùng lặp theo trận · `How`: Loại 10 ảnh trùng trên train → còn `14,358 / 2,726 / 2,692`.

### SLIDE 10 — EDA 1: Phân bố tổng quan
- **Nói:** "Bước vào EDA: hình cho thấy số người nhiều gấp gần **18 lần** số bóng (`17.7 : 1`), trung vị 14 người mỗi ảnh và `78.3%` ảnh có bóng — bóng rõ ràng là lớp thiểu số. Ngoài ra tập Test hơi lệch cơ cấu giải đấu (ví dụ Ligue 1 chỉ có 1 trận), nên nhóm ghi chú cần kiểm tra domain shift theo từng giải ở phần kết quả."
- **W/W/W/W/H:** `What`: Phân bố split, độ phân giải, giải đấu và cân bằng lớp · `Why`: Hiểu độ lệch lớp và rủi ro lệch phân bố giữa train và test · `When`: Khâu EDA trước khi chọn chiến lược đánh giá · `Which`: Pandas, Matplotlib · `How`: Theo dõi tách riêng metric của `ball` và kiểm toán hiệu năng theo từng giải trên Test.

### SLIDE 11 — EDA 2: Kích thước vật thể
- **Nói:** "Về kích thước: quả bóng có kích thước trung vị chỉ **16.8 pixel** (ở 720p là 14.9 px, 1080p là 21.0 px), trong khi chiều cao trung vị của cầu thủ là **84.5 pixel** — tức là quả bóng nhỏ hơn người khoảng **5 lần**. Đây là điểm khó đầu tiên của bài toán."
- **W/W/W/W/H:** `What`: So sánh phân bố kích thước hộp bao `ball` vs `person` · `Why`: Định lượng mức độ mất cân bằng kích thước giữa 2 lớp · `When`: Khâu EDA · `Which`: Pandas, NumPy, Matplotlib · `How`: Giải thích vì sao một bộ phát hiện chung dễ học tốt người nhưng bỏ sót bóng.

### SLIDE 12 — EDA 3: Bóng co lại khi resize
- **Nói:** "Đây là phát hiện quan trọng nhất của EDA: khi mô phỏng ép ảnh về cỡ chuẩn **640**, có tới **59.48% — hơn một nửa số quả bóng — bị co nhỏ hơn 8 pixel**, tức nhỏ hơn cả một ô lưới đặc trưng nông nhất (`stride 8`), khiến mô hình gần như không nhìn thấy bóng. Khi nâng lên **1280**, tỷ lệ này rơi mạnh xuống chỉ còn **2.47%**. Từ đây nhóm đặt giả thuyết: **tăng độ phân giải lên 1280 sẽ cứu được quả bóng**."
- **W/W/W/W/H:** `What`: Mô phỏng kích thước bóng sau phép letterbox resize · `Why`: Tìm nguyên nhân gốc khiến detector chuẩn ở 640 bị sót bóng · `When`: EDA trước khi thiết kế thí nghiệm · `Which`: NumPy, Matplotlib đối chiếu với stride 8 của tầng P3 · `How`: Đặt giả thuyết nâng `imgsz` từ 640 lên 1280 cho thí nghiệm chính.

### SLIDE 13 — EDA 4: Bóng dính người
- **Nói:** "Phát hiện tiếp theo là gần một nửa số quả bóng (**47.3%**) chạm vào khung người cầu thủ, trong đó **31.3%** bị che nặng. Hệ quả trực tiếp cho bước hậu xử lý là **không được bật xóa đè chéo lớp (`agnostic_nms = False`)**, nếu không khung người lớn sẽ xóa mất gần một nửa số bóng. Nhóm cũng xuất tệp `image_tags.csv` để phân tích lỗi theo lát cắt ở Chương 5."
- **W/W/W/W/H:** `What`: Phân tích mức độ chồng lấn bóng–người (IoA) & bản đồ vị trí · `Why`: Tránh hậu xử lý xóa nhầm bóng nằm dưới chân cầu thủ · `When`: Thiết kế hậu xử lý và khung phân tích lỗi · `Which`: Pandas, Matplotlib, xuất `image_tags.csv` · `How`: Khóa cứng `agnostic_nms = False` và gắn nhãn lát cắt cho tập Validation.

### SLIDE 14 — Vấn đề trọng tâm là BALL (Chốt phần Dữ liệu)
- **Nói:** "Chốt lại toàn bộ phần dữ liệu: với lớp **người (`person`)**, ngay cả mô hình gốc chưa huấn luyện cũng đã đạt AP trên `0.86` rồi. Toàn bộ bài toán khó nằm ở **quả bóng (`ball`)** với 3 nút thắt đã đo được: quá nhỏ (`59% < 8 px` ở 640), bị che nhiều (`47.3%` dính người), và nhòe chuyển động hoặc dễ nhầm với vật trắng tròn như găng tay, chấm phạt đền. Vì vậy mọi cải tiến tiếp theo đều tập trung giải bài toán quả bóng."
- **W/W/W/W/H:** `What`: Tổng hợp 3 nút thắt gốc của lớp `ball` từ EDA · `Why`: Tập trung nguồn lực đúng chỗ thay vì tối ưu dàn trải · `When`: Chuyển tiếp từ EDA sang thiết kế mô hình · `Which`: Dựa trên số liệu thực đo EDA & Baseline E0 · `How`: Định hướng toàn bộ lựa chọn kiến trúc, độ phân giải và hậu xử lý ưu tiên `ball`.

---

## PHẦN C — ML PIPELINE (CHƯƠNG 2 & 4: SLIDES 15–18)

### SLIDE 15 — Pipeline ML của dự án
- **Nói:** "Đây là toàn bộ ML Pipeline của dự án gồm 7 bước nối tiếp: từ Dữ liệu, Audit/EDA, Tiền xử lý (thu phóng letterbox và chuẩn hóa), Mô hình YOLO26n, Hậu xử lý với ngưỡng tin cậy riêng cho bóng và người, Đánh giá chặt chẽ từ Validation sang Test, cho đến Phân tích lỗi. Phần dữ liệu đã xong, giờ em đi vào phần mô hình và thực nghiệm."
- **W/W/W/W/H:** `What`: Sơ đồ 7 bước vòng đời ML Pipeline đầu-cuối · `Why`: Chuẩn hóa luồng dữ liệu từ ảnh thô đến đánh giá và sửa lỗi · `When`: Tổng quan trước khi vào chi tiết mô hình · `Which`: PyTorch, Ultralytics YOLO26, OpenCV, Pandas · `How`: Tách riêng ngưỡng bóng/người ở hậu xử lý và khóa chặt luồng Val → Test.

### SLIDE 16 — Chọn mô hình và Baseline
- **Nói:** "Nhóm chọn kiến trúc **YOLO26n** — mô hình one-stage, anchor-free, dự đoán trực tiếp không cần NMS và rất gọn nhẹ chỉ **2.39 triệu tham số**, chạy tốt trên GPU 8 GB. Backbone được khởi tạo từ trọng số **COCO pretrained** nên có sẵn nền tảng nhận diện tốt dáng người và quả bóng (không dùng weights bóng đá của bên thứ ba). Chạy mốc đáy **Baseline E0** (COCO zero-shot ở 640) chỉ đạt `Ball AP@0.5 = 0.1843` và `Recall = 23.1%`."
- **W/W/W/W/H:** `What`: Mô hình YOLO26n (2.39M, NMS-free) & Baseline E0 zero-shot · `Why`: Nhẹ, hợp GPU 8 GB, có sẵn cơ chế NMS-free & STAL hỗ trợ vật nhỏ dính người · `When`: Khởi tạo mô hình và lập mốc đáy trước khi fine-tune · `Which`: Ultralytics YOLO26n (so trực tiếp với YOLOv8n 3.01M của bài báo gốc) · `How`: Khởi tạo từ COCO pretrained rồi fine-tune trên dữ liệu bóng đá.

### SLIDE 17 — Thiết kế thí nghiệm (Chỉ đổi 1 biến mỗi lần)
- **Nói:** "Để đánh giá khoa học, nhóm thiết kế chuỗi thí nghiệm theo nguyên tắc **mỗi vòng chỉ đổi đúng 1 yếu tố**: E0 là mốc đáy COCO ở 640; E1 thêm fine-tune miền bóng đá vẫn ở 640; E2 giữ nguyên mọi thứ và chỉ tăng độ phân giải từ 640 lên 1280 để cứu bóng nhỏ. Các cấu hình E3 đến E5 (head P2, model lớn hơn, chỉnh augmentation) được định hướng cho giai đoạn mở rộng sau báo cáo."
- **W/W/W/W/H:** `What`: Ma trận thí nghiệm có kiểm soát (Ablation) `E0 → E1 → E2` (và mở rộng `E3–E5`) · `Why`: Cô lập đúng tác động của từng cải tiến (fine-tune vs resolution) · `When`: Trước khi bấm chạy huấn luyện · `Which`: Cấu hình YAML thống nhất, cố định seed, optimizer và bộ đánh giá · `How`: Thay đổi tuần tự 1 biến mỗi vòng dựa trên kết quả Validation.

### SLIDE 18 — Vòng lặp huấn luyện: `E0 → E1 → E2`
- **Nói:** "Nhìn vào biểu đồ quá trình học: ở **E1 (640)**, fine-tune 80 epoch giúp `Ball AP@0.5` tăng mạnh từ `0.18` lên `0.48`, nhưng từ epoch 55 trở đi đường cong bão hòa đi ngang — chạm trần độ phân giải. Sang **E2 (1280)**, kết quả xác nhận ngay giả thuyết từ EDA: **chỉ riêng epoch 1 đã đạt `0.4804`, bằng trọn 80 epoch của E1**, và tiếp tục tăng đều tới epoch 28. Do giới hạn thời gian báo cáo, nhóm dừng ở epoch 28/80 — tức kết quả hiện tại vẫn mới là **cận dưới** của E2."
- **W/W/W/W/H:** `What`: Quá trình hội tụ huấn luyện E1 (640) vs E2 (1280) · `Why`: Chứng minh bằng thực nghiệm giả thuyết độ phân giải từ EDA · `When`: Trong quá trình huấn luyện và quyết định dừng vòng lặp · `Which`: Biểu đồ Loss và Validation AP qua từng epoch · `How`: Fine-tune 640 chạm trần → nâng 1280 vượt bậc, dừng sạch tại Ep 28 khi Loss vẫn đang giảm không overfit.

---

## PHẦN D — KẾT QUẢ & PHÂN TÍCH LỖI (CHƯƠNG 5: SLIDES 19–22)

### SLIDE 19 — Kết quả Ablation trên Validation
- **Nói:** "Tổng hợp trên tập Validation: cả hai bước cải tiến đều đóng góp rất lớn. Bước fine-tune (E0 → E1) cộng thêm `+0.297` AP cho quả bóng; bước tăng độ phân giải lên 1280 (E1 → E2) cộng thêm `+0.157` nữa — đưa `Ball AP@0.5` đạt **`0.638`** (gấp **3.46 lần** E0) và `Recall r=5px` đạt **`74.0%`**. Dù chạy ở ảnh lớn 1280, tốc độ suy luận của E2 vẫn đạt **`17.9 ms/ảnh` (~`33.5 FPS`)** trên RTX 4060 Laptop."
- **W/W/W/W/H:** `What`: Bảng so sánh Ablation `E0 → E1 → E2` trên 2,726 ảnh Validation · `Why`: Tách bạch đóng góp định lượng của từng cải tiến · `When`: Sau khi hoàn tất các vòng huấn luyện, trước khi chấm Test · `Which`: Cùng bộ mã đánh giá thống nhất (`AP@0.5`, `Center Recall r=5px`, `FPS`) · `How`: Chọn E2 làm mô hình chốt và quét chọn ngưỡng `conf_ball = 0.20` trên Validation.

### SLIDE 20 — So với Paper gốc trên tập Test (Chấm 1 lần)
- **Nói:** "Sau khi khóa cứng ngưỡng bóng `0.20` từ Validation, nhóm chấm **duy nhất 1 lần** trên 2,692 ảnh Held-Out Test để đối chiếu 1–1 với bài báo gốc. Cùng tập Test, cùng cách đo: mô hình **E2 YOLO26n @ 1280** của nhóm **nhẹ hơn 20.5% số tham số** (`2.39M` vs `3.01M`) và mới học một nửa số epoch nhưng **vượt `YOLOv8n @ 1200` của bài báo gốc ở mọi chỉ số**: `Ball AP11` đạt **`0.6301`** (`+0.094`), `Ball COCO mAP` **`0.2745`**, `Recall r=5px` **`74.7%`** và `Person COCO mAP` **`0.7123`**. Chênh lệch Validation sang Test chỉ `-0.0076` và cả 5 giải đấu lớn đều ổn định trong `0.615–0.672`, khẳng định không bị overfit giải đấu."
- **W/W/W/W/H:** `What`: Kết quả Held-Out Test đối chiếu Table I bài báo Moutselos (2023) · `Why`: Chứng minh năng lực tổng quát thật, không rò rỉ tập Test · `When`: Bước cuối cùng sau khi đóng băng mô hình và ngưỡng · `Which`: Đo song song `AP11`, `COCO mAP`, `Center Recall` trên cùng tập Test 2,692 ảnh · `How`: Khóa ngưỡng Validation `0.20`, chấm Test 1 lần và kiểm tra ổn định theo 5 giải đấu.

### SLIDE 21 — Phân tích lỗi theo lát cắt
- **Nói:** "Phân rã theo các lát cắt trên Validation cho thấy E2 kéo đồng đều mọi nhóm tình huống: ảnh Full HD 1080p đạt `71.3%`, gần bắt kịp 720p (`75.2%`); nhóm bóng dính người nặng bật từ **`3.2%` lên `59.3%`** — gấp **18.6 lần** so với E0. Tuy nhiên, nhóm bóng bị cầu thủ che nặng này vẫn đang chiếm đúng **51% tổng số quả bóng bị bỏ sót**."
- **W/W/W/W/H:** `What`: Slice Error Analysis theo chồng lấn, kích thước, độ phân giải và góc quay · `Why`: Chỉ số tổng không cho thấy điểm yếu cục bộ nằm ở đâu · `When`: Sau đánh giá Validation để tìm nút thắt cho vòng sau · `Which`: Kết nối dự đoán với `image_tags.csv` bằng Pandas & Matplotlib · `How`: Xác định đích ngắm số 1 còn lại là nhóm bóng dính nặng trong người (51% FN).

### SLIDE 22 — 4 nguyên nhân lỗi
- **Nói:** "Soi trực quan 4 ô phóng to trong Error Gallery giúp phân biệt rạch ròi giữa lỗi do mô hình với lỗi do thước đo và dữ liệu: (1) bóng bị che nặng chiếm 51% lỗi sót; (2) lỗi báo nhầm thật chủ yếu là vật trắng tròn như **găng tay thủ môn** hay bàn tay sát cỏ; (3) với bóng cận cảnh rất lớn, mô hình bắt rất khít nhưng thước đo tâm cứng `r=5px` quá chặt (khi nới `r=10px`, Recall tăng lên `78.4%`); và (4) một số khung bị nhiễu nhãn gốc gắn thiếu quả bóng thật. Phân biệt rõ như vậy giúp cải thiện đúng chỗ."
- **W/W/W/W/H:** `What`: 4 nhóm nguyên nhân lỗi trực quan qua Error Gallery 4× zoom · `Why`: Không đánh đồng nhiễu nhãn hay thước đo chặt với lỗi thật của mô hình · `When`: Tổng kết phân tích lỗi trước khi nêu hướng phát triển · `Which`: Error Gallery (OpenCV/Pillow phóng to 4× các ca lỗi nổi bật) · `How`: Tách hướng xử lý: giảm augment mạnh cho bóng dính người + dùng tracker video lọc găng tay đơn khung.

---

## PHẦN E — KẾT LUẬN & DEMO (CHƯƠNG 6: SLIDES 23–26)

### SLIDE 23 — Kết luận và hướng phát triển
- **Nói:** "Tóm lại, đồ án đã hoàn thiện một ML Pipeline sạch không rò rỉ dữ liệu, chấm Test đúng 1 lần; kiểm chứng rõ giả thuyết độ phân giải từ EDA (`640 → 1280` là bước nhảy lớn nhất); vượt cả baseline nội bộ lẫn bài báo gốc với mô hình gọn nhẹ hơn và chỉ rõ giới hạn qua phân tích lỗi. Hướng phát triển tiếp theo là chạy nốt E2 đến 80 epoch kết hợp thử P2 head (E3) và chỉnh augmentation (E5), xuất sang ONNX/TensorRT gắn dịch vụ web, rồi mở rộng dần sang Tracking, phân đội, chiếu sân 2D và thống kê chiến thuật."
- **W/W/W/W/H:** `What`: Tổng kết 4 thành quả chính và lộ trình 3 chặng mở rộng · `Why`: Đóng lại mục tiêu Task 1 và chỉ rõ đường đi lên hệ thống đầy đủ · `When`: Trước phần Demo sản phẩm · `Which`: `--resume`, ONNX/TensorRT, FastAPI, ByteTrack + Kalman · `How`: Giải quyết lỗi bóng dính người và lọc găng tay đơn khung khi chuyển sang chuỗi video.

### SLIDE 24 — Demo: So sánh E0 vs E2
- **Nói:** "Đây là ảnh kết quả thật trước và sau fine-tune — bên trái là E0, bên phải là E2 — mỗi ảnh tương ứng đúng một khó khăn nhóm đã chỉ ra ở phần EDA: (1) bóng rất nhỏ ở 1080p, E0 bỏ sót còn E2 bắt trúng (`0.67`); (2) bóng dưới chân cầu thủ, E2 tách sạch (`0.49`); (3) bóng sút mờ kèm thủ môn bay ngang, E2 bắt trọn cả hai (`0.73`); và (4) ảnh không bóng, E0 báo nhầm chấm phạt đền còn E2 sạch tuyệt đối."
- **W/W/W/W/H:** `What`: So sánh định tính trực quan E0 vs E2 trên 4 tình huống thực tế · `Why`: Chứng minh trực quan chất lượng mô hình trên các ngoại lệ khó nhất · `When`: Phần Demo cuối bài · `Which`: Trọng số chốt `final_e2_yolo26n_1280_ep28_best_ball.pt` (5.31 MB) · `How`: Suy luận tách ngưỡng `conf_ball = 0.20`, `conf_person = 0.25`, `agnostic_nms = False`.

### SLIDE 25 — Demo trực tiếp (Ảnh & Video)
- **Nói:** "Ngoài ảnh tĩnh, nhóm đã đóng gói sẵn giao diện **Streamlit Demo** cho cả Ảnh và Video (hỗ trợ so sánh trực tiếp E0 vs E2, vẽ đuôi quỹ đạo bóng và ô phóng to 4×), đồng thời có thể chạy trực tiếp bằng lệnh CLI trên clip ngắn 15–30 giây ở độ phân giải 1280. Em xin phép mở demo trực tiếp (hoặc video đã render sẵn) để cô và các bạn xem ạ."
- **W/W/W/W/H:** `What`: Demo chạy thật trên ảnh & video trận bóng đá · `Why`: Kiểm chứng mô hình hoạt động mượt trên dữ liệu video thực tế ngoài tập ảnh tĩnh · `When`: Cuối phần trình bày trước Q&A · `Which`: Streamlit (`frontend/app.py`), PyAV H.264, Ultralytics YOLO CLI · `How`: Chạy `streamlit run frontend/app.py` (hoặc `yolo detect predict`), chuẩn bị sẵn clip dự phòng.

### SLIDE 26 — Cảm ơn & Q&A
- **Nói:** "Phần trình bày của Nhóm 8 đến đây là kết thúc. Toàn bộ mã nguồn, báo cáo và demo đều được công khai tại GitHub của nhóm. Em xin cảm ơn cô và các bạn đã lắng nghe, nhóm rất mong nhận được câu hỏi và góp ý ạ!"
- **W/W/W/W/H:** `What`: Kết thúc trình bày & mở phiên Q&A · `Which`: GitHub `https://github.com/notworLe/Football-Analysis-system` · `How`: Chuẩn bị trả lời sâu về độ phân giải 640→1280, chống leakage Test 1 lần, lý do dừng Ep 28 và xử lý bóng dính người / găng tay bằng tracking.
