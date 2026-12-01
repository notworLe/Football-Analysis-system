---
title: Dàn ý Slide Tối giản (14 Slides) & Kịch bản Thuyết trình chuẩn What–Why–When–Which–How — Nhóm 8
course: "[012012710502] - Học sâu - CNS_CS1"
duration: "~10–11 phút (14 slides, ~40–50 giây/slide)"
source_of_truth: "modeling/docs/FINAL_WORD.md & modeling/docs/OUTLINE_REPORT.md (100% trung thực với mã nguồn & kết quả thực đo)"
---

# DÀN Ý SLIDE TỐI GIẢN & KỊCH BẢN THUYẾT TRÌNH (KHUNG WHAT – WHY – WHEN – WHICH – HOW)

> **Nguyên tắc thiết kế & trình bày (đã tinh chỉnh theo góp ý):**
> 1. **Ít chữ trên Slide (Hyperframe):** Mỗi slide chỉ giữ **1 tiêu đề trực quan + 1 hình ảnh lớn từ dự án + bảng tóm tắt 5 dòng cực ngắn (`WHAT · WHY · WHEN · WHICH · HOW`)**.
> 2. **Ngôn ngữ trực quan, không nhồi con số & thông số lớp:** Nói rõ **bản chất và vai trò** (ví dụ: *Backbone là bộ trích xuất đặc trưng đã tiền huấn luyện trên bộ trọng số COCO nên sẵn nền tảng nhận diện tốt dáng người và quả bóng*), chỉ giữ vài mốc số liệu cốt lõi nhất khi chứng minh kết quả — khớp **100%** với `FINAL_WORD.md`.
> 3. **Show kỹ Monitoring trong Training Loop:** Tách riêng **Slide 08 (Vòng lặp Huấn luyện)** và **Slide 09 (Giám sát Huấn luyện — Monitoring)** kèm biểu đồ giám sát 4 bảng vẽ trực tiếp từ log thực tế của dự án.

---

## BẢN ĐỒ 14 SLIDE (~10–11 PHÚT)

| Slide | Mục trình bày | Hình ảnh từ dự án | Thời lượng |
| :---: | :--- | :--- | :---: |
| **01** | **Trang bìa** — Hệ thống Phân tích Bóng đá từ Video Truyền hình | `case3_blur_e2_demo.jpg` | 20s |
| **02** | **Bài toán & Phạm vi** — Trọng tâm Task 1 (`ball` & `person`) | Sơ đồ 5 Task (Task 1 nổi bật) | 45s |
| **03** | **Dữ liệu & Kiểm toán sạch** (`SoccerNet_v3_H250`, 0 Leakage) | `00_dataset_samples_with_boxes.jpg` | 45s |
| **04** | **EDA #1** — Độ phân giải ảnh & Kích thước quả bóng | `04_ball_scale_after_resize.png` | 45s |
| **05** | **EDA #2** — Bóng chồng lấn cầu thủ & Ảnh không có bóng | `06_occlusion_and_outliers.png` | 45s |
| **06** | **Kiến trúc mô hình `YOLO26n`** (Ngôn ngữ trực quan, Pretrained COCO) | `figures/slide_yolo26_intuitive.png` | 50s |
| **07** | **Thiết kế Pipeline & Hạ tầng chạy an toàn** (Local GPU ↔ Colab) | `figures/slide_pipeline_intuitive.png` | 50s |
| **08** | **Vòng lặp Huấn luyện** (`E0 → E1 → E2` — Thử nghiệm có kiểm soát) | `01_training_curves_e1_vs_e2.png` | 50s |
| **09** | **Giám sát Huấn luyện (Training Monitoring)** *(Chuyên sâu 4 góc độ)* | `figures/slide_monitoring_dashboard.png` | 55s |
| **10** | **Kết quả Held-Out Test & Đối chiếu Bài báo gốc** | `02_ablation_e0_e1_e2_vs_paper.png` + Bảng đối chiếu gọn | 55s |
| **11** | **Demo Trực quan: Trước (`E0`) vs Sau (`E2 Final`)** | Lưới 2×2 phủ kín từ `04_demo_e0_vs_e2_qualitative.jpg` | 50s |
| **12** | **Phân tích Lỗi theo Lát cắt (Slice Error Analysis)** | `03_slice_improvement_e0_e1_e2.png` | 45s |
| **13** | **Soi lỗi Trực quan (Error Gallery) & Hạn chế** | `figures/ch5_fig_e2_error_gallery_2x2.jpg` | 45s |
| **14** | **Kết luận & Lộ trình Mở rộng (Q&A)** | 4 KPI chốt + Roadmap 3 chặng | 40s |

---

## CHI TIẾT NỘI DUNG & KỊCH BẢN THUYẾT TRÌNH TỪNG SLIDE

---

### SLIDE 01 — TRANG BÌA (20 giây)

- **Hiển thị trên Slide:**
  - Tiêu đề: **Hệ thống Phân tích Trận Bóng đá từ Video Truyền hình**
  - Phụ đề: Trọng tâm: Mô hình Phát hiện Cầu thủ & Quả bóng (*Object Detection — YOLO26n*)
  - 3 thẻ gọn: `SoccerNet_v3_H250` · `Vượt mốc Bài báo gốc` · `~33.5 FPS (Gọn nhẹ)`
  - Hình demo thực tế E2 bắt trúng bóng kéo vệt mờ & thủ môn bay ngang (nguyên khung, kèm ô phóng to 4×).
- **Lời thoại:**
  > "Em xin chào thầy/cô và các bạn. Em đại diện Nhóm 8 trình bày đề tài **Xây dựng hệ thống phân tích trận bóng đá từ video truyền hình**, tập trung giải quyết bài toán cốt lõi nhất là **phát hiện cầu thủ và quả bóng**. Bài trình bày đi theo 5 câu hỏi xuyên suốt cho từng khâu: **Làm cái gì (What), Tại sao làm (Why), Dùng khi nào (When), Dùng công cụ gì (Which), và Áp dụng vào dự án ra sao (How)**."

---

### SLIDE 02 — BÀI TOÁN & PHẠM VI (45 giây)

- **Hiển thị trên Slide:** Sơ đồ ngang 5 Task (`[1. Object Detection — Bắt buộc]` → `2. Tracking` → `3. Team` → `4. Pitch 2D` → `5. Analytics`) + Bảng 5W gọn.
- **Lời thoại theo khung What – Why – When – Which – How:**
  - **What:** Bài toán phát hiện đối tượng 2D (*Object Detection*) cho 2 lớp mục tiêu là **quả bóng** và **người trên sân** (gộp cầu thủ, thủ môn, trọng tài).
  - **Why:** Đây là mắt xích nền tảng của cả chuỗi 5 bước phân tích bóng đá — nếu phát hiện sai hoặc mất dấu quả bóng (vốn rất nhỏ, bay nhanh và hay dính chân cầu thủ) thì toàn bộ khâu theo dõi, phân đội hay đo tốc độ phía sau đều sai theo.
  - **When:** Chạy ở bước đầu tiên ngay khi đưa khung hình video trận đấu vào hệ thống (hướng chính là phân tích tự động sau trận đấu, nhưng tốc độ vẫn đủ mượt để mở rộng về gần thời gian thực).
  - **Which:** Sử dụng hệ sinh thái thị giác máy tính học sâu với **PyTorch** và **Ultralytics YOLO26**.
  - **How:** Vì dữ liệu gốc là ảnh tĩnh rời không có nhãn ID theo dõi hay tọa độ sân, nhóm khóa gọn phạm vi ở **Task 1** để làm thật sâu, đặt mục tiêu vượt rõ rệt mô hình gốc chưa tinh chỉnh và vượt mốc mạnh nhất của bài báo **Moutselos & Maglogiannis (2023)**.

---

### SLIDE 03 — DỮ LIỆU & KIỂM TOÁN SẠCH (45 giây)

- **Hiển thị trên Slide:** Ảnh 6 khung mẫu đại diện của bộ dữ liệu + Bảng 5W gọn.
- **Lời thoại theo khung What – Why – When – Which – How:**
  - **What:** Bộ dữ liệu mở **SoccerNet_v3_H250** gồm gần **20,000 ảnh** chụp từ gần **400 trận đấu** bóng đá truyền hình châu Âu, kèm quy trình **kiểm toán dữ liệu tự động** và lọc trùng lặp.
  - **Why:** Mô hình học sâu rất dễ bị ảo giác hiệu năng nếu tập dữ liệu có ảnh hỏng, sai định dạng nhãn hoặc cùng một trận đấu lọt vào cả tập học và tập thi (*data leakage*).
  - **When:** Thực hiện đầu tiên ngay khi tải dữ liệu về, trước khi viết bất kỳ dòng code huấn luyện nào.
  - **Which:** Viết script tự động bằng **Python**, dùng **Pillow** kiểm tra ảnh, **hashlib (MD5)** dò ảnh trùng nội dung, **Pandas** thống kê phân bố và **NTFS Hardlink** để tạo bản sạch mà không tốn thêm dung lượng ổ cứng.
  - **How:** Hệ thống kiểm toán xác nhận không có ảnh hỏng, không lỗi nhãn và **0 trận đấu bị rò rỉ chéo giữa Train, Validation và Test**. Nhóm loại bỏ 10 ảnh trùng nội bộ ở tập học và giữ nguyên vẹn hai tập Validation và Test để so sánh công bằng với bài báo gốc.

---

### SLIDE 04 — EDA #1: ĐỘ PHÂN GIẢI ẢNH & KÍCH THƯỚC QUẢ BÓNG (45 giây)

- **Hiển thị trên Slide:** Biểu đồ `04_ball_scale_after_resize.png` + Bảng 5W gọn.
- **Lời thoại theo khung What – Why – When – Which – How:**
  - **What:** Phân tích khám phá dữ liệu (*EDA*) đo xem **quả bóng bị co nhỏ đi bao nhiêu** khi đưa ảnh trận đấu vào các mức kích thước đầu vào khác nhau (`640`, `960`, `1280`).
  - **Why:** Trên góc quay truyền hình rộng, quả bóng vốn đã rất nhỏ; nếu thu nhỏ ảnh quá mạnh, quả bóng co lại còn vài điểm ảnh — nhỏ hơn cả một ô lưới đặc trưng của mạng, khiến mô hình không thể nhìn thấy bóng giữa nền cỏ và tất cầu thủ.
  - **When:** Làm ở giai đoạn khảo sát dữ liệu, ngay trước khi quyết định cấu hình độ phân giải huấn luyện để thiết kế thí nghiệm dựa trên bằng chứng thay vì đoán mò.
  - **Which:** Dùng **Pandas**, **NumPy** mô phỏng phép thu phóng giữ tỉ lệ (*letterbox*) và vẽ biểu đồ trực quan bằng **Matplotlib**.
  - **How:** Biểu đồ cho thấy ở cỡ chuẩn `640`, hơn một nửa số quả bóng bị co quá nhỏ; nhưng khi nâng lên **`1280`**, hầu hết quả bóng đều giữ rõ hình khối. Nhờ bằng chứng này, nhóm chọn **nâng độ phân giải lên `1280`** làm ưu tiên thí nghiệm số 1.

---

### SLIDE 05 — EDA #2: BÓNG CHỒNG LẤN CẦU THỦ & KHUNG HÌNH KHÔNG BÓNG (45 giây)

- **Hiển thị trên Slide:** Biểu đồ `06_occlusion_and_outliers.png` + Bảng 5W gọn.
- **Lời thoại theo khung What – Why – When – Which – How:**
  - **What:** Phân tích hai đặc thù khó của bóng đá thực tế: **tình huống bóng dính sát / nằm trong khung người cầu thủ** và **khung hình hoàn toàn không có bóng** (*ảnh âm tính `0-ball`*).
  - **Why:** Nếu bật cơ chế lọc đè chéo lớp thông thường, mô hình sẽ tự tay xóa mất quả bóng khi bóng nằm dưới chân cầu thủ. Đồng thời, khoảng hơn một phần năm số khung hình không hề có bóng, nên mô hình rất dễ "nhìn gà hóa cuốc" báo nhầm vạch vôi hay găng tay thành bóng.
  - **When:** Áp dụng khi thiết kế bước hậu xử lý dự đoán và khi xây dựng bộ tiêu chí chấm điểm mô hình.
  - **Which:** Dùng **Pandas**, **NumPy**, **Matplotlib** tính độ chồng lấn và tự động gắn nhãn tình huống vào tệp thẻ **`image_tags.csv`**.
  - **How:** Nhóm bắt buộc **tắt lọc đè chéo lớp** để bảo vệ bóng dính chân, bổ sung thêm chỉ số đo **mức độ báo nhầm trên ảnh không bóng**, và lưu sẵn tệp phân loại tình huống để soi lỗi chi tiết sau khi huấn luyện.

---

### SLIDE 06 — KIẾN TRÚC MÔ HÌNH `YOLO26n` (50 giây)

- **Hiển thị trên Slide:** Sơ đồ trực quan `figures/slide_yolo26_intuitive.png` (Backbone → Neck → Head NMS-Free + Trực giác 640 vs 1280) + Bảng 5W gọn.
- **Lời thoại theo khung What – Why – When – Which – How:**
  - **What:** Kiến trúc phát hiện đối tượng 1 giai đoạn gọn nhẹ **`YOLO26n`**, gồm 3 khối rõ ràng: **Backbone** trích xuất đặc trưng hình ảnh, **Neck** trộn thông tin đa tỉ lệ, và **Head NMS-Free** dự đoán trực tiếp khung vật thể.
  - **Why:** Điểm mạnh nhất là **Backbone đã được tiền huấn luyện (pretrained) trên bộ trọng số COCO**, nên bản thân nó đã có sẵn nền tảng rất tốt để nhận diện dáng người và quả bóng. Phần **Neck** giữ được đồng thời chi tiết sắc nét cho bóng nhỏ và bối cảnh rộng cho cầu thủ. Còn **Head NMS-Free** dự đoán trực tiếp không cần lọc NMS thủ công, kết hợp cơ chế ưu tiên vật thể nhỏ (**STAL**) giúp hạn chế hẳn việc xóa mất bóng khi bóng dính sát chân cầu thủ.
  - **When:** Rất phù hợp khi cần một mô hình nhẹ chạy nhanh trên máy cá nhân GPU 8 GB nhưng vẫn phải xử lý tốt vật thể nhỏ và chồng lấn.
  - **Which:** Triển khai bằng **PyTorch** và thư viện **Ultralytics YOLO26** (hỗ trợ sẵn trọng số COCO, STAL và bộ tối ưu **MuSGD**).
  - **How:** Nhóm tải trọng số pretrained COCO của `YOLO26n`, giữ nguyên nền tảng trích xuất đặc trưng và **tinh chỉnh (fine-tune)** lại cho đúng 2 lớp sân bóng ở độ phân giải cao `1280`.

---

### SLIDE 07 — THIẾT KẾ PIPELINE & HẠ TẦNG HUẤN LUYỆN (50 giây)

- **Hiển thị trên Slide:** Sơ đồ trực quan `figures/slide_pipeline_intuitive.png` + Bảng 5W gọn.
- **Lời thoại theo khung What – Why – When – Which – How:**
  - **What:** Một quy trình huấn luyện và đánh giá khép kín di động (chạy tốt trên cả laptop Windows GPU 8 GB lẫn Google Colab), bọc xung quanh là **3 giải pháp kỹ thuật nhóm tự xây dựng**.
  - **Why:** Nếu chạy mặc định sẽ vấp ngay 3 rủi ro lớn: (1) Windows rất dễ sập bộ nhớ khi nạp dữ liệu song song ở ảnh lớn; (2) cơ chế lưu mô hình tốt nhất mặc định chấm trung bình 2 lớp nên lớp cầu thủ (dễ học hơn nhiều) sẽ lấn át quả bóng; (3) dễ vô tình chọn ngưỡng theo tập Test gây rò rỉ dữ liệu.
  - **When:** Xuyên suốt toàn bộ quá trình chuẩn bị, chạy huấn luyện nhiều giờ và đánh giá chốt mô hình.
  - **Which:** Kết hợp **PyTorch CUDA**, lớp kế thừa **Ultralytics Trainer**, cấu hình **YAML** quản lý thí nghiệm, và bộ kiểm thử tự động **pytest**.
  - **How:** Nhóm tự xây bộ nạp dữ liệu an toàn cho Windows (chạy liên tục gần 8 giờ không lỗi), viết bộ chọn trọng số ưu tiên quả bóng (`best_ball.pt`) có chốt bảo vệ lớp cầu thủ, khóa cứng tập Test chỉ chấm một lần, và kiểm chứng toàn bộ bằng **18/18 bài test tự động** trước khi train.

---

### SLIDE 08 — VÒNG LẶP HUẤN LUYỆN (`E0 → E1 → E2`) (50 giây)

- **Hiển thị trên Slide:** Biểu đồ `01_training_curves_e1_vs_e2.png` + Bảng 5W gọn.
- **Lời thoại theo khung What – Why – When – Which – How:**
  - **What:** Vòng lặp thí nghiệm có kiểm soát đi qua 3 mốc nối tiếp: **E0** (dùng thẳng mô hình COCO chưa học sân bóng làm mốc nền) → **E1** (tinh chỉnh trên dữ liệu bóng đá ở cỡ ảnh chuẩn `640`) → **E2** (chỉ nâng độ phân giải đầu vào lên `1280`).
  - **Why:** Nguyên tắc cốt lõi là **mỗi vòng chỉ đổi đúng 1 yếu tố**, để biết chắc bước nhảy chất lượng đến từ việc học miền bóng đá hay đến từ việc tăng độ nét hình ảnh.
  - **When:** Áp dụng khi tinh chỉnh mô hình và ra quyết định nên dừng ở đâu hay nâng cấp gì tiếp theo.
  - **Which:** Quản lý tập trung bằng **YAML config**, huấn luyện với **Ultralytics YOLO**, bật **tính toán hỗn hợp (AMP)** và **gom lô gradient** để giữ độ ổn định như máy chủ lớn ngay trên GPU 8 GB.
  - **How:** Kết quả khẳng định hoàn toàn phân tích EDA: **E1** giúp mô hình học tốt miền bóng đá nhưng sớm **chạm trần bão hòa** ở cỡ `640`. Sang **E2 (`1280`)**, chỉ ngay vòng học đầu tiên hiệu năng phát hiện bóng đã ngang bằng toàn bộ quá trình huấn luyện của `640` và tiếp tục tăng đều tới **Epoch 28** — do hạn báo cáo nhóm dừng sạch tại đây và giữ nguyên điểm lưu để có thể học nối tiếp về sau.

---

### SLIDE 09 — GIÁM SÁT HUẤN LUYỆN (TRAINING MONITORING) *(SLIDE CHUYÊN SÂU)* (55 giây)

- **Hiển thị trên Slide:** Bảng điều khiển 4 biểu đồ thực tế `figures/slide_monitoring_dashboard.png` (Loss hội tụ, `best_ball.pt` vs `best.pt`, VRAM GPU, Person Guard & tốc độ) + Bảng 5W gọn.
- **Lời thoại theo khung What – Why – When – Which – How:**
  - **What:** Hệ thống **giám sát huấn luyện đa chiều** theo dõi đồng thời 4 nhóm tín hiệu sau mỗi epoch: **(1) độ hội tụ hàm mất mát**, **(2) điểm số riêng cho quả bóng để lưu checkpoint**, **(3) bộ nhớ GPU và tốc độ chạy**, và **(4) lớp bảo vệ độ chính xác cầu thủ cùng khả năng khôi phục khi dừng**.
  - **Why:** Một phiên train ảnh độ phân giải cao kéo dài nhiều giờ rất dễ rơi vào 4 bẫy: học vẹt (*overfit*), lưu nhầm trọng số do lớp người kéo điểm, tràn bộ nhớ GPU làm sập tiến trình, hoặc mất trắng công sức nếu cúp điện/ngắt máy.
  - **When:** Chạy tự động, liên tục ngay trong vòng lặp huấn luyện sau từng epoch từ lúc bắt đầu cho tới khi dừng.
  - **Which:** Kết hợp **Ultralytics Logger** (`results.csv`), **Callback tự viết (`BallCheckpointCallback`)** xuất tệp theo dõi riêng `ball_metrics.csv`, giám sát phần cứng qua **PyTorch CUDA Memory & `nvidia-smi`**, và lưu ngữ cảnh môi trường bằng **JSON/YAML**.
  - **How:** Như 4 biểu đồ thực tế của vòng **E2**: (a) Loss trên tập học và tập thẩm định cùng giảm song song → học thật, không overfit; (b) ở giai đoạn Ep 24–27, checkpoint mặc định bị lớp người kéo lệch nhưng **`best_ball.pt` vẫn giữ vững đúng đỉnh quả bóng**; (c) bộ nhớ GPU luôn nằm gọn vùng an toàn quanh 6 GB dưới trần 8 GB, tốc độ mỗi epoch đều đặn không tụt xung; (d) lớp cầu thủ giữ vững quanh mức ~98% vượt xa ngưỡng bảo vệ, kèm lưu định kỳ giúp dừng sạch và `--resume` bất cứ lúc nào.

---

### SLIDE 10 — KẾT QUẢ HELD-OUT TEST & ĐỐI CHIẾU BÀI BÁO GỐC (55 giây)

- **Hiển thị trên Slide:** Biểu đồ `02_ablation_e0_e1_e2_vs_paper.png` + Bảng đối chiếu gọn 4 dòng (FootAndBall, YOLOv8n 640, YOLOv8n 1200, **E2 YOLO26n 1280**) + Bảng 5W rút gọn.
- **Lời thoại theo khung What – Why – When – Which – How:**
  - **What:** Đánh giá chính thức **duy nhất 1 lần** trên tập **Held-Out Test độc lập** (`2,692` ảnh thuộc các trận đấu mô hình chưa từng thấy) và đối chiếu trực tiếp 1–1 với các mốc trong bài báo gốc **Moutselos & Maglogiannis (2023)**.
  - **Why:** Tập Validation đã được dùng để chọn mô hình và ngưỡng tin cậy; chỉ có tập Test hoàn toàn độc lập mới phản ánh trung thực năng lực ứng dụng thực tế ngoài đời.
  - **When:** Thực hiện ở bước cuối cùng, sau khi đã đóng băng hoàn toàn trọng số mô hình và khóa cứng ngưỡng tin cậy bóng từ Validation.
  - **Which:** Sử dụng bộ công cụ đánh giá thống nhất tự xây **`evaluate.py`** đo đồng thời cả chỉ số chuẩn bài báo (`AP11`, `COCO mAP`) lẫn chỉ số thực tế theo tâm bóng (`Center Recall r=5px`) và mức báo nhầm trên ảnh không bóng.
  - **How:** Dù gọn nhẹ hơn khoảng **20.5% số tham số** (`2.39M` so với `3.01M`) và mới huấn luyện một nửa số vòng (`28` so với `56`), mô hình chốt **E2** vẫn vượt toàn diện mốc mạnh nhất `YOLOv8n @ 1200` của bài báo: **Ball AP11 đạt `0.6301`** (vượt `+0.094`), **Recall bắt đúng tâm bóng đạt `74.67%`** (vượt gần 4 điểm %), độ chính xác cầu thủ nhỉnh hơn và tốc độ thực đo đạt **`~33.5 FPS`**. Kết quả giữa Validation và Test gần như trùng khớp và ổn định trên tất cả các giải đấu lớn.

---

### SLIDE 11 — DEMO TRỰC QUAN: TRƯỚC (`E0`) VS SAU (`E2 FINAL`) (50 giây)

- **Hiển thị trên Slide:** Lưới **2×2 phủ kín màn hình** đối chiếu trực tiếp `E0 (trái)` vs `E2 (phải)` trên 4 tình huống thực tế + Dải tóm tắt 5W siêu gọn.
- **Lời thoại theo khung What – Why – When – Which – How:**
  - **What:** Kiểm chứng định tính bằng mắt thường giữa mô hình gốc chưa tinh chỉnh (**E0**) và mô hình hoàn thiện (**E2**, gọn chỉ **5.3 MB**) trên 4 tình huống khó nhất của trận bóng.
  - **Why:** Bảng điểm định lượng đôi khi chưa thể hiện hết cảm giác sử dụng thực tế — nhìn thẳng vào hình giúp thấy rõ mô hình cải thiện những ca khó ra sao.
  - **When:** Ở bước nghiệm thu chất lượng mô hình và trình diễn cho người dùng cuối / giảng viên.
  - **Which:** Dùng **Ultralytics Inference** chạy suy luận, kết hợp **OpenCV** và **Pillow** vẽ khung dự đoán và ô phóng to `4×` ngay vùng quả bóng.
  - **How:** Trên 4 khung hình thực tế: (1) Góc rộng Full HD bóng rất nhỏ — E0 bỏ sót còn E2 bắt trúng bóng và đủ cầu thủ; (2) Bóng dính sát chân cầu thủ — E0 mất dấu còn E2 tách sạch cả người lẫn bóng; (3) Bóng sút căng bị nhòe chuyển động kèm thủ môn bay ngang — E0 sót cả hai còn E2 bắt trọn; (4) Khung hình không có bóng — E0 báo nhầm chấm phạt đền trắng còn E2 sạch tuyệt đối.

---

### SLIDE 12 — PHÂN TÍCH LỖI THEO LÁT CẮT (SLICE ERROR ANALYSIS) (45 giây)

- **Hiển thị trên Slide:** Biểu đồ `03_slice_improvement_e0_e1_e2.png` + Bảng 5W gọn.
- **Lời thoại theo khung What – Why – When – Which – How:**
  - **What:** Chia nhỏ hiệu năng phát hiện bóng theo **7 trục tình huống cụ thể**: mức độ bóng dính cầu thủ, kích thước bóng, độ phân giải khung hình, góc máy quay trực tiếp hay quay chậm, vị trí gần biên và mật độ người trên sân.
  - **Why:** Một con số trung bình toàn tập có thể che giấu điểm yếu cục bộ — tách theo lát cắt giúp trả lời chính xác mô hình đang mạnh ở đâu và còn vướng ở đâu.
  - **When:** Thực hiện sau mỗi vòng đánh giá trên tập Validation để hoạch định hướng tối ưu cho vòng tiếp theo.
  - **Which:** Kết nối đầu ra dự đoán với thẻ tình huống **`image_tags.csv`** bằng **Pandas** và vẽ biểu đồ so sánh bằng **Matplotlib**.
  - **How:** Nâng độ phân giải ở E2 kéo đồng đều mọi tình huống: ảnh Full HD gần bắt kịp ảnh HD, bóng siêu nhỏ đạt độ chính xác cao. Đáng chú ý, bóng bị cầu thủ che nặng đã cải thiện rất mạnh (tăng gần **19 lần** so với mốc gốc), nhưng vẫn chiếm hơn một nửa tổng số lỗi bỏ sót — chỉ rõ đích ngắm ưu tiên cho đợt tối ưu tiếp theo.

---

### SLIDE 13 — SOI LỖI TRỰC QUAN (ERROR GALLERY) & HẠN CHẾ (45 giây)

- **Hiển thị trên Slide:** Lưới 4 ảnh phóng to `4×` `figures/ch5_fig_e2_error_gallery_2x2.jpg` + Bảng 5W gọn.
- **Lời thoại theo khung What – Why – When – Which – How:**
  - **What:** Bộ sưu tập ảnh lỗi điển hình kèm phóng to vùng dự đoán (*Error Gallery*) và tổng kết trung thực các giới hạn hiện tại của hệ thống.
  - **Why:** Không phải lỗi nào trên giấy cũng do mô hình kém — cần phân biệt rạch ròi giữa **lỗi nhận nhầm thật**, **sự khắt khe của thước đo** và **nhiễu từ nhãn gốc**.
  - **When:** Trước khi viết phần thảo luận hạn chế và đề xuất giải pháp khắc phục trong báo cáo & hệ thống sản phẩm.
  - **Which:** Module tự xuất **Error Gallery** viết bằng **OpenCV** và **Pillow**, tự động cắt và phóng to các ca báo nhầm và bỏ sót có độ tự tin cao nhất.
  - **How:** Soi 4 tình huống mẫu cho thấy: lỗi thật chủ yếu là **nhầm găng tay trắng thủ môn hoặc bàn tay mờ sát cỏ**; một số pha bóng cận cảnh lớn thực tế mô hình đã bắt rất khít nhưng bị thước đo bán kính tâm chặt đánh trượt; thậm chí có khung hình nhãn gốc bị gắn sót bóng nhưng mô hình vẫn phát hiện đúng. Về hạn chế, mô hình hiện mới chạy đơn khung hình rời (chưa tận dụng ngữ cảnh liên tiếp theo thời gian), mới dừng ở Epoch 28 và đang gộp chung mọi người trên sân thành một lớp.

---

### SLIDE 14 — KẾT LUẬN & LỘ TRÌNH MỞ RỘNG (40 giây)

- **Hiển thị trên Slide:** 4 thẻ thành quả chốt (`Ball AP11: 0.6301`, `Recall r=5px: 74.67%`, `Gọn nhẹ hơn 20.5%`, `~33.5 FPS`) + Lộ trình 3 chặng (gắn rõ công cụ **Which** & cách làm **How**).
- **Lời thoại:**
  > "Tóm lại, Nhóm 8 đã xây dựng hoàn chỉnh một quy trình Học sâu sạch, không rò rỉ dữ liệu, có hệ thống giám sát huấn luyện bài bản trên GPU 8 GB, và đạt kết quả vượt mốc bài báo gốc với mô hình gọn nhẹ hơn và chạy mượt trên 33 khung hình/giây.
  >
  > Lộ trình phát triển tiếp theo gồm 3 chặng rõ ràng:
  > - **Chặng 1 (Tối ưu mô hình):** Chạy nối tiếp (`--resume`) nốt các vòng còn lại của E2 và thử điều chỉnh phép biến đổi ảnh nhẹ hơn để xử lý sâu lỗi bóng dính chân cầu thủ.
  > - **Chặng 2 (Đóng gói triển khai):** Xuất mô hình sang **ONNX / TensorRT** để tăng tốc suy luận và tích hợp dịch vụ web bằng **FastAPI** kết nối giao diện người dùng.
  > - **Chặng 3 (Mở rộng sang Video — Task 2 đến 5):** Gắn thuật toán theo dõi **ByteTrack kết hợp bộ lọc Kalman** — đây chính là lời giải tự nhiên nhất để lọc sạch lỗi nhận nhầm găng tay ở từng khung rời và nội suy bóng khi bị khuất thoáng qua, tiến tới phân đội và thống kê chiến thuật tự động.
  >
  > Em xin cảm ơn thầy/cô và các bạn đã lắng nghe, nhóm rất mong nhận được câu hỏi và góp ý ạ!"

---

## PHỤ LỤC: 6 CÂU HỎI PHẢN BIỆN DỰ KIẾN (GỢI Ý TRẢ LỜI NGẮN GỌN, ĐÚNG BẢN CHẤT)

1. **Hỏi:** *Tại sao lại dùng YOLO26n mà không dùng YOLOv8n giống bài báo hay các model nặng hơn?*
   - **Đáp:** Backbone của YOLO26n đã pretrained tốt trên COCO, gọn nhẹ hơn khoảng 20% tham số so với YOLOv8n nhưng có thêm cơ chế dự đoán trực tiếp NMS-Free và ưu tiên vật thể nhỏ (STAL) — khớp trực tiếp hai điểm khó nhất của dữ liệu là bóng nhỏ và bóng dính chân cầu thủ. Với GPU laptop 8 GB, chọn phiên bản nano giúp chạy được ảnh độ phân giải cao `1280` ổn định và vẫn đạt trên 33 FPS.
2. **Hỏi:** *Nhóm giám sát quá trình train bằng cách nào để chắc chắn mô hình không bị overfit hay lưu nhầm trọng số?*
   - **Đáp:** Nhóm theo dõi 4 nhóm tín hiệu song song sau mỗi epoch qua Ultralytics Logger và `BallCheckpointCallback` tự viết: đối chiếu Loss trên tập học và tập thẩm định (cả hai cùng giảm đều), tách riêng file `best_ball.pt` để lớp cầu thủ không kéo lệch điểm quả bóng (thực tế đã phát huy tác dụng rõ ở Ep 24–27), giữ chốt bảo vệ độ chính xác cầu thủ, và giám sát VRAM luôn nằm dưới ngưỡng an toàn của GPU 8 GB.
3. **Hỏi:** *Vì sao E2 mới dừng ở Epoch 28/80? Liệu có đáng tin không?*
   - **Đáp:** Dừng sạch do giới hạn thời gian làm báo cáo vì ảnh `1280` tốn gần 10 phút mỗi epoch, và toàn bộ trạng thái đã được lưu để có thể chạy nối tiếp (`--resume`). Ngay tại Epoch 28 — tức là mức **cận dưới** khi mô hình vẫn còn dư địa tăng tiếp — E2 đã vượt toàn diện mốc mạnh nhất của bài báo gốc trên tập Test độc lập.
4. **Hỏi:** *Tại sao nhóm phải tách ngưỡng tin cậy riêng cho quả bóng mà không dùng chung một ngưỡng?*
   - **Đáp:** Quả bóng nhỏ và hay bị mờ nên điểm tự tin tự nhiên thấp hơn cầu thủ rất nhiều. Nhóm quét tìm ngưỡng tối ưu riêng cho bóng chỉ trên tập Validation rồi **khóa cứng** sang tập Test để vừa giữ được nhiều bóng thật, vừa kiểm soát chặt lỗi báo nhầm trên khung hình không bóng, tuyệt đối không rò rỉ tập Test.
5. **Hỏi:** *Lỗi nhận nhầm găng tay trắng thủ môn và bóng dính chân cầu thủ sẽ giải quyết tiếp ra sao?*
   - **Đáp:** Có hai hướng bổ trợ nhau: (1) ở mức phát hiện từng ảnh, tiếp tục train nối tiếp E2 và giảm bớt phép cắt ghép phóng đại mạnh để bảo toàn bóng nhỏ dính chân; (2) ở mức hệ thống video (Task 2), gắn thuật toán theo dõi **ByteTrack + Kalman** sẽ tự động loại bỏ các điểm báo nhầm xuất hiện thoáng qua 1–2 khung hình (như găng tay) dựa trên quỹ đạo mượt của quả bóng thật.
6. **Hỏi:** *Có đảm bảo 100% không bị rò rỉ dữ liệu giữa tập học và tập thi không?*
   - **Đáp:** Đảm bảo tuyệt đối ở 3 tầng: (1) kiểm toán tự động xác nhận 0 trận đấu trùng lặp giữa 3 tập; (2) lọc trùng ảnh chỉ chạy nội bộ trong tập học; (3) tập Test bị khóa bằng cờ bảo vệ trong mã đánh giá và chỉ chấm duy nhất 1 lần sau khi chốt xong mọi tham số từ Validation.
