---
title: Sườn Báo Cáo Đồ Án (Word Report Outline) — Môn Học sâu (CNS_CS1)
course: "[012012710502] - Học sâu - CNS_CS1"
group: "Nhóm 8"
topic: "Object Detection — Football Analysis System"
source_of_truth: "modeling/docs/REPORT.md (v1.0.0), modeling/docs/pipelines/{experiment,evaluation}.md"
updated: 2026-12-01
---

# SƯỜN BÁO CÁO WORD — `OUTLINE_REPORT.md`

> **Mục đích file này:** Chuyển hóa toàn bộ nội dung kỹ thuật đã kiểm chứng trong `REPORT.md`, `experiment.md`, `evaluation.md` thành **dàn ý báo cáo Word 7 chương** bám sát **10 mục đăng ký đề tài (A1)** và **7 tiêu chí chấm điểm báo cáo (A3)** của môn **[012012710502] - Học sâu - CNS_CS1**, đi theo mạch kỹ thuật tự nhiên: **Bài toán thực tế → Thiết kế hệ thống → Dữ liệu → Mô hình & Training Loop → Thực nghiệm & So sánh Baseline → Hướng dẫn chạy & Demo → Kết luận**.

---

## PHẦN 0 — CÁC ĐIỂM CẦN CHỈNH SỬA SO VỚI KHUNG MẪU & BẢN NHÁP CHƯƠNG 1

*(Rà soát nhanh trước khi dàn trang Word để tránh bị giảng viên hỏi vặn hoặc lệch số liệu với code thật)*

| # | Điểm đang lệch ở bản nháp / khung mẫu | Cách chỉnh cho khớp 100% dự án thật (`REPORT.md`) |
| :-: | :--- | :--- |
| **1** | Nháp Ch.1 ghi *"Hướng chính: tự động hóa, realtime"* | Sửa thành: **Hướng chính: Tự động hoá (xử lý offline video truyền hình)**; đồng thời bổ sung kết quả thực nghiệm rằng mô hình chốt E2 @ `1280` đạt **`17.91 ms` inference / `29.89 ms` end-to-end (~33.5 FPS)** trên RTX 4060 Laptop — có **tiềm năng mở rộng sang gần realtime**. Không cam kết hard-realtime khi chưa có pipeline streaming. |
| **2** | Nháp Ch.1 còn thiếu các mục A1 yêu cầu (Phạm vi, Sản phẩm, Đánh giá, Kế hoạch & Rủi ro) | Bổ sung đủ mục **1.2.5 → 1.2.8** để Chương 1 phủ trọn **10/10 mục A1**. |
| **3** | Khung mẫu Ch.2 liệt kê `Image / Pixel / RGB`, `CNN`, `NMS` chung chung | Ở môn Học sâu, bỏ giải thích sơ đẳng `Image/Pixel/RGB`; thay bằng trọng tâm của đồ án: **Small Object Detection & Stride P3/P2**, **Anchor-free One-Stage**, **NMS truyền thống vs NMS-free End-to-End của YOLO26 (`end2end=True`) + STAL + MuSGD**, và hệ **Metric đặc thù bóng đá (`AP11`, `COCO mAP`, `Center-Distance r=5px/10px`, `0-ball FP/img`)**. |
| **4** | Khung mẫu Ch.3 ghi 4 class (`Player, Ball, Referee, Goalkeeper`) | **Sửa cứng thành 2 class (`0: ball`, `1: person`)** đúng theo `SoccerNet_v3_H250` (giải thích `person` gộp 7 loại người từ SoccerNet-v3; chỉ gắn bóng trong cuộc). |
| **5** | Khung mẫu Ch.4 ghi baseline `YOLO11n` và bước hậu xử lý `NMS` | **Sửa thành `YOLO26n`** (`ultralytics 8.4.215`, `2.39M` fused params, NMS-free `end2end=True`, `agnostic_nms=False` để không xóa `47.3%` bóng chồng lấn người). |
| **6** | Khung mẫu Ch.6 dùng tên file giả `train.py / predict.py / dataset/` | Sửa theo đúng cấu trúc repo thật: `modeling/scripts/{prepare_data,run_eda,smoke_train,train,evaluate}.py`, `modeling/configs/`, `modeling/models/final_e2_yolo26n_1280_ep28_best_ball.pt`. |
| **7** | Yêu cầu A3 có mục **Demo** | Hiện đã có ảnh mẫu GT, ảnh `val_batch*_pred.jpg` của E1 và Error Gallery. Cần chèn ảnh dự đoán trực quan của **E2 (`best_ball.pt`)** vào **Mục 5.5 (Demo)** (gợi ý chạy thêm 1 lệnh predict xuất 4–6 ảnh/1 clip ngắn minh họa cho đẹp khi thuyết trình). |

---

## PHẦN MỞ ĐẦU (TRANG BÌA → DANH MỤC)

### 1. Trang bìa (Cover Page)
- Tên trường / Khoa / Bộ môn
- Môn học: **`[012012710502] - Học sâu - CNS_CS1`**
- **Tên đề tài:** *Xây dựng hệ thống phân tích trận bóng đá từ video truyền hình bằng thị giác máy tính; hoàn thành tối thiểu: mô hình Object Detection cầu thủ và bóng*
- **Chủ đề (Topic):** Object Detection (`ball` & `person`)
- **Nhóm thực hiện:** Nhóm 8 *(điền danh sách thành viên + MSSV + phân công)*
- Giảng viên hướng dẫn · Học kỳ / Năm học

### 2. Lời cảm ơn *(tùy chọn theo mẫu trường, ngắn gọn 4–6 dòng)*

### 3. Tóm tắt (Abstract — khoảng 200–250 chữ)
- **Bối cảnh & Vấn đề:** Phân tích video bóng đá thủ công tốn thời gian; bước nền tảng bắt buộc là phát hiện chính xác cầu thủ (`person`) và quả bóng (`ball`) — trong đó quả bóng cực nhỏ (`median 16.8 px`), nhòe chuyển động và `47.3%` chồng lấn với cầu thủ.
- **Dữ liệu & Phương pháp:** Sử dụng dataset chuẩn `SoccerNet_v3_H250` (`19,786` ảnh, `399` trận, chia theo trận `0` rò rỉ), thực hiện audit/EDA chuyên sâu, tiền xử lý zero-copy (loại `10` ảnh trùng MD5 trên train), xây dựng vòng lặp huấn luyện có kiểm soát trên kiến trúc **YOLO26n** (`2.39M` tham số fused, NMS-free, STAL, `MuSGD`, `nbs=64`) kết hợp `WindowsSafeDetectionTrainer` và cơ chế lưu checkpoint ưu tiên quả banh (`best_ball.pt`).
- **Kết quả chính:** Trên tập Held-Out Test (`2,692` ảnh, chấm 1 lần duy nhất tại ngưỡng Validation `conf_ball*=0.20`), mô hình chốt **E2 (`YOLO26n @ 1280`, dừng sạch tại Epoch 28/80)** đạt **`Ball AP11 = 0.6301`**, **`Ball AP@0.5 = 0.6305`**, **`Ball COCO mAP = 0.2745`**, **`Ball Center Recall (r=5px) = 74.67%`**, **`Person COCO mAP = 0.7123`**, tốc độ **`~33.5 FPS`** (`17.91 ms` inference) trên RTX 4060 Laptop — vượt toàn diện Baseline zero-shot **E0** (`Ball AP@0.5 = 0.1843`), mô hình fine-tune **E1 @ 640** (`0.4816`) và mốc mạnh nhất **`YOLOv8n @ 1200`** của Moutselos & Maglogiannis (2023) (`Ball AP11 = 0.5361`, `COCO mAP = 0.2362`, `R@5px = 70.7%`) dù ít hơn `20.5%` tham số.
- **Từ khóa:** *Object Detection, Football Analysis, Small Object Detection, YOLO26, SoccerNet_v3_H250, Deep Learning.*

### 4. Mục lục · Danh mục hình ảnh · Danh mục bảng biểu
*(Word tự động generate bằng Insert → Table of Contents / Table of Figures)*

### 5. Danh mục từ viết tắt (Abbreviations)
| Từ viết tắt | Ý nghĩa đầy đủ |
| :--- | :--- |
| AI / CV / DL | Artificial Intelligence / Computer Vision / Deep Learning |
| AP / AP11 / mAP | Average Precision / 11-point AP (IoU > 0.5) / mean Average Precision |
| AMP | Automatic Mixed Precision (FP16/FP32) |
| EDA | Exploratory Data Analysis |
| FPN | Feature Pyramid Network (các tầng P2, P3, P4, P5) |
| FPS | Frames Per Second |
| FN / FP / TP | False Negative / False Positive / True Positive |
| GT | Ground Truth |
| IoA / IoU | Intersection over Area / Intersection over Union |
| NBS | Nominal Batch Size (`nbs=64` cho gradient accumulation) |
| NMS | Non-Maximum Suppression |
| STAL | Small-Target-Aware Label Assignment (trong YOLO26) |

---

# CHƯƠNG 1: YÊU CẦU NGHIỆP VỤ VÀ ĐỊNH NGHĨA BÀI TOÁN (BUSINESS REQUIREMENT & PROBLEM DEFINITION)

> **Đáp ứng:** Yêu cầu **A1 (đủ 10 mục)** và tiêu chí **A3 #1 (Báo cáo vấn đề và phạm vi)**.
> **Nguồn chép số liệu:** `modeling/docs/REPORT.md` Mục 1 & Mục 2.

## 1.1 Yêu cầu nghiệp vụ (Business Requirement)
- **1.1.1 Khái niệm & vai trò của Business Requirement:** Giữ nguyên đoạn bạn đã viết trong nháp.
- **1.1.2 Bối cảnh nghiệp vụ:** HLV và chuyên viên phân tích (analyst) cần bóc tách băng hình trận đấu sau mỗi vòng đấu để rút kinh nghiệm chiến thuật; thao tác thủ công tốn nhiều giờ/trận.
- **1.1.3 Quy trình hiện tại:** *Quay trận → cắt và gắn thẻ (tag) clip thủ công bằng phần mềm → vẽ chú thích chiến thuật → trình bày cho đội bóng (chu kỳ lặp theo tuần).*
- **1.1.4 Đối tượng sử dụng & Khó khăn hiện tại (A1 mục 3):**
  - *Người sử dụng:* Huấn luyện viên (Coach), chuyên viên phân tích video (Video Analyst), cầu thủ (nhận phản hồi), ban quản lý CLB.
  - *Khó khăn (Pain points):* Gắn thẻ thủ công tốn thời gian; phần mềm thương mại (Hudl, Catapult, Veo) chi phí cao; thiếu dữ liệu tọa độ tự động; công cụ phân mảnh.
  - *Điều quan trọng nhất & Ngoại lệ thực tế:* Biết **ai và bóng ở đâu** trong từng khung hình; ngoại lệ gồm bóng rất nhỏ/bay nhanh/nhòe chuyển động/bị che bởi cầu thủ, nhiều cầu thủ đứng sát nhau, đa dạng góc máy (live vs replay) và độ phân giải (`720p`/`1080p`).
- **1.1.5 Mong muốn & Tài nguyên đầu vào được cung cấp:** Hệ thống hỗ trợ phân tích trận bóng đá tự động chi phí thấp (chỉ hỗ trợ ra quyết định, không thay thế HLV); đầu vào cung cấp là dataset `SoccerNet_v3_H250`.

## 1.2 Định nghĩa bài toán (Problem Definition)
- **1.2.1 Tên đề tài (A1 mục 1):** *Xây dựng hệ thống phân tích trận bóng đá từ video truyền hình bằng thị giác máy tính; hoàn thành tối thiểu: mô hình Object Detection cầu thủ và bóng.*
- **1.2.2 Hướng nghiên cứu chính (A1 mục 2):** **Tự động hoá (Automation — xử lý offline trên video/khung hình truyền hình)**, kết hợp thiết kế mô hình gọn nhẹ hướng tới **khả năng mở rộng gần realtime** (~33.5 FPS thực đo).
- **1.2.3 Phân rã bài toán thành các ML Task & Sơ đồ luồng tổng thể:**
  - Chèn **Bảng 5 bài toán** bạn đã làm (`Task 1: Object Detection [BẮT BUỘC]` → `Task 2: Multi-Object Tracking`, `Task 3: Team Assignment`, `Task 4: Pitch Mapping`, `Task 5: Analytics` `[MỞ RỘNG]`).
  - Chèn **Sơ đồ Use Case / Luồng phát triển Task** (từ Mermaid ở `REPORT.md` mục 2).
  - Nêu rõ *Input* (ảnh/frame RGB `1280×720` hoặc `1920×1080`) và *Output* (`[x1, y1, x2, y2, class ∈ {ball, person}, confidence]`).
- **1.2.4 Mục tiêu dự án & Tiêu chí thành công (A1 mục 4 & 9):**
  - *Mục tiêu tổng thể:* Đặt nền móng hệ thống phân tích bóng đá tự động từ video truyền hình.
  - *Mục tiêu tối thiểu bắt buộc (Task 1):* Huấn luyện mô hình phát hiện tốt cả `ball` và `person`, trong đó `ball` là lớp quyết định.
  - *Tiêu chí đánh giá định lượng (chốt sau Baseline E0 và đối chiếu Paper Table I):*
    1. Vượt rõ rệt Baseline zero-shot E0 (`Ball AP@0.5 = 0.1843`, `Center r=5px Recall = 23.08%`, `Person AP@0.5 = 0.8607`).
    2. Cạnh tranh/vượt mốc mạnh nhất của bài báo gốc Moutselos & Maglogiannis (2023) — `YOLOv8n @ 1200` trên tập Test (`Ball AP11 >= 0.5361`, `Ball COCO mAP >= 0.2362`, `Ball Center r=5px Recall >= 0.707`, `Person COCO mAP >= 0.7025`).
    3. Tách rõ quy trình đánh giá Validation vs Test (chỉ chấm Test 1 lần cuối), có phân tích lỗi theo lát cắt và sản phẩm demo/mã nguồn tái lập được.
- **1.2.5 Phạm vi thực hiện — Bắt buộc vs Mở rộng (A1 mục 6):**
  - Chèn bảng đối chiếu trực quan để người chấm thấy nhóm **chủ động giới hạn phạm vi có cơ sở** (do dữ liệu `SoccerNet_v3_H250` là ảnh tĩnh rời, không có Track ID hay keypoint sân):

  | Thành phần / Bài toán | Phạm vi đồ án | Trạng thái | Lý do giới hạn |
  | :--- | :--- | :---: | :--- |
  | Audit, EDA & Tiền xử lý `SoccerNet_v3_H250` | **Bắt buộc** | ✅ Hoàn thành | Đảm bảo chất lượng dữ liệu, 0 leakage |
  | **Task 1: Object Detection (`ball`, `person`)** | **Bắt buộc** | ✅ Hoàn thành | Nền tảng sống còn; dữ liệu có nhãn bbox 2D |
  | Đánh giá Baseline E0, Ablation E1–E2, Test 1 lần, Error Analysis | **Bắt buộc** | ✅ Hoàn thành | Chứng minh cải tiến định lượng |
  | Task 2–5: Tracking, Team, Pitch Mapping, Tactical Analytics | Mở rộng | ⏳ Hướng phát triển | Dataset hiện là ảnh rời, không có ID/keypoint |

- **1.2.6 Sản phẩm bàn giao dự kiến (A1 mục 8):**
  - Bộ trọng số mô hình chốt (`final_e2_yolo26n_1280_ep28_best_ball.pt`, `5.31 MB`) + `model_metadata.json`.
  - Mã nguồn pipeline chuẩn hóa (`modeling/src/`, `modeling/scripts/`, `modeling/configs/`, 18 unit tests).
  - Bộ dữ liệu mẫu minh họa + biểu đồ EDA/Training/Benchmark/Error Gallery.
  - Tài liệu kỹ thuật đầy đủ (`REPORT.md`, `experiment.md`, `evaluation.md`, `README.md`) & demo suy luận.
- **1.2.7 Kế hoạch thực hiện, Ràng buộc & Quản lý rủi ro (A1 mục 10):**
  - *Phân công & Mốc hoàn thành:* `[Nhóm 8 điền tên thành viên & lịch theo tuần]`.
  - *Ràng buộc kỹ thuật:* Chỉ dùng pretrained tổng quát COCO (không dùng weights bóng đá bên thứ ba); không tune trên tập Test; tuân thủ giấy phép `CC BY 4.0`; tối ưu vận hành trên GPU giới hạn (RTX 4060 Laptop 8 GB VRAM / 15.19 GB RAM & tương thích Colab).
  - *Bảng rủi ro và phương án xử lý:* Chép gọn **Bảng 9 rủi ro** từ `REPORT.md` mục 2 (ôm nhiều task, bóng quá nhỏ ở 640, rò rỉ trận, nhiễu nhãn chuyển đổi, CC BY 4.0, gộp class `person`, đồng bộ Local↔Colab, OOM/RAM Windows, thời gian train dài).

---

# CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ NGHIÊN CỨU LIÊN QUAN (BACKGROUND & RELATED WORK)

> **Lưu ý viết gọn, đúng trọng tâm môn Học sâu:** Chỉ giải thích khái niệm **thực sự xuất hiện trong thiết kế & đánh giá của đồ án**, không viết lan man kiến thức nhập môn.
> **Nguồn chép số liệu:** `REPORT.md` Mục 3 & Mục 7.1.

## 2.1 Bài toán Object Detection & Thách thức Vật thể nhỏ (Small Object Detection)
- Phân biệt Object Detection (vị trí `bbox` + phân loại `class` + độ tin cậy `conf`) với Image Classification.
- Kiến trúc Detector hiện đại: **Two-stage** (Faster R-CNN) vs **One-stage Anchor-free** (họ YOLO, RT-DETR) gồm 3 khối **Backbone → Neck (FPN/PAN đa tỷ lệ) → Detection Head**.
- **Nút thắt Stride & Vật thể nhỏ (liên kết trực tiếp sang EDA Chương 3):**
  - Mạng phát hiện chuẩn lấy đặc trưng ở các tầng `P3 (stride 8)`, `P4 (stride 16)`, `P5 (stride 32)`. Khi quả bóng sau letterbox nhỏ hơn `8 px`, đối tượng co lại chưa tới 1 ô lưới của tầng `P3` → mất tín hiệu đặc trưng (giải thích lý do tăng `imgsz` và tiềm năng head `P2 stride 4`).
- **Transfer Learning & Fine-tuning:** Khởi tạo từ trọng số COCO (có sẵn `person` và `sports ball`) và tinh chỉnh toàn mạng để thu hẹp *domain gap* sang bóng đá truyền hình.

## 2.2 Kiến trúc YOLO26 & Cơ chế Học đặc thù cho Vật nhỏ
- **NMS truyền thống vs NMS-free End-to-End (`end2end=True`):**
  - Nhược điểm của NMS truyền thống (và rủi ro `agnostic_nms=True` xóa mất bóng khi `47.3%` bóng chồng lấn cầu thủ).
  - YOLO26 sử dụng đầu phát hiện **Dual-label Assignment (`E2EDetectLoss = one2many topk=10 + one2one topk=1`)** cho phép suy luận trực tiếp không cần NMS hậu kỳ, bỏ DFL (`reg_max=1`), dùng tổng hợp `box_loss (CIoU) + cls_loss (BCE) + l1_loss`.
- **STAL (Small-Target-Aware Label Assignment):** Cơ chế nới sàn kích thước GT box nhỏ hơn `stride_val` (`16 px` trên `P3/P4/P5`) trong `TaskAlignedAssigner` giúp quả bóng nhỏ vẫn có ứng viên dương ổn định khi huấn luyện.
- **Optimizer `MuSGD` & Gradient Accumulation (`nbs`):** Kết hợp cập nhật kiểu Muon (cho ma trận trọng số 2D) và SGD; kỹ thuật cộng dồn gradient theo `nbs=64` giúp giữ nguyên effective batch size khi giảm micro-batch do VRAM hạn chế.

## 2.3 Hệ thống Chỉ số Đánh giá (Evaluation Metrics)
- **IoU, Precision, Recall, F1-Score** và đánh đổi theo ngưỡng tin cậy (`confidence threshold`).
- **AP@0.5 (COCO 101-point), AP@0.5:0.95 (COCO mAP) và AP11 (11-point IoU > 0.5):** Giải thích vì sao đồ án tính cả `AP11` (để đối chiếu trực tiếp 1-1 với Table I của Moutselos & Maglogiannis 2023) lẫn `COCO mAP` (đánh giá độ khít box).
- **Metric đặc thù cho quả bóng:**
  - **Center-Distance Precision / Recall / F1 (`r = 5 px` & `r = 10 px`):** Với bóng nhỏ `10–16 px`, lệch 2–3 px làm sập IoU nhưng tâm vẫn chính xác cho tracking; ngược lại nêu rõ nhược điểm của `r = 5 px` trên bóng cận cảnh siêu lớn (`50–200 px`).
  - **0-Ball False Positive Rate (`FP/img` trên nhóm ảnh không có bóng):** Chống mô hình ảo giác bóng khi bóng ngoài khung hình.
- **Hiệu năng suy luận:** Latency (`infer_ms`, `total_ms`, `p95_total_ms`) và FPS ở `batch=1`.

## 2.4 Các nghiên cứu & dự án liên quan (Related Work)
- **2.4.1 SoccerNet-v3 (2022):** Tập nguồn gốc (`33,986` ảnh, 7 nhóm người + bóng), quy trình gắn nhãn thủ công bởi 83 sinh viên.
- **2.4.2 SoccerNet-Tracking (2022):** Bài toán mở rộng theo dõi đa đối tượng, nêu thách thức motion blur & occlusion.
- **2.4.3 Moutselos & Maglogiannis (2023) — *Setting a Baseline for long-shot real-time Player and Ball detection* (Nghiên cứu đối chiếu chính):**
  - Tóm tắt cách tạo `SoccerNet_v3_H250`, so sánh **FootAndBall** (train from scratch, `0.20M` params) vs **YOLOv8n** (COCO fine-tune `640` & `1200`, `3.01M` params).
  - Chèn **Bảng kết quả gốc Table I (trên tập Test)** từ `REPORT.md` mục 3.3 để làm mốc đối chiếu trực tiếp ở Chương 5.
  - Bài học kế thừa: tăng độ phân giải cứu bóng rõ rệt; đánh giá công bằng cùng code/metric/`batch=1`.
- **2.4.4 Football-PitchVision (Repo tham khảo kiến trúc mở rộng):** Minh họa cách kết nối Detection → ByteTrack → phân đội KMeans → pitch mapping cho giai đoạn tương lai.

---

# CHƯƠNG 3: DỮ LIỆU VÀ KỸ THUẬT XỬ LÝ DỮ LIỆU (DATASET & DATA ENGINEERING)

> **Đáp ứng:** Yêu cầu **A1 mục 5 (Dữ liệu)** và tiêu chí **A3 #2 (Dữ liệu mẫu và mô tả)**.
> **Nguồn chép số liệu & hình ảnh:** `REPORT.md` Mục 6.1–6.4 + 7 hình trong `modeling/experiments/eda/plots/`.

## 3.1 Tổng quan & Thu thập dữ liệu (Data Collection & Data Feature)
- **Nguồn gốc, quy mô & bản quyền:** Bản gốc `SoccerNet_v3_H250` v1.0 trên Zenodo (DOI `10.5281/zenodo.7808511`, MD5 xác minh, giấy phép **CC BY 4.0** — ghi đầy đủ trích dẫn); giải thích lý do **không dùng** bản re-upload `chutso` trên Ultralytics Platform.
- **Đặc trưng dữ liệu (tóm tắt bảng 6.1.2 của `REPORT.md`):**
  - `19,786` ảnh tĩnh rời `.jpg` (100% RGB 3 kênh), `399` trận (`290 / 55 / 54`), 6 giải đấu châu Âu mùa 2014–2017.
  - `289,690` bounding box gồm **2 class:** `0: ball` (`15,502` box) và `1: person` (`274,188` box, gộp cầu thủ, thủ môn, trọng tài, staff).
  - Quy tắc nhãn (chỉ gắn bóng đang trong cuộc; không gắn khán giả/an ninh) & quy ước tên file phân biệt **Live (`60.8%`) vs Replay (`39.2%`)**.
- **Định dạng nhãn YOLO:** Ví dụ thực tế 1 dòng nhãn `.txt` quy đổi sang pixel `(x1, y1, x2, y2)`.
- **Ảnh dữ liệu mẫu minh họa (Bắt buộc theo A3):**
  - Chèn hình **`modeling/experiments/eda/plots/00_dataset_samples_with_boxes.jpg`** kèm giải thích 6 tình huống điển hình (live 1080p, bóng siêu nhỏ `6×6 px` sát biển LED, bóng nằm trong box người `IoA≈1.0`, cảnh đông 21 người, replay cận cảnh motion blur, mẫu âm 0-ball).

## 3.2 Kiểm toán & Làm sạch dữ liệu (Data Cleaning & Audit)
- Chèn **Bảng kết quả Audit 5 tiêu chí** từ `REPORT.md` mục 6.2:
  - `0` ảnh hỏng, `0` thiếu/thừa file nhãn, `0` lỗi format/toạ độ ngoài `[0,1]`, `0` file nhãn rỗng.
  - **`0` trận rò rỉ chéo split**, **`0` ảnh trùng MD5 chéo split**.
  - Phát hiện **`11` cặp trùng MD5 nội bộ (`10` ở `train`, `1` ở `valid`)** do frame live `_<idx>.jpg` và replay `_<idx>_0.jpg` giống hệt từng byte (giải thích chính xác chênh lệch của bản `chutso`).
- **Nguyên tắc xử lý:** Loại `10` bản sao dư trên `train` qua `exclude_train_md5_dups.txt`; **giữ nguyên `valid` (`2,726`) và `test` (`2,692`)** để bảo toàn so sánh 1-1 với paper gốc; **không xóa** `4,295` ảnh `0-ball` (`21.71%` mẫu âm hợp lệ) và không xóa box bóng nhỏ.

## 3.3 Phân tích Khám phá Dữ liệu (Exploratory Data Analysis — EDA)
*(Chèn chọn lọc các biểu đồ đắt giá nhất từ `modeling/experiments/eda/plots/`)*
- **3.3.1 Phân bố Split, Độ phân giải, Giải đấu & Live vs Replay:**
  - Chèn **`01_split_resolution_league.png`** + bảng tổng quan 3 split.
  - Nêu phát hiện **lệch phân bố giải đấu (Domain Shift)** trên `test` (`france_ligue-1` chỉ còn 1 trận = `1.71%`) — cơ sở để làm Shift Audit ở Chương 5.
- **3.3.2 Mất cân bằng lớp & Mật độ đối tượng:**
  - Chèn **`02_class_balance_counts.png`**: tỷ lệ `person : ball = 17.69 : 1`, trung vị `14` người/ảnh, `78.29%` ảnh có bóng (`15,502` bóng đủ lớn → chưa cần oversampling).
- **3.3.3 Phân bố kích thước Box & Kiểm chứng bộ lọc H250:**
  - Chèn **`03_box_size_by_resolution.png`**: `ball` median `16.76 px` (`14.9 px` ở 720p, `21.0 px` ở 1080p) vs `person` median height `84.45 px` (`~10.5%` H).
  - Nêu 3 hạn chế thực tế của bộ lọc cứng `H <= 250 px` (lệch tỷ lệ theo độ phân giải, `101` ảnh `0 person` cận cảnh bóng, `622` box người nằm ngang `w/h >= 2.5`).
- **3.3.4 Mô phỏng suy giảm kích thước `ball` dưới Letterbox Resize (Phát hiện định hướng kiến trúc #1):**
  - Chèn **`04_ball_scale_after_resize.png`** + **Bảng so sánh `imgsz = 640 / 960 / 1280`**:
    - Ở `640`: **`59.48%` bóng `< 8 px`** (dưới stride P3) → nút thắt sống còn.
    - Ở `1280`: chỉ còn **`2.47%` bóng `< 8 px`** (`0.00% < 4 px`) → cơ sở trực tiếp chọn **E2 (`1280`)** là thí nghiệm ưu tiên số 1.
- **3.3.5 Phân bố không gian & Chồng lấn `ball`–`person`:**
  - Chèn **`05_spatial_heatmaps.png`** và **`06_occlusion_and_outliers.png`**:
    - `47.32%` bóng chạm người (`31.30%` bị che nặng `IoA >= 0.5`, `15.93%` nằm gần trọn trong box người) → **bắt buộc `agnostic_nms = False`**.
    - Xuất file `image_tags.csv` (`19,786` dòng) làm đầu vào cho **Slice Error Analysis 7 trục** ở Chương 5.

## 3.4 Tiền xử lý & Chiến lược Chia tập (Data Preprocessing & Split)
- **Sơ đồ tổng thể Layer 6** (Mermaid từ `REPORT.md`).
- **Chia tập chống Data Leakage:** Kế thừa split theo trận (`290 / 55 / 54` trận) → sau khi loại `10` MD5 dups trên train thu được **`14,358` train / `2,726` valid / `2,692` test** (`19,776` ảnh).
- **Cơ chế Zero-Copy bảo vệ `data/raw/` bất biến:** Dùng **NTFS hardlink** (Windows) / **POSIX symlink** (Linux/Colab) tạo `data/processed/` (`0 MB` đĩa thêm, cô lập `.cache`).
- **Resize, Normalize & Augmentation:** Letterbox giữ tỷ lệ (`640` vs `1280`), chuẩn hóa `[0, 255] → [0, 1]` (khớp COCO pretrained); augmentation chỉ áp dụng cho `train` (`mosaic=1.0`, `close_mosaic=10`, `scale=0.5`, `fliplr=0.5`, `erasing=0.0`), tắt hoàn toàn ở `valid`/`test`.

---

# CHƯƠNG 4: PHƯƠNG PHÁP ĐỀ XUẤT VÀ THIẾT KẾ HỆ THỐNG (METHODOLOGY)

> **Đáp ứng:** Yêu cầu **A1 mục 7 (Phương pháp: Baseline và giải pháp dự kiến)**.
> **Nguồn chép số liệu:** `REPORT.md` Mục 7.1–7.2 & `experiment.md` Mục 1–3.

## 4.1 Tổng quan kiến trúc hệ thống & Luồng dữ liệu (System Overview & Tensor Flow)
- Sơ đồ kiến trúc tổng thể pipeline: `Raw Video/Frame (H×W×3 RGB)` → `Letterbox Resize & Normalize (B, 3, S, S)` → `YOLO26n (Backbone → FPN/PAN Neck → E2E Detect Head)` → `Class-Aware Postprocess (Tách ngưỡng conf_ball* = 0.20, conf_person = 0.25)` → `Bounding Boxes + Visualization`.
- Nêu rõ tính di động cấu hình (`modeling/src/utils/paths.py` + `configs/hardware/{local_rtx4060,colab}.yaml`) cho phép tái lập giống hệt giữa máy Local Windows và Google Colab.

## 4.2 Mô hình Baseline (E0) & Lý do lựa chọn
- **Baseline E0:** `yolo26n.pt` (COCO pretrained, zero-shot, `imgsz=640`, ánh xạ `32 → 0`, `0 → 1`).
- Lý do chọn: (1) thiết lập mốc đáy đo lợi ích fine-tune; (2) gọn nhẹ (`2.39M` fused params, `5.4 GFLOPs`) phù hợp GPU 8 GB VRAM; (3) có sẵn STAL và NMS-free end-to-end hợp bài toán bóng nhỏ chồng lấn người.

## 4.3 Chi tiết Kiến trúc, Loss, Optimizer & Scheduler (Đã kiểm chứng mã nguồn `ultralytics 8.4.215`)
- **Kiến trúc `yolo26n`:** `260` layers train / `121` layers fused, `2,504,580` params (`2,389,978` fused), `5.4 GFLOPs`, 3 tầng đầu ra `P3/P4/P5` (stride `8/16/32`), không freeze backbone.
- **Hàm mất mát (Loss):** `E2EDetectLoss = one2many(topk=10) + one2one(topk=1)`, mỗi nhánh gồm `box_loss (CIoU, w=7.5) + cls_loss (BCE, w=0.5) + l1_loss (reg_max=1)` + **STAL** (`stride_val=16 px`).
- **Optimizer:** Đặt tường minh **`MuSGD(lr0=0.01, momentum=0.9, weight_decay=0.0005)`** cho mọi run chính (giải thích lý do tránh `optimizer=auto` tự đổi sang `AdamW` khi ít iteration).
- **Scheduler:** Warmup `3.0` epochs (`warmup_momentum=0.8`, `warmup_bias_lr=0.1`), sau đó giảm tuyến tính về `lr0 × lrf` (`lrf=0.01` → `1e-4`).

## 4.4 Các giải pháp kỹ thuật cốt lõi thiết kế cho dự án
1. **Chống crash & Tối ưu thông lượng trên Windows 16 GB RAM / 8 GB VRAM (`WindowsSafeDetectionTrainer`):**
   - Phân tích nguyên nhân gốc lỗi `WinError 1455` (`DetectionTrainer.get_dataloader` nhân đôi `workers * 2` ở validation).
   - Giải pháp: train giữ `workers=4`, validation & `final_eval` ép `workers=0` trên Windows + 3-tier Adaptive RAM Guard (`>=6 GB → 4`, `3.5–6 GB → 2`, `<3.5 GB → 0`) + khóa trần VRAM `<= 6.8 GB` (tránh tràn WDDM chậm 50×) + cô lập `YOLO_CONFIG_DIR`.
2. **Chiến lược lưu & chọn Checkpoint ưu tiên quả banh (`BallCheckpointCallback`):**
   - Kiểm chứng mã nguồn `Metric.fitness()` mặc định chỉ dùng `100% mAP@0.5:0.95` trung bình 2 class → `person` chi phối `best.pt`.
   - Giải pháp 3 lớp: (i) callback lưu `weights/best_ball.pt` theo công thức `ball_score = 0.50*ball_AP50 + 0.30*ball_AP50_95 + 0.20*ball_Recall` kèm guard `person_AP50 >= 0.80`; (ii) `save_period=5`; (iii) hậu kiểm đa ứng viên bằng `evaluate.py`.
3. **Bộ đánh giá thống nhất & Tách ngưỡng tin cậy `(conf_ball*, conf_person)`:**
   - Tách ngưỡng `conf_ball*` (quét trên Validation tối ưu F1 tâm `r=5px` có chặn `0-ball FP/img <= 0.25`) khỏi `conf_person = 0.25`.
   - Khóa cứng chống rò rỉ tập Test (`evaluate.py` chặn `--split test` nếu thiếu cờ `--confirm-final-test-once`).

## 4.5 Thiết kế Ma trận Thí nghiệm có kiểm soát & Cấu hình Huấn luyện
- **Nguyên tắc:** Đổi đúng **1 biến / run**, cố định `seed=42`, `nbs=64`, `optimizer=MuSGD`, cùng split, cùng mã đánh giá.
- Chèn **Bảng danh sách ứng viên `E0 → E5`** và **Bảng cấu hình cố định** (`epochs=80`, `patience=20`, `amp=True`, `nbs=64`, `batch=32` cho E1 / `batch=8` cho E2).

---

# CHƯƠNG 5: THỰC NGHIỆM, ĐÁNH GIÁ VÀ PHÂN TÍCH LỖI (EXPERIMENTS, EVALUATION & ERROR ANALYSIS)

> **Đáp ứng:** Tiêu chí **A3 #5 (Demo)**, **A3 #6 (Kết quả so sánh với baseline)**, **A3 #7 (Phân tích lỗi và giới hạn)**.
> **Nguồn chép số liệu & hình ảnh:** `REPORT.md` Mục 7.2–7.4, 8, 9 + `experiment.md` + `evaluation.md`.

## 5.1 Môi trường phần cứng & Kiểm thử trước huấn luyện (Pre-train Verification)
- Phần cứng thật: Windows 11, CPU 8C/16T, RAM `15.19 GB`, **NVIDIA GeForce RTX 4060 Laptop GPU (`8.00 GB` VRAM)**, Python `3.13.14`, PyTorch `2.15.0+cu132`, CUDA `13.2`, Ultralytics `8.4.215`.
- Kết quả kiểm thử 2 tầng trước khi train full: **18/18 Unit Tests (`pytest`) PASS** + **GPU Smoke Test Suite (`E1`, `E1 --resume`, `E2`, `E3 P2` transfer `360/902` = `240/240` backbone, `E4` VRAM probe)** pass `0` crash / `0` OOM.

## 5.2 Phân tích Vòng lặp Huấn luyện (`Training Loop: E0 → E1 → E2` theo khung What / Why / When / Which / How)
*(Chép trực tiếp cấu trúc mục `7.4` của `REPORT.md` — điểm nhấn tư duy kỹ sư cực mạnh!)*
- Chèn **Sơ đồ Mermaid Training Loop** (`E0 → E1 → E2 → Chốt dừng & Test → Hướng mở rộng`).
- **5.2.1 Vòng 0 — Baseline E0 (`640`, Zero-Shot):** Khung `What/Why/When/Which/How` → Kết luận chưa đạt (`Ball AP@0.5 = 0.1843`) → **Tiếp E1**.
- **5.2.2 Vòng 1 — E1 (`640`, Full `80 / 80` epochs — `3.46 giờ`, Peak VRAM `5.30 GB`):**
  - Khung `What/Why/When/Which/How`.
  - Chèn **`modeling/experiments/runs/e1_yolo26n_640/monitor/results.png`** và **`BoxPR_curve.png`**.
  - Phân tích & Kết luận: Tăng gấp `2.6×` E0 và vượt mốc `YOLOv8n @ 640` của paper, **nhưng chưa đủ để dừng** do đã bão hòa phẳng từ Ep 55–80, đường PR `ball` đụng trần Recall `~0.65`, `heavy_or_inside_person = 29.2%`, `1080p = 51.4%` → **Quyết định: Tiếp sang E2 (`1280`)**.
- **5.2.3 Vòng 2 — E2 (`1280`, Dừng sạch tại Epoch `28 / 80` — `4.37 giờ`, Peak VRAM `6.03 GB`):**
  - Khung `What/Why/When/Which/How`.
  - Chèn **`modeling/experiments/runs/e2_yolo26n_1280/monitor/results.png`** và **`modeling/experiments/comparison/plots/01_training_curves_e1_vs_e2.png`** *(làm nổi bật: ngay **Epoch 1 của E2** đã bằng trọn 80 epoch của E1!)*.
  - **Giải trình minh bạch ngoại lệ thời gian:** Mỗi epoch ở `1280` tốn `~9.37 phút` (còn 52 epoch ≈ 8.1 giờ + không đủ thời gian chạy E3/E4/E5) → dừng sạch cuối Ep 28 khi `best_ball.pt == best.pt == last.pt` cùng lập đỉnh; giữ nguyên `weights/last.pt` (`15.06 MB`, `optimizer=OK`) để `--resume` sau báo cáo; kết quả Ep 28 là **cận dưới (lower bound)** nhưng đã vượt toàn diện mục tiêu → **Quyết định: Chốt dừng fine-tune đợt báo cáo tại E2 (Ep 28)**.

## 5.3 Kết quả Đánh giá trên tập Validation (`2,726` ảnh) & Quét ngưỡng `conf_ball*`
- **Bảng so sánh Ablation `E0 → E1 (best.pt vs best_ball.pt) → E2 (best_ball.pt)`** (từ `evaluation.md` Phần A.1):
  - `Ball AP@0.5`: `0.1843 → 0.4816 → 0.6381` (**3.46×** E0, **+0.1565** vs E1).
  - `Ball Center r=5px Recall`: `23.08% → 57.14% → 73.97%` (`Precision = 84.12%`, `F1 = 0.7872`).
  - `Person AP@0.5 / COCO mAP`: `0.8607/0.5644 → 0.9564/0.7110 → 0.9662/0.7298`.
  - Độ trễ `batch=1`: E2 đạt `17.91 ms` infer / `29.89 ms` total (**~33.5 FPS**).
- **Bảng quét ngưỡng `conf_ball` của E2 (`0.05 → 0.60`):** Chọn `conf_ball* = 0.20` (đỉnh `F1 = 0.7872`, `Recall = 73.97%`, `0-ball FP = 0.2023/img`) và nêu điểm thay thế `conf_ball = 0.25` (`F1 = 0.7871`, giảm `0-ball FP` còn `0.1641/img`).

## 5.4 Kết quả Held-Out Test chính thức (`2,692` ảnh — 1 lần duy nhất) & So sánh với Baseline Paper
- Chèn **`modeling/experiments/comparison/plots/02_ablation_e0_e1_e2_vs_paper.png`**.
- **Bảng đối chiếu 1-1 trên tập Test (`2,692` ảnh, khóa cứng ngưỡng Validation `conf_ball* = 0.20` — 0% Leakage):**
  - So sánh trực tiếp **E2 (`YOLO26n @ 1280`, Ep 28, `2.39M` params)** với **FootAndBall** và **YOLOv8n @ 640 / 1200 (Ep 56, `3.01M` params)** từ Table I của Moutselos & Maglogiannis (2023):
    - **`Ball AP11`:** **`0.6301`** vs `0.5361` (**`+0.0940`**)
    - **`Ball COCO mAP`:** **`0.2745`** vs `0.2362` (**`+0.0383`**)
    - **`Ball Center r=5px Recall`:** **`0.7467`** (`74.67%`) vs `0.7070` (**`+3.97 pts`**)
    - **`Person COCO mAP`:** **`0.7123`** vs `0.7025` (**`+0.0098`**)
    - **`0-Ball FP/img`:** **`0.1849`** (`82.53%` ảnh 0-ball sạch; `0.1353` / `86.5%` ở `conf=0.25`)
- **Kiểm toán độ tổng quát (Validation vs Test) & League Shift Audit:**
  - `Ball AP@0.5` gần như không đổi (`0.6381 → 0.6305`, `Δ = -0.0076`), `Center r=5px Recall` tăng nhẹ (`73.97% → 74.67%`).
  - Cả 5 giải đấu lớn trên Test ổn định trong `0.615–0.672` Ball AP@0.5 → **PASS Gate Layer 8.2**, promote checkpoint sang `modeling/models/final_e2_yolo26n_1280_ep28_best_ball.pt`.

## 5.5 Demo kết quả suy luận trực quan *(Đáp ứng A3 #5 — Đã xuất sẵn hình ghép & ảnh lẻ)*
- Chèn trực tiếp ảnh ghép so sánh Trước / Sau **`modeling/experiments/comparison/plots/04_demo_e0_vs_e2_qualitative.jpg`** (hoặc 4 ảnh lẻ từng slide trong `modeling/experiments/comparison/demo_samples/`), chạy thật trên `final_e2_yolo26n_1280_ep28_best_ball.pt` (`conf_ball=0.20, conf_person=0.25`) vs Baseline E0:
  1. **Cảnh `live` `1080p` bóng nhỏ (`RealMadrid3-1Napoli_1.jpg`):** E0 bỏ sót bóng và chỉ bắt `8` người; E2 bắt trúng bóng (`conf=0.67`) và đầy đủ `16` người.
  2. **Cảnh bóng chồng lấn nặng dưới chân cầu thủ (`Chelsea2-2Swansea_17.jpg`, `IoA >= 0.5`):** E0 bỏ sót bóng; E2 tách chính xác cả cầu thủ lẫn bóng dưới chân (`conf=0.49`, nhờ `agnostic_nms=False` + `1280`).
  3. **Cảnh bóng motion-blur tốc độ cao + thủ môn đổ người ngang (`Villarreal2-3RealMadrid_26_3.jpg`):** E0 bỏ sót cả bóng nhòe lẫn thủ môn bay ngang (`0 ball, 10 person`); E2 bắt trúng cả bóng (`conf=0.73`), thủ môn bay ngang và đủ `19` người.
  4. **Cảnh âm tính `0-ball` (`Arsenal2-1Southampton_18.jpg`):** E0 báo nhầm chấm phạt đền trắng trên cỏ là bóng (`FP conf=0.42`); E2 sạch tuyệt đối (`0 ball`, `8 person`).
- *(Khuyến nghị thêm khi thuyết trình: có thể chạy lệnh `yolo detect predict` ở Mục 6.5 trên 1 clip ngắn 15–30s để chiếu trực tiếp trước lớp).*

## 5.6 Phân tích lỗi chi tiết (Error Analysis — 7 Lát cắt & Error Gallery)
- Chèn **`modeling/experiments/comparison/plots/03_slice_improvement_e0_e1_e2.png`** + bảng so sánh 7 lát cắt từ `evaluation.md` Phần A.3.
- **4 nhóm nguyên nhân gốc đã kiểm chứng trực quan trên `e2_yolo26n_1280/val_eval/error_gallery/`** (chèn 2–4 ảnh ví dụ từ Error Gallery có ô phóng to 4×):
  1. **Bóng chồng lấn nặng với cầu thủ (`heavy_or_inside_person`):** Dù tăng **18.6×** so với E0 (`3.2% → 59.3%`), vẫn chiếm **`293 / 574` (`51.0%`) tổng FN** của E2.
  2. **Báo nhầm vật thể trắng/tròn đặc thù sân cỏ (True FP):** Găng tay trắng của thủ môn khi đổ người (`Dortmund6-0Darmstadt_17.jpg`, `conf=0.60`), bàn tay mờ trong replay cận cảnh (`Elche0-2RealMadrid_12_0.jpg`, `conf=0.67`).
  3. **Giới hạn của metric `r=5px` trên bóng cận cảnh lớn (`large >= 32 px`):** E2 thực tế đã detect khít (`conf 0.73–0.92`, `IoU > 0.70`) như `Villarreal2-3RealMadrid_26_3`, `Toulouse2-0ParisSG_31_0`, `Lille0-1ParisSG_17`, nhưng bị `r=5px` phạt do box GT rộng; ở `r=10px`, Recall đạt `78.37%` trên Test.
  4. **Nhiễu nhãn Ground Truth trong `SoccerNet_v3_H250`:** Bóng thật bị sinh viên gắn nhãn bỏ sót trên ảnh `0-ball` (`ParisSG2-0Nantes_3.jpg`, `conf=0.60`) hoặc box GT vẽ lệch rộng (`Southampton1-2Chelsea_11_0.jpg`, `conf=0.66`).

## 5.7 Hạn chế của hệ thống hiện tại
- E2 mới dừng sớm ở Epoch 28/80 do giới hạn thời gian (chưa hạ LR sâu và chưa qua 10 epoch `close_mosaic`).
- Chưa chạy các biến thể nâng cao E3 (`yolo26n-p2` stride 4), E4 (`yolo26s`), E5 (`scale=0.25, mosaic=0.5`).
- Suy luận đơn khung hình (single-frame), chưa tận dụng quỹ đạo thời gian để lọc FP nhất thời (găng tay thủ môn) hoặc nội suy bóng khi bị che khuất hoàn toàn.
- Dữ liệu thuộc phát sóng châu Âu 2014–2017 (`SoccerNet_v3_H250`), chưa kiểm thử trên góc máy nghiệp dư/sân phủi; class `person` đang gộp cầu thủ, thủ môn, trọng tài và staff.

---

# CHƯƠNG 6: MÃ NGUỒN VÀ HƯỚNG DẪN CÀI ĐẶT, SỬ DỤNG (SOURCE CODE & USER GUIDE)

> **Đáp ứng:** Tiêu chí **A3 #3 (Mã nguồn)** và **A3 #4 (Hướng dẫn cài đặt/chạy)**.
> **Nguồn chép:** `README.md` và `modeling/README.md`.

## 6.1 Cấu trúc thư mục dự án (Repository Structure)
- Chèn cây thư mục thật của `Football-Analysis-system/` (`modeling/{configs,data,docs,experiments,models,scripts,src,tests}`, `.agents/`, `backend/`, `frontend/`) kèm bảng trách nhiệm từng module theo `PROJECT_RULE.md`.
- Ghi link GitHub repository của Nhóm 8.

## 6.2 Yêu cầu môi trường & Hướng dẫn cài đặt
- Python `>= 3.11` (đã kiểm chứng trên `3.13.14`), PyTorch + CUDA, `ultralytics >= 8.4.215`, `opencv-python`, `pandas`, `matplotlib`, `pyyaml`, `psutil`, `tqdm`, `pytest`.
- Các bước cài môi trường ảo (`venv` / `conda`) và kiểm chứng nhanh bằng `pytest modeling/tests/ -v` (**18/18 PASSED**).

## 6.3 Hướng dẫn chuẩn bị dữ liệu & chạy EDA
```bash
python modeling/scripts/run_eda.py
python modeling/scripts/prepare_data.py
python modeling/scripts/download_pretrained.py --models yolo26n.pt
```

## 6.4 Hướng dẫn Huấn luyện (Local Windows & Google Colab + Resume)
```bash
# Smoke test xác minh VRAM & resume
python modeling/scripts/smoke_train.py --runs E1 E2 --epochs 2 --fraction 0.015 --test-resume

# Train E1 (640) & E2 (1280) trên Local RTX 4060 (hoặc đổi --profile colab)
python modeling/scripts/train.py --config configs/train_e1_yolo26n_640.yaml --profile local
python modeling/scripts/train.py --config configs/train_e2_yolo26n_1280.yaml --profile local

# Nối tiếp E2 từ Epoch 29 -> 80 không mất tiến độ
python modeling/scripts/train.py --config configs/train_e2_yolo26n_1280.yaml --profile local --resume
```

## 6.5 Hướng dẫn Đánh giá & Chạy suy luận Demo
```bash
# Đánh giá trên Validation (mặc định khóa tập Test)
python modeling/scripts/evaluate.py --config configs/train_e2_yolo26n_1280.yaml --checkpoint experiments/runs/e2_yolo26n_1280/weights/best_ball.pt --split valid

# Chạy suy luận nhanh trên ảnh/video demo bằng model đã promote (5.31 MB)
yolo detect predict model=modeling/models/final_e2_yolo26n_1280_ep28_best_ball.pt source=<duong_dan_anh_hoac_video> imgsz=1280 conf=0.20 agnostic_nms=False save=True
```

---

# CHƯƠNG 7: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN (CONCLUSION & FUTURE WORK)

## 7.1 Kết luận
- Tổng kết 4 thành quả đã chứng minh bằng số liệu thật:
  1. Hoàn thiện pipeline ML end-to-end tái lập được, không data leakage, chống crash Windows 16 GB RAM / 8 GB VRAM.
  2. Khám phá và chứng minh thực nghiệm giả thuyết độ phân giải từ EDA (`640 → 1280` giải quyết đồng thời bóng siêu nhỏ, `1080p` và tăng gấp đôi Recall bóng dính người).
  3. Vượt toàn diện Baseline nội bộ E0 (`+0.454` Ball AP@0.5), E1 (`+0.157`), và vượt mốc mạnh nhất `YOLOv8n @ 1200` của Moutselos & Maglogiannis (2023) trên cùng tập Held-Out Test (`Ball AP11 = 0.6301`, `COCO mAP = 0.2745`, `Center r=5px Recall = 74.67%`, `Person COCO mAP = 0.7123`) với mô hình gọn hơn `20.5%` (`2.39M` params) ở tốc độ `~33.5 FPS`.
  4. Thực hiện Error Analysis có hệ thống (7 lát cắt + Error Gallery) làm rõ giới hạn thực sự của mô hình và dữ liệu.

## 7.2 Hướng phát triển tiếp theo
1. **Hoàn thiện tối ưu Object Detection (Task 1):** Chạy `--resume` nốt E2 (Ep 29 → 80), thử nghiệm **E5** (`scale=0.25, mosaic=0.5, close_mosaic=20`) cho bóng dính người và pilot **E3 (`yolo26n-p2` stride 4)**.
2. **Tối ưu triển khai (Deployment — Layer 10):** Export ONNX / TensorRT FP16 và đóng gói dịch vụ FastAPI trong `backend/` + giao diện trực quan trong `frontend/`.
3. **Mở rộng sang các bài toán chuỗi video (Task 2 → Task 5):** Multi-Object Tracking (ByteTrack + Kalman Filter lọc FP bóng theo quỹ đạo) → Team Assignment (phân loại đội/thủ môn/trọng tài) → Pitch Keypoint Mapping (Homography 2D sân bóng) → Thống kê chiến thuật tự động (quãng đường, tốc độ, kiểm soát bóng, đội hình).

---

# TÀI LIỆU THAM KHẢO (REFERENCES — ĐỊNH DẠNG APA / IEEE)

1. Moutselos, K., & Maglogiannis, I. (2023). *Setting a Baseline for long-shot real-time Player and Ball detection*. arXiv:2311.06892.
2. Moutselos, K., & Maglogiannis, I. (2023). *SoccerNet_v3_H250 (Version 1.0)* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.7808511 (CC BY 4.0).
3. Cioppa, A., Deliège, A., Giancola, S., Ghanem, B., & Van Droogenbroeck, M. (2022). *Scaling up SoccerNet with multi-view spatial localization and re-identification (SoccerNet-v3)*. CVPRW 2022.
4. Cioppa, A., et al. (2022). *SoccerNet-Tracking: Multiple Object Tracking Dataset and Benchmark in Soccer Videos*. CVPRW 2022 (arXiv:2204.06918).
5. Komorowski, J., Kurzejamski, G., & Sarwas, G. (2020). *FootAndBall: Integrated player and ball detector*. VISIGRAPP / VISAPP 2020.
6. Ultralytics. (2026). *Ultralytics YOLO26 Documentation & Source Code (v8.4.215)*. https://docs.ultralytics.com/
7. Nghiên cứu quy trình phân tích video bóng đá (Phần Lan): https://jyx.jyu.fi/bitstreams/c64e12c2-5cf7-4c72-93fa-419eb01bcf97/download

---

# PHỤ LỤC (APPENDICES)

- **Phụ lục A:** Toàn bộ tệp cấu hình huấn luyện (`configs/train_e1_yolo26n_640.yaml`, `train_e2_yolo26n_1280.yaml`, `hardware/local_rtx4060.yaml`).
- **Phụ lục B:** Bảng log chi tiết từng epoch (`e1/monitor/ball_metrics.csv` & `e2/monitor/ball_metrics.csv`) và Confusion Matrix chuẩn hóa của E1 (`confusion_matrix_normalized.png`).
- **Phụ lục C:** Bảng đầy đủ 7 trục Slice Error Analysis trên Validation & Test (`slice_metrics.csv`) và bảng quét ngưỡng `r=10px`.
- **Phụ lục D:** Trích đoạn mã nguồn lõi (`WindowsSafeDetectionTrainer`, `BallCheckpointCallback`, `evaluate_ball_center_sweep`) và ảnh chụp màn hình kết quả `pytest` (`18/18 PASSED`).

---

# BẢNG ĐỐI CHIẾU YÊU CẦU GIẢNG VIÊN (A1 & A3 COVERAGE MATRIX)

| Yêu cầu của giảng viên | Vị trí đáp ứng trong báo cáo |
| :--- | :--- |
| **A1.1–A1.4** Tên đề tài, Hướng chính, Người dùng & vấn đề, Mục tiêu | Chương 1 (Mục 1.1 – 1.2.4) |
| **A1.5** Dữ liệu (nguồn, trường dữ liệu, quy mô, quyền sử dụng, phương án thay thế) | Chương 3 (Mục 3.1 – 3.4) |
| **A1.6** Phạm vi (bắt buộc & mở rộng) | Chương 1 (Mục 1.2.5) |
| **A1.7** Phương pháp (baseline & giải pháp dự kiến) | Chương 4 (Mục 4.1 – 4.5) |
| **A1.8** Sản phẩm (mô hình, mã nguồn, dữ liệu mẫu, tài liệu) | Chương 1 (Mục 1.2.6) + Chương 6 |
| **A1.9** Đánh giá (chỉ số, tình huống, chia tập) | Chương 2 (2.3) + Chương 3 (3.4) + Chương 5 (5.3–5.4) |
| **A1.10** Kế hoạch và rủi ro | Chương 1 (Mục 1.2.7) |
| **A3.1** Báo cáo vấn đề và phạm vi | Chương 1 |
| **A3.2** Dữ liệu mẫu và mô tả | Chương 3 (kèm ảnh mẫu `00_dataset_samples_with_boxes.jpg` & 6 hình EDA) |
| **A3.3** Mã nguồn | Chương 6 (6.1) + Phụ lục D + Link GitHub |
| **A3.4** Hướng dẫn cài đặt/chạy | Chương 6 (6.2 – 6.5) |
| **A3.5** Demo | Chương 5 (Mục 5.5) + Video/Ảnh suy luận thực tế |
| **A3.6** Kết quả so sánh với baseline | Chương 5 (Mục 5.2 – 5.4, đối chiếu E0, E1, E2 & Paper Table I) |
| **A3.7** Phân tích lỗi và giới hạn | Chương 5 (Mục 5.6 – 5.7) + Chương 7 (7.2) |
