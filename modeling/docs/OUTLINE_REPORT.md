---
title: Sườn Báo Cáo Đồ Án (Word Report Outline) — Môn Học sâu (CNS_CS1)
course: "[012012710502] - Học sâu - CNS_CS1"
group: "Nhóm 8"
topic: "Object Detection & Temporal Tracking — Football Analysis System"
updated: 2026-12-02
---

# SƯỜN BÁO CÁO WORD — `OUTLINE_REPORT.md`

> **Mục đích file này:** Cung cấp **dàn ý báo cáo Word 7 chương thuần ML/DL** (đã lọc sạch chi tiết lập trình/CLI/hệ điều hành, tập trung hoàn toàn vào **pipeline Học sâu, lập luận khoa học và lý do ra quyết định ở từng bước**), cập nhật đầy đủ kết quả **E2 trọn 80/80 epoch (chốt Checkpoint Epoch 50) + Tối ưu suy luận 3-View WBF TTA + Held-Out Test 1 lần + Tracking Task 2 (ByteTrack & Ball Kalman 1–5 frame) + Kiểm toán nhãn tập Train**, bám sát **10 mục đăng ký đề tài (A1)** và **7 tiêu chí chấm điểm báo cáo (A3)** của môn **[012012710502] - Học sâu - CNS_CS1**.

---

## PHẦN 0 — CÁC ĐIỂM CẦN ĐỒNG BỘ TRƯỚC KHI DÀN TRANG WORD

| # | Điểm cần lưu ý khi viết / dàn trang | Nội dung chuẩn hóa theo kết quả cuối cùng (E2 trọn 80 epoch) |
| :-: | :--- | :--- |
| **1** | Hướng nghiên cứu chính ở Chương 1 | **Hướng chính: Tự động hóa (phân tích offline video truyền hình)**; đồng thời trình bày rõ quyết định tách 2 hồ sơ vận hành: **3-View WBF TTA** (`~10.8 FPS`, tối đa hóa độ chính xác offline) và **đơn lượt `1408`/`1536`** (`~24–30 FPS`, phục vụ video gần thời gian thực). |
| **2** | Phạm vi hoàn thành (Task 1 & Task 2) | **Task 1 (Object Detection)** hoàn thành vượt mục tiêu ở mức trọn 80 epoch + tối ưu suy luận; **Task 2 (Temporal Tracking: ByteTrack + Ball Kalman & nội suy `1–5` frame)** đã hoàn thành và kiểm chứng trực tiếp cho video; Task 3–5 giữ làm hướng phát triển. |
| **3** | Trọng tâm Chương 2 (Lý thuyết) | Không giải thích sơ đẳng về pixel/RGB; tập trung vào **nút thắt Stride P3 (`8 px`) cho vật nhỏ**, **One-Stage NMS-free Dual-Label Assignment + STAL + MuSGD**, **Tối ưu suy luận (WBF TTA, SAHI)**, **Tracking chuỗi thời gian (ByteTrack, Kalman + nội suy `1–5` frame)** và **hệ chỉ số đặc thù bóng đá (`AP11`, `COCO mAP`, `Center-Distance r=5/10 px`, `0-Ball FP/img`)**. |
| **4** | Số lớp dữ liệu ở Chương 3 | Khóa cứng **2 lớp (`ball`, `person`)** đúng theo `SoccerNet_v3_H250` (`person` gộp 7 vai trò người trên sân; chỉ gán nhãn bóng đang trong cuộc). |
| **5** | Phong cách trình bày Chương 4–6 | **Thuần ML/DL & Phân tích quyết định (*Decision Rationale*):** giải thích rõ *vì sao* chọn Epoch 50 thay vì Epoch 80, *vì sao* chọn 3-View WBF TTA thay vì TTA mặc định/SAHI, *vì sao* bỏ qua E3 P2 / Tune / RT-DETR, *vì sao* chuyển sang Tracking và ý nghĩa kiểm toán nhãn Train. Không đưa tên file code, lệnh terminal hay chi tiết hệ điều hành vào báo cáo học thuật. |

---

## PHẦN MỞ ĐẦU (TRANG BÌA → DANH MỤC)

### 1. Trang bìa (Cover Page)
- Tên trường / Khoa / Bộ môn · Môn học: **`[012012710502] - Học sâu - CNS_CS1`**
- **Tên đề tài:** *Xây dựng hệ thống phân tích trận bóng đá từ video truyền hình bằng thị giác máy tính: Phát hiện cầu thủ, quả bóng và Theo dõi chuỗi thời gian*
- **Nhóm thực hiện:** Nhóm 8 *(danh sách thành viên + MSSV + phân công)* · Giảng viên hướng dẫn · Học kỳ / Năm học

### 2. Lời cảm ơn *(ngắn gọn 4–6 dòng)*

### 3. Tóm tắt (Abstract — khoảng 220–260 chữ)
- **Bối cảnh & Thách thức:** Phân tích băng hình bóng đá thủ công tốn nhiều giờ; nền tảng cốt lõi là phát hiện chính xác cầu thủ (`person`) và quả bóng (`ball`) — nơi quả bóng cực nhỏ (`trung vị 16.8 px`), nhòe chuyển động và `47.3%` chồng lấn với cầu thủ.
- **Dữ liệu & Phương pháp ML/DL:** Trên bộ dữ liệu chuẩn `SoccerNet_v3_H250` (`19,786` ảnh, `399` trận, chia theo trận `0` rò rỉ; loại `10` bản sao trùng lặp trên tập Train), đồ án vận hành vòng lặp huấn luyện có kiểm soát trên kiến trúc **YOLO26n** (`2.39M` tham số, NMS-free, STAL, `MuSGD`, lô hiệu dụng `64`), áp dụng chiến lược chọn checkpoint ưu tiên quả bóng qua trọn `80` epoch (khóa **Checkpoint Epoch 50** ngay trước vùng quá khớp định vị nhẹ), tối ưu thời điểm suy luận không cần huấn luyện lại bằng **3-View Multi-Scale WBF TTA** (`1280` + lật ngang + `1536`), kiểm toán nhãn tập Train (`14,358` ảnh) và mở rộng tầng **Tracking chuỗi thời gian** (ByteTrack + Bộ lọc Kalman kèm nội suy `1–5` frame).
- **Kết quả chính:** Trên tập **Held-Out Test (`2,692` ảnh, đánh giá đúng 1 lần duy nhất tại ngưỡng Validation khóa cứng `conf_ball* = 0.20`)**, mô hình chốt đạt **`Ball AP@0.5 = 0.6660`**, **`Ball AP11 = 0.6576`**, **`Ball COCO mAP = 0.3091`**, **`Ball Center Recall (r=5px) = 78.27%`** (`F1 = 81.50%`, `r=10px Recall = 81.50%`), **`Person AP@0.5 = 0.9728`** (`Person COCO mAP = 0.7254`) và **`Overall mAP@0.5 = 0.8194`** — vượt toàn diện Baseline zero-shot E0, E1 (`640`) và mốc mạnh nhất **`YOLOv8n @ 1200`** của Moutselos & Maglogiannis (2023) (`Ball AP11 = 0.5361`, `COCO mAP = 0.2362`, `Recall = 70.7%`) dù ít hơn `20.5%` số tham số.
- **Từ khóa:** *Object Detection, Small Object Detection, Football Analysis, YOLO26, Weighted Boxes Fusion, Test-Time Augmentation, ByteTrack, Kalman Filter, SoccerNet_v3_H250.*

### 4. Mục lục · Danh mục hình ảnh · Danh mục bảng biểu · Danh mục từ viết tắt
- Bổ sung vào bảng viết tắt chuẩn: **WBF** (*Weighted Boxes Fusion*), **TTA** (*Test-Time Augmentation*), **SAHI** (*Slicing Aided Hyper Inference*), **MOT** (*Multi-Object Tracking*), **STAL** (*Small-Target-Aware Label Assignment*), **FPN/PAN**, **AP / AP11 / mAP**, **IoU / IoA**, **TP / FP / FN**, **GT**.

---

# CHƯƠNG 1: YÊU CẦU NGHIỆP VỤ VÀ ĐỊNH NGHĨA BÀI TOÁN

> **Đáp ứng:** Đủ **10/10 mục A1** và tiêu chí **A3 #1 (Vấn đề và phạm vi)**.

## 1.1 Yêu cầu nghiệp vụ (Business Requirement)
- Bối cảnh nghiệp vụ, quy trình bóc tách băng hình thủ công hiện tại, 4 nhóm người dùng (HLV, chuyên viên phân tích, cầu thủ, ban quản lý CLB) và các khó khăn thực tế (chi phí phần mềm thương mại cao, bóng siêu nhỏ/bay nhanh/bị che khuất, cầu thủ tụ đông, khác biệt góc quay `live` vs `replay` và `720p` vs `1080p`).

## 1.2 Định nghĩa bài toán (Problem Definition)
- **Hướng nghiên cứu chính:** Tự động hóa phân tích offline video truyền hình, đi kèm hai hồ sơ suy luận linh hoạt (chính xác tối đa cho offline vs đơn lượt `24–30 FPS` cho video thời gian thực).
- **Phân rã bài toán thành 5 ML Task:**
  - `Task 1: Object Detection (ball, person)` — **Bắt buộc, đã hoàn thành vượt mục tiêu**.
  - `Task 2: Temporal Tracking (ByteTrack + Ball Kalman & nội suy 1–5 frame)` — **Mở rộng cốt lõi, đã hoàn thành cho video**.
  - `Task 3–5: Team Assignment, Pitch Homography 2D, Tactical Analytics` — **Hướng phát triển tiếp theo**.
- **Tiêu chí thành công định lượng:** Vượt xa Baseline zero-shot E0; vượt toàn diện mốc mạnh nhất `YOLOv8n @ 1200` của Moutselos & Maglogiannis (2023) trên cùng tập Held-Out Test; giữ nghiêm nguyên tắc `0%` rò rỉ dữ liệu và phân tích lỗi có hệ thống.
- **Bảng Phạm vi (Bắt buộc vs Mở rộng), Sản phẩm bàn giao, Kế hoạch & Bảng quản lý rủi ro ML/DL** (nhấn mạnh rủi ro dữ liệu mất cân bằng, bóng nhỏ mất đặc trưng, rò rỉ trận đấu, quá khớp khi huấn luyện dài, báo nhầm trên ảnh không bóng).

---

# CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ NGHIÊN CỨU LIÊN QUAN

> **Trọng tâm:** Chỉ trình bày các khái niệm ML/DL trực tiếp dẫn đến quyết định thiết kế và đánh giá của đồ án.

## 2.1 Object Detection và Nút thắt Vật thể nhỏ (*Small Object Detection*)
- So sánh Two-stage vs One-stage Anchor-free (`Backbone → Neck FPN/PAN → Detection Head`).
- **Nút thắt Stride `P3 = 8 px`:** Giải thích cơ chế mất tín hiệu khi bóng nhỏ hơn `8 px` sau bước co giãn giữ tỷ lệ — dẫn trực tiếp sang quyết định tăng độ phân giải `640 → 1280`.
- **Transfer Learning (Fine-tuning)** từ COCO nhằm thu hẹp *domain gap* sang bóng đá truyền hình.

## 2.2 Kiến trúc YOLO26, Tối ưu Suy luận và Theo dõi Chuỗi Thời gian
- **YOLO26n (`2.39M` tham số, `5.4 GFLOPs`):**
  - *Suy luận End-to-End không cần NMS* qua Dual-Label Assignment (*one-to-many* hỗ trợ huấn luyện + *one-to-one* suy luận trực tiếp), tránh rủi ro lọc trùng chéo lớp xóa mất `47.3%` bóng chồng lấn cầu thủ.
  - *STAL (Small-Target-Aware Label Assignment):* Nới sàn chọn ứng viên dương cho khung mục tiêu nhỏ hơn `16 px`.
  - *Bộ tối ưu `MuSGD` & Cộng dồn Gradient (lô hiệu dụng `64`):* Đảm bảo đồng nhất động học tối ưu giữa các độ phân giải khác nhau.
- **Tối ưu thời điểm suy luận (*Inference-Time Optimization*):**
  - *Test-Time Augmentation (TTA) hợp nhất bằng Weighted Boxes Fusion (WBF) tách lớp:* Vì sao WBF triệt tiêu FP đơn góc nhìn và tăng độ khít khung bao.
  - *SAHI (Slicing Aided Hyper Inference):* Cơ chế cắt lát chồng lấn kết hợp suy luận toàn khung cho ảnh độ phân giải cao `1080p`.
- **Theo dõi Chuỗi Thời gian (*Temporal Tracking*):**
  - *ByteTrack:* Liên kết hai giai đoạn (phát hiện tin cậy cao trước, phát hiện tin cậy thấp cho track đang hoạt động sau) giữ ID cầu thủ xuyên che khuất.
  - *Bộ lọc Kalman 2D & Nội suy Hermite ngắn hạn (`1–5` frame):* Lọc báo nhầm đơn khung bằng cổng không gian + xác nhận đa khung, và nối mượt quỹ đạo bóng bị che khuất thoáng qua.

## 2.3 Hệ thống Chỉ số Đánh giá (Evaluation Metrics)
- `AP@0.5`, `AP@0.5:0.95` (COCO 101-point) và `AP11` (đối chiếu 1–1 với bài báo gốc), tính **tách riêng từng lớp**.
- Chỉ số đặc thù quả bóng: **Center-Distance Precision/Recall/F1 (`r = 5 px` & `r = 10 px`)** (kèm phân tích ưu/nhược điểm trên bóng nhỏ vs bóng cận cảnh lớn) và **tỷ lệ báo nhầm trên ảnh không có bóng (`0-Ball FP/img`)**.
- Độ trễ suy luận và tốc độ khung hình (`FPS`) để đánh giá đánh đổi chính xác – tốc độ.

## 2.4 Nghiên cứu Liên quan (Related Work)
- SoccerNet-v3 (2022), SoccerNet-Tracking (2022), **Moutselos & Maglogiannis (2023) — đối chiếu chính (chèn Bảng Table I gốc)**, và Football-PitchVision (kiến trúc mở rộng).
- Nêu rõ **khoảng trống khoa học** bài báo gốc chưa giải quyết (kiến trúc NMS-free có STAL, chọn checkpoint ưu tiên bóng, tối ưu suy luận TTA/SAHI, kiểm soát `0-ball FP`, phân tích lát cắt lỗi và tracking nội suy che khuất).

---

# CHƯƠNG 3: DỮ LIỆU VÀ KỸ THUẬT XỬ LÝ DỮ LIỆU

> **Đáp ứng:** Yêu cầu **A1 mục 5** và tiêu chí **A3 #2 (Dữ liệu mẫu và mô tả)**.

## 3.1 Tổng quan, Nguồn gốc và Đặc trưng Dữ liệu
- `SoccerNet_v3_H250` v1.0 (Zenodo, CC BY 4.0): `19,786` khung hình RGB, `399` trận (`290 / 55 / 54`), 6 giải đấu châu Âu 2014–2017, `289,690` khung bao (`15,502` `ball` và `274,188` `person`), `60.8%` góc quay `live` vs `39.2%` `replay`.
- Chèn **ảnh mẫu dữ liệu có khung nhãn** minh họa 6 tình huống thực tế (góc rộng 1080p, bóng siêu nhỏ, bóng trong khung người, cảnh đông 21 người, motion blur, khung hình âm `0-ball`).

## 3.2 Kiểm toán Dữ liệu và Làm sạch Chống Rò rỉ
- `0` ảnh hỏng, `0` lỗi tọa độ, **`0` trận rò rỉ chéo tập**, **`0` ảnh trùng lặp chéo tập**.
- Phát hiện `11` cặp trùng lặp nội bộ (`10` ở Train, `1` ở Validation) → **Quyết định:** loại `10` bản sao dư ở Train (`14,358` ảnh sạch), **giữ nguyên Validation (`2,726`) và Held-Out Test (`2,692`)** để so sánh công bằng 1–1 với bài báo gốc; **giữ nguyên `21.7%` ảnh `0-ball`** làm mẫu âm dạy mô hình không ảo giác bóng.

## 3.3 Phân tích Khám phá Dữ liệu (EDA) Định hướng Kiến trúc
- **Phát hiện #1 (Quyết định độ phân giải):** Ở đầu vào `640`, **`59.48%` bóng nhỏ hơn `8 px`** (dưới tầng P3); nâng lên `1280` giảm còn **`2.47%`** → Cơ sở định lượng chọn **E2 (`1280`)** là thí nghiệm đột phá số 1.
- **Phát hiện #2 (Quyết định hậu xử lý tách lớp):** **`47.32%` bóng chạm hoặc nằm trong khung người** (`31.30%` chồng lấn nặng `IoA ≥ 0.5`) → Bắt buộc giữ lọc trùng tách lớp (*class-aware*).
- **Phát hiện #3 (Quyết định kiểm toán giải đấu):** Tập Test lệch phân bố nhẹ theo giải đấu (`Ligue 1` chỉ có 1 trận) → Bắt buộc thực hiện *League Shift Audit* sau đánh giá Test.
- **Phát hiện #4 (Quyết định phân tích 7 lát cắt):** Gắn thẻ toàn bộ tập dữ liệu theo 7 thuộc tính (kích thước bóng, mức chồng lấn, `live`/`replay`, vùng tâm/rìa, độ phân giải `720p`/`1080p`, mật độ cầu thủ, giải đấu) làm nền tảng chẩn đoán lỗi ở Chương 5.

## 3.4 Tiền xử lý và Chiến lược Tăng cường Dữ liệu
- Chia tập theo trận đấu (`14,358 / 2,726 / 2,692`), bảo vệ dữ liệu gốc bất biến, co giãn giữ tỷ lệ kèm đệm viền (*letterbox*), chuẩn hóa `[0, 1]`.
- Tăng cường dữ liệu chỉ bật ở Train (Mosaic kèm tắt ở `10` epoch cuối, co giãn, lật ngang; tắt xóa ngẫu nhiên để không xóa bóng nhỏ) và tắt hoàn toàn ở Validation/Test.

---

# CHƯƠNG 4: PHƯƠNG PHÁP ĐỀ XUẤT VÀ THIẾT KẾ PIPELINE HỌC SÂU

> **Đáp ứng:** Yêu cầu **A1 mục 7 (Phương pháp & Giải pháp)** — viết thuần ML/DL, nhấn mạnh lý do từng quyết định.

## 4.1 Kiến trúc Tổng thể Pipeline End-to-End (Task 1 Detection → Task 2 Tracking)
- Luồng xử lý 6 giai đoạn: *Khung hình RGB → Tiền xử lý Letterbox & Chuẩn hóa → Mạng YOLO26n End-to-End → Tối ưu Suy luận (3-View WBF TTA offline / đơn lượt `1408–1536` video) → Hậu xử lý tách ngưỡng riêng lớp → Tầng Tracking Chuỗi Thời gian (ByteTrack + Ball Kalman & nội suy `1–5` frame)*.

## 4.2 Baseline E0 và Căn cứ Lựa chọn Kiến trúc `YOLO26n`
- Lý do chọn `YOLO26n` tiền huấn luyện COCO ở `640` làm mốc đáy (đo lợi ích ròng fine-tune & độ phân giải; nhẹ hơn `20.5%` so với YOLOv8n; tích hợp NMS-free & STAL hợp bài toán bóng nhỏ chồng lấn).

## 4.3 Chiến lược Huấn luyện, Hàm Mất mát, Bộ Tối ưu và Lịch học
- Fine-tune toàn mạng không đóng băng backbone; mất mát Dual-Label Assignment (CIoU + BCE + L1) + STAL; cố định `MuSGD`, khởi động `3` epoch, giảm tuyến tính qua `80` epoch, lô hiệu dụng cố định `64`.

## 4.4 Bốn Quyết định Thiết kế ML/DL Cốt lõi *(Điểm nhấn tư duy khoa học)*
1. **Chọn Checkpoint Ưu tiên Quả bóng (`BallRank`):** Giải thích vì sao tiêu chí fitness mặc định bị lớp `person` chi phối → thiết kế tiêu chí xếp hạng riêng cân bằng Center-Recall, Ball AP, Precision và phạt `0-ball FP/img`.
2. **Tách ngưỡng tin cậy theo lớp & lọc trùng riêng lớp:** Giải thích căn cứ thống kê tách `conf_ball*` (quét tối ưu trên Validation) khỏi `conf_person = 0.25`.
3. **Ưu tiên Tối ưu Thời điểm Suy luận thay vì Huấn luyện lại Kiến trúc nặng:** Giải thích căn cứ từ phân tích lỗi sau 80 epoch E2 (`< 8 px` chỉ còn `2.47%`, `49.6%` FN là che khuất, `1080p` tụt `-4.05%` Recall) dẫn đến quyết định khảo sát `1408/1536`, 3-View WBF TTA và SAHI `1080p`.
4. **Kỷ luật `0% Test Set Leakage` & Mở rộng Tracking Chuỗi Thời gian:** Khóa mọi lựa chọn trên Validation trước khi chấm Test 1 lần; dùng ngữ cảnh thời gian giải quyết giới hạn vật lý của detector đơn khung.

## 4.5 Ma trận Thực nghiệm Có kiểm soát và Căn cứ Chạy / Bỏ qua
- Bảng đối chiếu đầy đủ các cấu hình đã chạy (`E0`, `E1`, `E2 80 ep`, 8 chiến lược suy luận, Tracking Task 2, Audit nhãn Train) và **giải trình định lượng lý do chủ động bỏ qua** (`> 80` epoch, full E3 P2, dò siêu tham số tự động, RT-DETR/RF-DETR) cùng phương án dự phòng `E5 Pilot`.

---

# CHƯƠNG 5: THỰC NGHIỆM, ĐÁNH GIÁ, PHÂN TÍCH QUYẾT ĐỊNH VÀ PHÂN TÍCH LỖI

> **Đáp ứng:** Tiêu chí **A3 #5 (Demo)**, **A3 #6 (So sánh với Baseline)**, **A3 #7 (Phân tích lỗi và giới hạn)**.

## 5.1 Thiết lập Thực nghiệm & Giao thức Đánh giá
- Tóm gọn giao thức nhất quán (chia tập theo trận `14,358 / 2,726 / 2,692`, `seed = 42`, `MuSGD`, lô hiệu dụng `64`, FP16/FP32, 0% rò rỉ tập Test).

## 5.2 Vòng lặp Huấn luyện (`E0 → E1 → E2 trọn 80/80 epoch`) và Quyết định Chọn Checkpoint
- **Vòng 0 — E0 (`640`, Zero-Shot):** `Ball AP@0.5 = 0.1843`, `Recall = 23.08%`, che khuất nặng `3.19%` → **Quyết định:** cần domain fine-tuning (`E1`).
- **Vòng 1 — E1 (`640`, trọn `80/80` ep):** Tăng `2.6×` (`Ball AP@0.5 = 0.4816`, `Recall = 57.14%`), nhưng **bão hòa phẳng từ Ep 55–80** và đụng trần Recall `~0.65` do `59.48%` bóng `< 8 px` → **Quyết định:** nâng độ phân giải sang `E2 @ 1280`.
- **Vòng 2 — E2 (`1280`, trọn `80/80` ep):**
  - Ngay Epoch 1 ngang trọn 80 epoch của E1 (`0.4804`).
  - Phân tích hội tụ đầy đủ 80 epoch: `val/box_loss` đáy ở **Ep 45 (`0.9392`)**, phẳng suốt **Ep 50–65 (`0.9400–0.9408`)**, và **tăng ngược ở Ep 71–80 sau tắt Mosaic (`0.9419 → 0.9442`)** trong khi `mAP@0.5:0.95` trượt nhẹ (`0.5345 → 0.5327`) → **Quyết định DỪNG, không huấn luyện thêm epoch.**
  - **Bảng so sánh Checkpoint ứng viên trên Validation (Ep 50, Ep 60/best, Ep 65, Ep 70, Ep 75, Ep 80/last):** Giải thích rõ vì sao chọn **Epoch 50** (hạng #1 `BallRank = 0.63000`, hạng #1 `F1 = 0.7989`, `0-ball FP = 0.1756` thấp nhất, chênh `0.00029` với Ep 60 nằm trong nhiễu thống kê và đứng trước vùng `val/box_loss` tăng).

## 5.3 Quyết định Tối ưu Suy luận Không Huấn luyện lại trên Validation (`2,726` ảnh)
- **Bảng so sánh 8 chiến lược suy luận trên `E2 Epoch 50`:**
  - **#1 `3-View WBF TTA` (`1280` + HFlip + `1536`):** `Ball AP@0.5 = 0.6742` (`+2.98%`), `Ball COCO mAP = 0.3397` (`+2.51%`), `r=5px Recall = 77.78%` (`+3.22%`), `F1 = 0.8184` (`+1.92%`), `Overall mAP@0.5 = 0.8249` — thắng tuyệt đối mọi chỉ số độ chính xác.
  - **Giải thích 3 bài học quyết định quan trọng:**
    1. Vì sao **TTA mặc định làm tụt điểm (`-0.45%` AP@0.5)**: thu nhỏ `0.83×/0.67×` co bóng nhỏ dưới stride `8 px`.
    2. Vì sao **SAHI `1080p`** tăng mạnh riêng nhóm `1080p` (`+5.04%` Recall) nhưng không thắng tổng thể (đẩy ngưỡng chung lên `0.30` làm giảm nhóm `720p`).
    3. Vì sao tách **2 hồ sơ vận hành**: 3-View WBF TTA cho phân tích offline (`~10.8 FPS`) và đơn lượt `1408`/`1536` cho video thời gian thực (`~24–30 FPS`, `+1.4%–1.9%` AP@0.5 miễn phí).
- **Bảng quét ngưỡng `conf_ball` trên Validation:** Khóa **`conf_ball* = 0.20`** (`F1 = 0.8184`, `Recall = 77.78%`, `0-ball FP = 0.1985/img`) và nêu điểm thay thế ít báo nhầm `0.25` (`0.1584 FP/img`).
- **Bảng tổng hợp Ablation `E0 → E1 → E2 Ep 50 → E2 Ep 50 + 3-View WBF TTA`** tách bạch đóng góp từng bước.

## 5.4 Kết quả Held-Out Test Chính thức (`2,692` ảnh — 1 lần duy nhất) & So sánh Bài báo Gốc
- **Bảng đối chiếu 1–1 trên tập Held-Out Test (khóa cứng ngưỡng Validation `conf_ball* = 0.20`, 0% Leakage):**
  - **E2 Chốt (`YOLO26n Ep 50 + 3-View WBF TTA`, `2.39M` tham số)** vs **`YOLOv8n @ 1200` (Ep 56, `3.01M` tham số)** của Moutselos & Maglogiannis (2023):
    - **`Ball AP11`:** **`0.6576`** vs `0.5361` (**`+0.1215`**)
    - **`Ball AP@0.5`:** **`0.6660`**
    - **`Ball COCO mAP`:** **`0.3091`** vs `0.2362` (**`+0.0729`**)
    - **`Ball Center r=5px Recall`:** **`78.27%`** vs `70.70%` (**`+7.57 pts`**; `Precision = 85.01%`, `F1 = 81.50%`; ở `r=10px` đạt **`81.50%` Recall / `84.86%` F1**)
    - **`Person COCO mAP`:** **`0.7254`** vs `0.7025` (**`+0.0229`**; `Person AP@0.5 = 0.9728`)
    - **`0-Ball FP/img`:** **`0.1884`** (`82.02%` sạch; tại `conf = 0.25` chỉ còn **`0.1284`** / `87.50%` sạch)
- **Kiểm toán độ tổng quát (Val vs Test) & League Shift Audit:** Chênh lệch Val–Test cực nhỏ (`Ball AP@0.5`: `0.6742 → 0.6660`, Recall tăng nhẹ `77.78% → 78.27%`), 5 giải đấu lớn ổn định `0.636–0.706` AP@0.5 → xác nhận khả năng tổng quát hóa vững chắc.

## 5.5 Minh họa Định tính Suy luận (Trước / Sau Fine-Tuning)
- Chèn hình so sánh định tính E0 vs E2 trên 4 tình huống thực tế tiêu biểu (bóng siêu nhỏ 1080p, bóng dính chân cầu thủ, bóng motion-blur + thủ môn bay ngang, khung hình âm `0-ball`).

## 5.6 Phân tích Lỗi 7 Lát cắt, Kiểm toán Nhãn Train và Tầng Tracking Chuỗi Thời gian
- **Bảng 7 trục lát cắt (`E0 → E1 → E2 Ep 50 → E2 Chốt`):** Bóng che khuất nặng tăng **20.2×** (`3.2% → 64.7%`), bóng cô lập đạt `85.1%` (`F1 = 0.882`), bóng siêu nhỏ `< 10 px` đạt `78.9%` (`F1 = 0.865`), `1080p` đạt `75.0%` trên Val và `77.1%` trên Test.
- **4 nhóm nguyên nhân gốc từ Error Gallery:** (1) che khuất nặng sau cầu thủ (`51.8%` FN còn lại; `65.9%` tổng FN dính người); (2) báo nhầm đơn khung (găng tay thủ môn, bàn tay trắng); (3) giới hạn hình học của bán kính `r = 5 px` trên bóng lớn cận cảnh; (4) nhiễu nhãn gốc.
- **Kiểm toán nhãn tập Train (`14,358` ảnh, `conf > 0.60`):** Chỉ **`76` ca mâu thuẫn (`0.53%`)** gồm `45` khung GT vẽ quá rộng/lệch (giải thích trần `AP@0.5:0.95`), `26` bóng thật bị bỏ sót trên ảnh `0-ball` và `5` ca gán nhầm vật thể (như giày cam thay vì quả bóng cách `133 px`) → kết luận tập huấn luyện sạch `~99.5%`, nhiễu nhãn không phải nút thắt chính của Recall.
- **Tầng Tracking Chuỗi Thời gian cho Video (Task 2):** Trình bày căn cứ chuyển dịch từ đơn khung sang chuỗi thời gian và hiệu quả phối hợp của **ByteTrack** (giữ ID cầu thủ qua che khuất) + **Ball Kalman Filter & nội suy Hermite `1–5` frame** (lọc FP găng tay đơn khung, phục hồi khoảng che bóng ngắn hạn `1–5` frame và từ chối nối sai trên khoảng mất bóng dài `> 5` frame).

## 5.7 Hạn chế của Hệ thống Hiện tại
- Che khuất kéo dài `> 5` khung hình; đánh đổi tốc độ giữa 3-View WBF TTA (`~10.8 FPS`) và đơn lượt thời gian thực (`24–30 FPS`); giới hạn miền phát sóng châu Âu 2014–2017 và lớp `person` chưa phân tách đội/thủ môn/trọng tài.

---

# CHƯƠNG 6: QUY TRÌNH VẬN HÀNH PIPELINE HỌC SÂU VÀ KHẢ NĂNG TÁI LẬP

> **Đáp ứng:** Tiêu chí **A3 #3 & #4** theo góc nhìn kiến trúc ML/DL gọn sạch (không nhồi lệnh terminal hay chi tiết lập trình).

- Trình bày sơ đồ và mô tả 5 pha vận hành khép kín:
  1. **Pha Dữ liệu bất biến & Kiểm toán chống rò rỉ** (`14,358 / 2,726 / 2,692`, 0% rò rỉ trận).
  2. **Pha Huấn luyện Lặp có kiểm soát** (cố định hạt giống, `MuSGD`, lô hiệu dụng `64`, giám sát riêng lớp bóng qua `80` epoch, hỗ trợ tiếp nối giữa các môi trường GPU).
  3. **Pha Chọn Checkpoint & Tối ưu Suy luận trên Validation** (xếp hạng `BallRank` → khóa Ep 50 → chọn 3-View WBF TTA & ngưỡng `conf_ball* = 0.20`).
  4. **Pha Đánh giá Held-Out Test 1 lần & Kiểm toán độ tổng quát** (`0%` rò rỉ, đối chiếu bài báo gốc và 6 giải đấu).
  5. **Pha Suy luận Ảnh & Tracking Video** (2 chế độ chính xác tối đa / thời gian thực kết hợp ByteTrack + Kalman nội suy `1–5` frame).
- Đính kèm đường dẫn kho lưu trữ dự án và hướng dẫn tổng quan ngắn gọn *(chi tiết thao tác kỹ thuật đặt tại tài liệu hướng dẫn trong kho lưu trữ)*.

---

# CHƯƠNG 7: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 7.1 Kết luận
- Tổng kết 5 đóng góp định lượng rõ ràng: (1) Pipeline học sâu sạch rò rỉ qua trọn `80` epoch; (2) Chứng minh giả thuyết độ phân giải & chọn checkpoint Ep 50 tránh quá khớp định vị nhẹ; (3) Bước nhảy miễn phí `+2.98%` Ball AP@0.5 nhờ 3-View WBF TTA thiết kế riêng cho vật nhỏ; (4) Vượt mốc bài báo gốc trên Held-Out Test (`Ball AP11 = 0.6576` vs `0.5361`, `Recall r=5px = 78.27%` vs `70.70%`, `COCO mAP = 0.3091` vs `0.2362`) với mô hình gọn hơn `20.5%`; (5) Hoàn thiện kiểm toán nhãn Train (`~99.5%` sạch) và tầng Tracking Task 2 (ByteTrack + Kalman nội suy `1–5` frame).

## 7.2 Hướng phát triển tiếp theo
1. **E5 Pilot (nếu cần tinh chỉnh thêm Task 1):** Thử nghiệm ngắn `20` epoch giảm co giãn quá mạnh (`scale = 0.25`, `mosaic = 0.5`) kèm tăng cường *Motion Blur*.
2. **Hoàn thiện chuỗi phân tích chiến thuật (Task 3 → Task 5):** Phân loại đội/thủ môn/trọng tài (*Team Assignment*) → Chiếu sân 2D (*Pitch Homography*) → Thống kê chiến thuật tự động (quãng đường, tốc độ, kiểm soát bóng, đội hình).
3. **Mở rộng miền dữ liệu & tăng tốc triển khai:** Bổ sung góc quay nghiệp dư/sân phong trào và tối ưu suy luận lượng tử hóa (TensorRT FP16/INT8) cho phát trực tiếp.

---

# TÀI LIỆU THAM KHẢO & PHỤ LỤC

- **10 tài liệu tham khảo học thuật** (Moutselos & Maglogiannis 2023, SoccerNet-v3 2022, SoccerNet-Tracking 2022, FootAndBall 2020, Weighted Boxes Fusion 2021, ByteTrack 2022, SAHI 2022, YOLO26 2026, Football-PitchVision).
- **4 Phụ lục thực nghiệm thuần ML/DL:** (A) Nhật ký hội tụ 80 epoch & xếp hạng checkpoint Ep 50–80; (B) Bảng chi tiết 8 chiến lược suy luận trên Validation; (C) Chi tiết Held-Out Test, quét ngưỡng `r = 5/10 px` và 7 trục lát cắt; (D) Hồ sơ kiểm toán `76` ca mâu thuẫn nhãn tập Train kèm ảnh phóng to 4×.

---

# BẢNG ĐỐI CHIẾU YÊU CẦU GIẢNG VIÊN (A1 & A3 COVERAGE MATRIX)

| Yêu cầu của giảng viên | Vị trí đáp ứng trong báo cáo |
| :--- | :--- |
| **A1.1–A1.4** Tên đề tài, Hướng chính, Người dùng & vấn đề, Mục tiêu | Chương 1 (Mục 1.1 – 1.2) |
| **A1.5** Dữ liệu (nguồn, trường dữ liệu, quy mô, quyền sử dụng, chất lượng) | Chương 3 (Mục 3.1 – 3.4) + Chương 5 (5.6.2 Audit Train) |
| **A1.6** Phạm vi (bắt buộc & mở rộng) | Chương 1 (Mục 1.2) |
| **A1.7** Phương pháp (baseline, giải pháp & lập luận quyết định ML/DL) | Chương 4 (Mục 4.1 – 4.5) |
| **A1.8** Sản phẩm & Quy trình tái lập | Chương 1 (1.2) + Chương 6 |
| **A1.9** Đánh giá (chỉ số, tình huống, chiến lược chống rò rỉ) | Chương 2 (2.3) + Chương 4 (4.4) + Chương 5 (5.1 – 5.4) |
| **A1.10** Kế hoạch thực hiện, ràng buộc & quản lý rủi ro | Chương 1 (1.2) |
| **A3.1** Báo cáo vấn đề và phạm vi | Chương 1 |
| **A3.2** Dữ liệu mẫu và mô tả | Chương 3 (ảnh mẫu + bảng đặc trưng + EDA) |
| **A3.3 – A3.4** Quy trình vận hành & Khả năng tái lập | Chương 6 |
| **A3.5** Demo kết quả trực quan (Ảnh & Video Tracking) | Chương 5 (Mục 5.5 & 5.6.3) |
| **A3.6** Kết quả so sánh với baseline & bài báo gốc | Chương 5 (Mục 5.2 – 5.4) |
| **A3.7** Phân tích lỗi, kiểm toán nhãn và giới hạn | Chương 5 (Mục 5.6 – 5.7) + Chương 7 (7.2) |
