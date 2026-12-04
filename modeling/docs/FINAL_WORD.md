BỘ XÂY DỰNG  
TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI THÀNH PHỐ HỒ CHÍ MINH

![Logo Trường Đại học Giao thông Vận tải TP.HCM](figures/uth_logo.png)

**Topic:** Object Detection  
**Nhóm thực hiện:** Nhóm 8  
**Đề tài:** Xây dựng hệ thống phân tích trận bóng đá từ video truyền hình bằng thị giác máy tính; hoàn thành tối thiểu: mô hình Object Detection cầu thủ và bóng  
**Giảng viên hướng dẫn:** Ph.D. Nguyễn Thị Khánh Tiên

### Danh sách nhóm

| Sinh viên thực hiện | Mã số sinh viên | Mức độ đóng góp (%) | Mức độ hoàn thiện (%) |
| :--- | :---: | :---: | :---: |
| Lê Đức Huy | 075205009693 | 48 | 100 |
| Trần Nguyễn Minh Quân | 079206002578 | 15 | 90 |
| Võ Hoàng Kim Ngân | 077306006999 | 4 | 70 |
| Hồ Đại Dương | 080206002840 | 15 | 90 |
| Tô Minh Tú | 091206016791 | 6 | 100 |
| Trương Công Tài | 077206011468 | 6 | 80 |
| Quách Khả Duy | 079206025940 | 6 | 90 |

---

# Lời cảm ơn

Trong quá trình thực hiện báo cáo học phần Học sâu (Deep Learning) với đề tài *"Xây dựng hệ thống phân tích trận bóng đá từ video truyền hình bằng thị giác máy tính; hoàn thành tối thiểu: mô hình Object Detection cầu thủ và bóng"*, nhóm đã nhận được nhiều sự hướng dẫn và hỗ trợ quý báu.

Trước hết, nhóm xin gửi lời cảm ơn chân thành đến Giảng viên Ph.D. Nguyễn Thị Khánh Tiên, người đã truyền đạt những kiến thức nền tảng, định hướng phương pháp nghiên cứu và đưa ra nhiều góp ý giúp nhóm hoàn thiện đề tài.

Nhóm cũng xin cảm ơn Khoa Công nghệ Thông tin, Trường Đại học Giao thông Vận tải Thành phố Hồ Chí Minh (UTH) đã tạo điều kiện về môi trường học tập và nghiên cứu trong suốt quá trình thực hiện học phần.

Bên cạnh đó, nhóm xin cảm ơn các tác giả của các bộ dữ liệu và các công trình nghiên cứu liên quan đã cung cấp những tài nguyên hữu ích, góp phần hỗ trợ nhóm trong quá trình xây dựng, huấn luyện và đánh giá mô hình.

Do thời gian thực hiện và kinh nghiệm nghiên cứu còn hạn chế, báo cáo khó tránh khỏi những thiếu sót. Nhóm rất mong nhận được những ý kiến đóng góp từ giảng viên để tiếp tục hoàn thiện đề tài trong thời gian tới.

Nhóm xin chân thành cảm ơn!

---

# Tóm tắt

- **Bối cảnh & Vấn đề:** Phân tích video bóng đá thủ công tốn nhiều thời gian; bước nền tảng bắt buộc là phát hiện chính xác cầu thủ (`person`) và quả bóng (`ball`). Trong đó quả bóng cực nhỏ (trung vị `16.8 px`), nhòe chuyển động và `47.3%` có chồng lấn khung hình với cầu thủ.
- **Dữ liệu & Phương pháp:** Sử dụng bộ dữ liệu chuẩn `SoccerNet_v3_H250` (`19,786` ảnh, `399` trận, chia theo trận với `0` rò rỉ), thực hiện kiểm toán dữ liệu và phân tích khám phá (EDA) chuyên sâu, loại `10` ảnh trùng lặp nội dung tuyệt đối trên tập huấn luyện (`14,358` ảnh), vận hành vòng lặp huấn luyện có kiểm soát trọn vẹn `80` epoch trên kiến trúc **YOLO26n** (`2.39M` tham số sau hợp nhất tầng chuẩn hóa, kiến trúc NMS-free, tiền huấn luyện tổng quát trên Objects365 và COCO, cơ chế gán nhãn vật nhỏ STAL, bộ tối ưu MuSGD, kích thước lô hiệu dụng `64`). Sau khi phân tích hội tụ chọn **Checkpoint mốc 50 (Epoch 51 theo đếm từ 1)**, nhóm khảo sát 8 chiến lược tối ưu suy luận không cần huấn luyện lại trên tập Validation (chọn **3-View Multi-Scale WBF TTA**), thực hiện kiểm toán mâu thuẫn nhãn trên `14,358` ảnh huấn luyện và xây dựng nguyên mẫu tầng **Tracking chuỗi thời gian** (ByteTrack + Bộ lọc Kalman & nội suy `1–5` khung hình) cho video.
- **Kết quả chính:** Tập Held-Out Test (`2,692` ảnh) được cách ly hoàn toàn khỏi mọi bước chọn mô hình, checkpoint và ngưỡng (`0%` rò rỉ chọn mô hình).
  - *Trên tập Validation (`2,726` ảnh):* Cấu hình chốt **E2 (mốc 50 + 3-View WBF TTA)** đạt `Ball AP@0.5 = 0.6742`, `Ball COCO mAP = 0.3397`, `Ball Center Recall (r = 5 px) = 77.78%` (`F1 = 0.8184`), vượt rõ rệt Baseline zero-shot **E0** (`0.1843` / `23.08%`) và mô hình fine-tune **E1** ở `640` (`0.4816` / `57.14%`), đi kèm mức đánh đổi nhẹ về tỷ lệ báo nhầm trên ảnh không bóng (`0.1985` so với `0.1317` của E1, vẫn trong giới hạn `≤ 0.25`).
  - *Trên tập Held-Out Test (`2,692` ảnh, cấu hình chốt chấm ở ngưỡng khóa `0.20` từ Validation; tập Test không dùng để chọn mô hình hay chỉnh ngưỡng):* Đạt **`Ball AP@0.5 = 0.6660`**, **`Ball AP11 = 0.6576`**, **`Ball COCO mAP = 0.3091`**, **`Ball Center Recall (r = 5 px) = 78.27%`** (`F1 = 81.50%`; tại `r = 10 px` đạt `81.50%` Recall / `84.86%` F1), **`Person AP@0.5 = 0.9728`**, **`Person AP11 = 0.9058`**, **`Person COCO mAP = 0.7254`**, **`0-Ball FP/img = 0.1884`** và **`Overall mAP@0.5 = 0.8194`** — vượt mốc mạnh nhất **YOLOv8n** ở `1200` của Moutselos & Maglogiannis (2023) [1] (`Ball AP11 = 0.5361`, `COCO mAP = 0.2362`, `Recall r = 5 px = 70.7%`, `Person COCO mAP = 0.7025`) trên toàn bộ chỉ số lớp `ball` và `Person COCO mAP` (ngang bằng ở trần bão hòa `Person AP11 = 0.9058`, lưu ý bản chốt dùng 3 lượt suy luận offline `~93–100 ms/ảnh` và nguồn tiền huấn luyện Objects365 + COCO). Chế độ suy luận đơn lượt `1408`/`1536` của riêng bộ phát hiện đạt **`~24–30 FPS`** (chưa tính chi phí Tracking và giải mã video).

**Từ khóa:** *Object Detection, Football Analysis, Small Object Detection, YOLO26, Weighted Boxes Fusion, Test-Time Augmentation, ByteTrack, Kalman Filter, SoccerNet_v3_H250, Deep Learning.*

---

# Danh mục các từ viết tắt

| Từ viết tắt | Ý nghĩa đầy đủ |
| :--- | :--- |
| AI / CV / DL | Artificial Intelligence / Computer Vision / Deep Learning |
| AP / AP11 / mAP | Average Precision / 11-point AP (IoU > 0.5) / mean Average Precision |
| AMP | Automatic Mixed Precision (độ chính xác hỗn hợp FP16/FP32) |
| EDA | Exploratory Data Analysis (phân tích khám phá dữ liệu) |
| FPN | Feature Pyramid Network (các tầng đặc trưng P2, P3, P4, P5) |
| FPS | Frames Per Second (số khung hình trên giây) |
| FN / FP / TP | False Negative / False Positive / True Positive |
| GT | Ground Truth (nhãn chuẩn thực tế) |
| IoA / IoU | Intersection over Area / Intersection over Union |
| NBS | Nominal Batch Size (kích thước lô hiệu dụng bằng 64 cho cộng dồn gradient) |
| NMS | Non-Maximum Suppression |
| SAHI | Slicing Aided Hyper Inference (suy luận cắt lát chồng lấn cho ảnh phân giải cao) |
| STAL | Small-Target-Aware Label Assignment (trong YOLO26) |
| TTA | Test-Time Augmentation (tăng cường đa góc nhìn tại thời điểm suy luận) |
| WBF | Weighted Boxes Fusion (hợp nhất khung bao có trọng số theo độ tin cậy) |

---

# CHƯƠNG 1: BUSINESS REQUIREMENT & PROBLEM DEFINITION

## 1.1 Business Requirement

### Khái niệm và vai trò
Business Requirement là quá trình thu thập, phân tích và xác nhận nhu cầu nghiệp vụ của các bên liên quan, nhằm hiểu rõ bài toán thực tế trước khi chuyển hóa thành bài toán trí tuệ nhân tạo.

### Bối cảnh nghiệp vụ
Huấn luyện viên và chuyên viên phân tích (analyst) cần bóc tách băng hình trận đấu sau mỗi vòng đấu để rút kinh nghiệm chiến thuật; theo khảo sát quy trình thực tế tại giải hạng nhất Phần Lan [14], thao tác bóc băng và gắn thẻ thủ công tốn nhiều giờ cho mỗi trận đấu.

### Quy trình hiện tại
Quay trận → cắt và gắn thẻ (tag) clip thủ công → vẽ chú thích chiến thuật → trình bày cho đội bóng (chu kỳ lặp theo tuần).

### Đối tượng sử dụng và khó khăn hiện tại
- **Người sử dụng:** Huấn luyện viên, chuyên viên phân tích video, cầu thủ, ban quản lý câu lạc bộ.
- **Khó khăn:** Gắn thẻ thủ công tốn thời gian; giải pháp thương mại (Hudl, Catapult, Veo) chi phí cao; thiếu dữ liệu tọa độ tự động; công cụ phân mảnh.
- **Điều quan trọng nhất & Ngoại lệ thực tế:** Biết chính xác ai và bóng ở đâu trong từng khung hình; ngoại lệ gồm bóng rất nhỏ, bay nhanh, nhòe chuyển động, bị che khuất bởi cầu thủ, nhiều cầu thủ đứng sát nhau, đa dạng góc máy (trực tiếp *live* so với phát lại *replay*) và độ phân giải (`720p`/`1080p`).

### Mong muốn
Xây dựng hệ thống hỗ trợ phân tích trận bóng đá tự động chi phí thấp (chỉ hỗ trợ ra quyết định, không thay thế huấn luyện viên), với đầu vào được cung cấp là bộ dữ liệu `SoccerNet_v3_H250`.

---

## 1.2 Problem Definition

### Tên đề tài
Xây dựng hệ thống phân tích trận bóng đá từ video truyền hình bằng thị giác máy tính; hoàn thành tối thiểu: mô hình Object Detection cầu thủ và bóng.

### Hướng nghiên cứu chính
Tự động hóa (*Automation* — xử lý offline trên video/khung hình truyền hình ở độ chính xác tối đa với 3-View WBF TTA đạt `~10.8 FPS`), kết hợp tách hồ sơ suy luận đơn lượt gọn nhẹ (`1408`/`1536`) đạt **`~24–30 FPS` cho riêng bộ phát hiện** (chưa bao gồm chi phí Tracking và giải mã/mã hóa video) làm nền tảng mở rộng theo dõi video gần thời gian thực.

### Phân rã bài toán

| Số thứ tự | Bài toán | Đầu vào | Đầu ra | Mức yêu cầu |
| :---: | :--- | :--- | :--- | :---: |
| 1 | Object detection | Hình ảnh RGB | Khung bao + lớp + độ tin cậy | Bắt buộc |
| 2 | Multi-object tracking | Chuỗi khung hình | Mã định danh từng người & quỹ đạo bóng liên tục | Mở rộng *(nguyên mẫu đã kiểm chứng kịch bản)* |
| 3 | Team assignment | Vùng ảnh cầu thủ | Nhãn đội bóng | Mở rộng |
| 4 | Pitch mapping | Khung hình + điểm mốc sân | Tọa độ trên sơ đồ sân | Mở rộng |
| 5 | Analytics | Tọa độ + định danh + đội | Quãng đường, tốc độ, đội hình | Mở rộng |

![Luồng phát triển các bài toán trong hệ thống phân tích bóng đá](figures/ch1_fig1_task_flow.png)

*Hình 1.1: Luồng phát triển các bài toán từ phát hiện đối tượng (bắt buộc) đến theo dõi chuỗi thời gian và phân tích chiến thuật (mở rộng).*

- **Đầu vào:** Ảnh / khung hình RGB độ phân giải `1280×720` hoặc `1920×1080`.
- **Đầu ra:** Tập dự đoán dạng $[x_1, y_1, x_2, y_2, c \in \{\text{ball}, \text{person}\}, s]$ (kèm mã định danh và trạng thái quỹ đạo khi vận hành trên chuỗi video).

### Mục tiêu và tiêu chí
- **Mục tiêu tổng thể:** Đặt nền móng hệ thống phân tích bóng đá tự động từ video truyền hình.
- **Mục tiêu tối thiểu bắt buộc (Task 1):** Huấn luyện mô hình phát hiện tốt cả `ball` và `person`, trong đó `ball` là lớp quyết định.
- **Tiêu chí đánh giá định lượng (tách rõ theo từng tập dữ liệu):**
  1. *Trên tập Validation (`2,726` ảnh):* Vượt rõ rệt Baseline zero-shot E0 (`Ball AP@0.5 = 0.1843`, `Center r = 5 px Recall = 23.08%`, `Person AP@0.5 = 0.8607`) và kiểm soát tỷ lệ báo nhầm trên ảnh không bóng (`0-ball FP/img ≤ 0.25`).
  2. *Trên tập Held-Out Test (`2,692` ảnh):* Cạnh tranh/vượt mốc mạnh nhất của bài báo gốc Moutselos & Maglogiannis (2023) — `YOLOv8n` ở độ phân giải `1200` (`Ball AP11 ≥ 0.5361`, `Ball COCO mAP ≥ 0.2362`, `Ball Center r = 5 px Recall ≥ 0.707`, `Person COCO mAP ≥ 0.7025`).
  3. *Kỷ luật đánh giá:* Tách bạch hoàn toàn Validation và Held-Out Test (tuyệt đối không dùng tập Test để chọn mô hình, checkpoint hay ngưỡng tin cậy), có phân tích lỗi theo lát cắt và minh họa suy luận tái lập được.

### Phạm vi thực hiện

| Số thứ tự | Bài toán | Phạm vi | Trạng thái |
| :---: | :--- | :---: | :--- |
| 1 | Object detection (`ball`, `person`) | Bắt buộc | Hoàn thành trọn 80 epoch + tối ưu suy luận |
| 2 | Multi-object tracking (Video) | Mở rộng | Đã xây dựng nguyên mẫu ByteTrack + Ball Kalman & nội suy 1–5 frame *(chưa đo MOT trên tập video có nhãn ID)* |
| 3 | Team assignment | Mở rộng | Hướng phát triển tiếp theo |
| 4 | Pitch mapping | Mở rộng | Hướng phát triển tiếp theo |
| 5 | Analytics | Mở rộng | Hướng phát triển tiếp theo |

### Sản phẩm bàn giao
- Bộ trọng số mô hình chốt E2 (`YOLO26n` mốc 50 / Epoch 51, dung lượng `5.30 MB`) kèm thông số cấu hình suy luận cho hai chế độ (tối đa độ chính xác offline và đơn lượt tốc độ cao cho video).
- Pipeline học sâu chuẩn hóa (kiểm toán và loại trùng dữ liệu, huấn luyện lặp có kiểm soát, chọn checkpoint ưu tiên bóng, tối ưu suy luận, đánh giá tách lớp, kiểm toán mâu thuẫn nhãn và nguyên mẫu theo dõi chuỗi video).
- Bộ dữ liệu mẫu minh họa kèm các biểu đồ EDA, theo dõi hội tụ 80 epoch, đối chiếu chiến lược suy luận, đối chiếu benchmark và thư viện phân tích lỗi (*Error Gallery* + *Label Audit Gallery*).
- Bộ tài liệu báo cáo phân tích thực nghiệm, đánh giá mô hình và minh họa suy luận trực quan trên ảnh và video.

### Ràng buộc và rủi ro
- **Ràng buộc:** Chỉ sử dụng trọng số tiền huấn luyện tổng quát công khai của kiến trúc (Objects365 + COCO cho YOLO26, không dùng trọng số bóng đá bên thứ ba); không tinh chỉnh siêu tham số hay chọn ngưỡng trên tập Test; tuân thủ giấy phép dữ liệu `CC BY 4.0`; đảm bảo khả năng huấn luyện khả thi và toàn bộ suy luận chạy ổn định trên GPU tiêu dùng **`8 GB VRAM`** (giai đoạn huấn luyện sau của E2 từ Epoch 48–80 được tăng tốc trên GPU máy chủ `A100 40 GB` với cùng kích thước lô hiệu dụng `64` để rút ngắn thời gian thực nghiệm).
- **Các rủi ro chính và phương án kiểm soát:** Ôm nhiều bài toán vượt phạm vi, bóng quá nhỏ ở độ phân giải `640`, rò rỉ trận đấu giữa các tập dữ liệu, bão hòa và quá khớp định vị nhẹ khi huấn luyện dài (`> 65` epoch), nhiễu nhãn dữ liệu gốc, gộp chung các vai trò người vào lớp `person`, và báo nhầm đơn khung trên ảnh không có bóng.

---

# CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ NGHIÊN CỨU LIÊN QUAN

## 2.1 Bài toán Object Detection và Thách thức

**Phát hiện đối tượng (Object Detection)** đồng thời xác định vị trí và nhãn lớp của mọi đối tượng trong ảnh RGB đầu vào dưới dạng $[x_1, y_1, x_2, y_2, c, s]$, với $(x_1, y_1, x_2, y_2)$ là khung bao (*bounding box*), $c \in \{\text{ball}, \text{person}\}$ là nhãn lớp và $s \in [0, 1]$ là độ tin cậy. Trong phát hiện đối tượng hiện đại có 3 hướng kiến trúc chính: họ **Two-stage** (như Faster R-CNN — tách bước đề xuất vùng nên độ trễ cao), họ **One-stage CNN** (họ YOLO — dự đoán trực tiếp trong một lượt lan truyền qua 3 khối **Backbone**, **Neck FPN/PAN** và **Detection Head**), và họ **End-to-End Transformer thời gian thực** (như RT-DETR [10], RF-DETR [11] dùng bộ giải mã truy vấn đối tượng thay thế NMS).

**Nút thắt Stride với vật thể nhỏ (*Small Object Detection*):** Bộ phát hiện chuẩn dự đoán trên 3 tầng đặc trưng `P3 (stride 8)`, `P4 (stride 16)` và `P5 (stride 32)`. Khi quả bóng sau bước co giãn giữ tỷ lệ (*letterbox resize*) nhỏ hơn **`8 px`**, đối tượng co lại dưới 1 ô lưới của tầng `P3` nên đặc trưng dễ hòa lẫn nền cỏ hoặc giày cầu thủ — đây là động lực trực tiếp cho việc tăng độ phân giải đầu vào (`640 → 1280`) trước khi cân nhắc bổ sung tầng `P2 (stride 4)`. Về chiến lược huấn luyện, đồ án áp dụng **Transfer Learning (Fine-tuning)** từ trọng số tiền huấn luyện tổng quát của **YOLO26** (được tiền huấn luyện quy mô lớn trên **Objects365** rồi tinh chỉnh trên **COCO** [9], có sẵn lớp `person` và `sports ball`) để thu hẹp khoảng cách miền dữ liệu (*domain gap*) sang khung hình bóng đá truyền hình góc xa, giàu nhòe chuyển động (*motion blur*) và che khuất.

---

## 2.2 Kiến trúc YOLO26, Tối ưu Suy luận và Theo dõi Chuỗi Thời gian

Đồ án sử dụng **`YOLO26n`** [9] (`2.39M` tham số sau hợp nhất tầng chuẩn hóa, `5.4 GFLOPs`) nhờ 3 cơ chế phù hợp với đặc thù bài toán cầu thủ và quả bóng (**Hình 2.1**):

- **Suy luận End-to-End không cần NMS hậu kỳ:** NMS truyền thống phụ thuộc ngưỡng trùng lắp cố định và tăng độ trễ biến thiên khi cảnh đông cầu thủ. YOLO26 dùng cơ chế **Dual-Label Assignment** kết hợp hai nhánh trong hàm mất mát: nhánh phụ trợ *one-to-many* (chọn tối đa `10` ứng viên) tăng cường tín hiệu gradient lúc huấn luyện, còn nhánh *one-to-one* (chọn `1` ứng viên) xuất trực tiếp 1 khung cho mỗi đối tượng khi suy luận mà không cần NMS hậu kỳ; đồng thời bỏ hồi quy phân phối DFL và tối ưu trực tiếp tổng mất mát định vị (CIoU + L1) và phân loại (BCE).
- **STAL (*Small-Target-Aware Label Assignment*) [9]:** Nhằm khắc phục tình trạng vật thể cực nhỏ (nhỏ hơn bước lưới cơ sở `8 px` của tầng `P3`) bị thiếu ứng viên dương trong gán nhãn động, cơ chế STAL trong triển khai tiêu chuẩn của YOLO26 (3 tầng bước lưới `8, 16, 32`) tạm thời nới sàn mọi cạnh khung chuẩn nhỏ hơn `16 px` (hoặc `8 px` khi có tầng `P2`) lên ngưỡng sàn tương ứng trong bước chọn ứng viên dương, trong khi giữ nguyên khung chuẩn gốc khi tính mất mát hồi quy.
- **Bộ tối ưu `MuSGD` [9] & Cộng dồn Gradient:** `MuSGD` kết hợp cập nhật trực giao kiểu *Muon* (cho ma trận trọng số 2D) với *SGD*. Khi giảm kích thước lô thực tế ở độ phân giải `1280` do giới hạn `8 GB VRAM`, cố định kích thước lô hiệu dụng (*nominal batch size*) bằng `64` giúp giữ nguyên quy mô cập nhật gradient qua mọi thí nghiệm.

Để khắc phục các điểm nghẽn còn lại sau khi mô hình đơn khung đã hội tụ, đồ án bổ sung hai tầng phương pháp học sâu nối tiếp:
- **Tối ưu thời điểm suy luận không cần huấn luyện lại (*Inference-Time Optimization*):** Khảo sát tăng độ phân giải suy luận (`1408`/`1536`), **TTA kết hợp Weighted Boxes Fusion (WBF)** [6] **tách biệt theo từng lớp** (chỉ gộp các khung cùng nhãn `ball` với `ball`, `person` với `person` qua 3 góc nhìn ảnh gốc, lật ngang và phóng tỷ lệ lớn, đồng thời tự động hạ điểm báo nhầm chỉ xuất hiện ở 1 góc nhìn), và **SAHI** [8] (cắt ảnh `1080p` thành các ô chồng lấn kết hợp lượt suy luận toàn khung để bảo toàn đối tượng lớn).
- **Theo dõi chuỗi thời gian cho Video (*Temporal Tracking*):** Kết hợp **ByteTrack** [7] (liên kết hai giai đoạn theo ngưỡng tin cậy cao trước và ngưỡng tin cậy thấp cho các quỹ đạo đang hoạt động nhằm giữ danh tính cầu thủ xuyên che khuất) với **Bộ lọc Kalman 2D** [12] kèm nội suy Hermite ngắn hạn (`1–5` khung hình) cho quả bóng để lọc báo nhầm đơn khung và nối mượt đoạn bóng bị che khuất thoáng qua.

![Hình 2.1: Kiến trúc One-Stage NMS-Free của YOLO26n và nút thắt Stride P3 (8 px) giữa 640 và 1280.](figures/ch2_fig1_yolo26_stride_stal.png)

*Hình 2.1: (a) Kiến trúc One-Stage NMS-Free của YOLO26n kết hợp STAL và Dual-Label Assignment; (b) Nút thắt stride `P3 = 8 px` ở `640` so với `1280`.*

---

## 2.3 Chỉ số Đánh giá

Do sự chênh lệch lớn về kích thước giữa `person` và `ball`, hệ chỉ số được tính **tách riêng từng lớp** ở chế độ suy luận từng khung hình độc lập:

1. **IoU, Precision, Recall, F1 và AP:** Với $\text{IoU} = |B_p \cap B_{gt}| / |B_p \cup B_{gt}|$, tại ngưỡng tin cậy đã chọn ta có:
   $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_1 = \frac{2PR}{P + R}$$
   Diện tích đường cong Precision–Recall được đo theo hai chuẩn: **`AP@0.5` / `AP@0.5:0.95` (tích phân nội suy chuẩn COCO)** để đánh giá độ khít khung bao, và **`AP11` (trung bình 11 mốc Recall $\{0.0, 0.1, \dots, 1.0\}$ tại $\text{IoU} > 0.5$)** để đối chiếu cùng định nghĩa thước đo với bài báo gốc. Lưu ý đặc tính toán học của `AP11`: với lớp dễ như `person` có Recall cực đại tiệm cận nhưng nhỏ hơn `1.0` (khoảng `0.96–0.98`), mốc mẫu thứ 11 tại $r = 1.0$ luôn nhận giá trị `0`, tạo ra **trần bão hòa cứng $10/11 \approx 0.9091$**; do đó `Person AP11` thường hội tụ sát `~0.906` và thấp hơn khoảng `~0.067` so với `Person AP@0.5` (`~0.973`), trong khi lớp `ball` có Recall cực đại thấp hơn nên chênh lệch giữa hai chuẩn nhỏ hơn nhiều (`~0.008`).
2. **Chỉ số đặc thù quả bóng (`Center-Distance` & `0-Ball FP/img`):** Một dự đoán bóng khớp đúng nếu khoảng cách tâm thỏa mãn $d = \sqrt{(x_p - x_{gt})^2 + (y_p - y_{gt})^2} \le r$ (với $r \in \{5, 10\}\text{ px}$). Như minh họa ở **Hình 2.2**, trên bóng nhỏ góc xa (`10–16 px`), `r = 5 px` phản ánh sát chất lượng định vị cho bài toán theo dõi (*tracking*); ngược lại trên bóng cận cảnh lớn (`50–200 px`), `r = 5 px` có thể phạt cả khung có `IoU > 0.80` nên phải báo cáo song song với `AP`. Ngoài ra, **`0-Ball FP/img`** đo số báo nhầm trung bình trên nhóm `21.7%` ảnh không có bóng nhằm kiểm soát hiện tượng ảo giác bóng.
3. **Hiệu năng suy luận:** Đo độ trễ suy luận trung bình trên GPU, tổng thời gian xử lý toàn khung (trung bình và phân vị thứ 95) và tốc độ khung hình $\text{FPS} = 1000 / \text{tổng thời gian khung (ms)}$.

![Hình 2.2: So sánh tiêu chí IoU và khoảng cách tâm (r = 5 px) trên bóng nhỏ góc xa và bóng cận cảnh.](figures/ch2_fig2_iou_vs_center_distance.png)

*Hình 2.2: (a) Bóng nhỏ `12×12 px` lệch `3.6 px` tụt `IoU = 0.45` nhưng vẫn trúng tâm `≤ 5 px`; (b) Bóng cận cảnh `140×140 px` rất khít (`IoU = 0.87`) nhưng lệch `7.2 px` bị `r = 5 px` đánh trượt.*

---

## 2.4 Các Bài Nghiên cứu Liên quan

- **SoccerNet-v3 (Cioppa et al., 2022) [3]:** Bộ dữ liệu gốc gồm `33,986` khung hình đa góc nhìn (`1,324,732` khung bao cho 7 nhóm người và bóng trong cuộc), gắn nhãn thủ công bởi 83 sinh viên.
- **SoccerNet-Tracking (Cioppa et al., 2022) [4]:** Mở rộng sang theo dõi đa đối tượng (`200` clip 30 giây + 1 hiệp 45 phút, `25 FPS`), chỉ rõ nhòe chuyển động (*motion blur*) và che khuất (*occlusion*) là nút thắt lớn nhất của bài toán quả bóng.
- **Moutselos & Maglogiannis (2023) [1, 2] — Nghiên cứu đối chiếu chính:** Lọc từ SoccerNet-v3 các khung hình quay xa (chiều cao tối đa của người `≤ 250 px`), gộp 7 nhóm người thành `person` để công bố bộ dữ liệu **`SoccerNet_v3_H250`** [2] (`19,786` ảnh, chia theo trận `14,368 / 2,726 / 2,692`, giấy phép CC BY 4.0) và so sánh **FootAndBall** (Komorowski et al., 2020) [5] (`0.20M` tham số, huấn luyện từ đầu) với **YOLOv8n** (`3.01M` tham số, fine-tune ở `640` và `1200`) trên RTX 3080 ở chế độ suy luận từng khung hình độc lập (**Bảng 2.1**).

**Bảng 2.1:** Kết quả benchmark gốc (Table I) trên tập Test `SoccerNet_v3_H250` theo Moutselos & Maglogiannis (2023).

| Mô hình (Tập Test — `2,692` ảnh) | Tham số | Person AP11 | Person COCO mAP | Ball AP11 | Ball COCO mAP | Ball Recall (`r=5px`) | Thời gian (ms) |
| :--- |---:|---:|---:|---:|---:|---:|---:|
| FootAndBall gốc / huấn luyện lại (`200` ep) | 0.20M | 0.3254 / 0.3905 | 0.0771 / 0.1045 | 0.0096 / 0.0165 | 0.0003 / 0.0029 | 0.022 / 0.678 | 9.5 / 9.4 |
| YOLOv8n COCO gốc (`640`) | 3.01M | 0.7127 | 0.5195 | 0.1333 | 0.0370 | 0.118 | 7.2 / 9.0 |
| YOLOv8n fine-tune (`640`) | 3.01M | 0.9052 | 0.6824 | 0.3093 | 0.1207 | 0.410 | 7.3 / 9.2 |
| **YOLOv8n fine-tune (`1200`, Ep 56)** | **3.01M** | **0.9058** | **0.7025** | **0.5361** | **0.2362** | **0.707** | **7.4 / 10.2** |

*Ghi chú cột Thời gian (Bảng 2.1):* Với dòng FootAndBall, dấu `/` phân tách *(bản gốc / bản huấn luyện lại)*; với nhóm YOLOv8n, dấu `/` phân tách *(thời gian suy luận mạng / tổng thời gian cả tiền–hậu xử lý)* đo trên RTX 3080.

Bài báo gợi mở rất rõ vai trò quan trọng của việc nâng độ phân giải (`640 → 1200`) đối với lớp `ball` (`COCO mAP` `0.1207 → 0.2362`, `Recall` `0.410 → 0.707`), tuy nhiên nghiên cứu gốc thay đổi đồng thời cả kích thước lô và điểm dừng sớm giữa hai mốc. Bên cạnh đó, nghiên cứu gốc chưa khảo sát kiến trúc NMS-free có STAL (`YOLO26n`), chưa tối ưu chọn checkpoint ưu tiên quả bóng, chưa khai thác tối ưu suy luận không cần huấn luyện lại (WBF TTA / SAHI), chưa đo tỷ lệ báo nhầm trên ảnh `0-ball` và chưa kết hợp phân tích lát cắt lỗi với tầng theo dõi thời gian (tương tự luồng hệ thống mở rộng như Football-PitchVision [13]) — đây là các khoảng trống thực nghiệm mà đồ án hướng tới khắc phục.

---

# CHƯƠNG 3: DỮ LIỆU VÀ KỸ THUẬT XỬ LÝ DỮ LIỆU

## 3.1 Tổng quan và Thu thập Dữ liệu

- **Nguồn gốc, quy mô & bản quyền:** Bản gốc `SoccerNet_v3_H250` v1.0 [2] công bố trên Zenodo (DOI `10.5281/zenodo.7808511`, đã xác minh toàn vẹn dữ liệu, giấy phép **CC BY 4.0**).
- **Đặc trưng dữ liệu:**
  - `19,786` ảnh tĩnh rời RGB 3 kênh thuộc `399` trận đấu (`290` tập huấn luyện / `55` tập kiểm định / `54` tập kiểm thử) từ 6 giải đấu châu Âu mùa 2014–2017.
  - `289,690` khung bao thuộc **2 lớp:** `ball` (`15,502` khung bao) và `person` (`274,188` khung bao, gộp cầu thủ, thủ môn, trọng tài và ban huấn luyện).
  - Quy tắc gán nhãn: chỉ gắn nhãn quả bóng đang trong cuộc; không gắn khán giả hoặc lực lượng an ninh; khung hình được phân loại thành nhóm trực tiếp **Live (`60.8%`)** và nhóm phát lại **Replay (`39.2%`)** dựa theo quy ước hậu tố định danh gốc của SoccerNet-v3 (đã kiểm chứng thực nghiệm qua đối chiếu trực quan cặp đồng hồ trận và phân bố kích thước bóng: trung vị `15.5 px` ở live so với `19.6 px` ở replay, `97.5%` bóng `> 60 px` thuộc nhóm replay), đồng thời ghi nhận ngoại lệ gồm đúng `11` cặp (`0.06%`) có nội dung trùng khớp tuyệt đối giữa mẫu gốc và mẫu hậu tố phát lại.

![Hình 3.1: Ảnh dữ liệu mẫu minh họa 6 tình huống điển hình trong SoccerNet_v3_H250](figures/ch3_fig1_dataset_samples.jpg)

*Hình 3.1: Dữ liệu mẫu minh họa — khung xanh lá là `person`, khung đỏ viền vàng là `ball` kèm ô phóng to 4× vùng bóng ở góc trên phải. Sáu ảnh minh họa các tình huống điển hình: (1) trực tiếp góc rộng 1080p chuẩn, (2) bóng siêu nhỏ `6×6 px` sát biển LED trắng, (3) bóng nằm trọn trong khung người (`IoA ≈ 1.0`), (4) cảnh đông 21 người có gắn nhãn HLV ở khu kỹ thuật, (5) phát lại cận cảnh sau lưới (bóng nhòe chuyển động + thủ môn bay ngang), và (6) mẫu âm hợp lệ không có bóng (`21.7%` tập dữ liệu).*

---

## 3.2 Kiểm toán và Làm sạch Dữ liệu

**Bảng 3.1:** Kết quả kiểm toán chất lượng và chiến lược làm sạch dữ liệu trên toàn bộ `19,786` ảnh (`289,690` khung bao).

| Tiêu chí kiểm toán | Nội dung kiểm tra (Audit) | Kết quả thực tế (`19,786` ảnh / `289,690` khung bao) | Quyết định xử lý |
| :--- | :--- | :--- | :--- |
| Dữ liệu hỏng | Kiểm tra khả năng đọc và giải mã toàn bộ ảnh | `0` ảnh hỏng, `100%` ảnh đọc hợp lệ | Không cần xử lý |
| Thiếu / thừa nhãn | Đối chiếu tương ứng 1–1 giữa ảnh và nhãn | `0` ảnh thiếu nhãn, `0` nhãn thừa không có ảnh | Không cần xử lý |
| Nhãn sai định dạng / trùng hộp | Kiểm tra hợp lệ lớp (`ball`/`person`), tọa độ chuẩn hóa trong `[0, 1]`, kích thước dương và hộp trùng | `0` lỗi định dạng, `0` hộp ngoài biên; phát hiện `1` cặp khung người trùng nhau (`IoU = 0.9514`) tại 1 ảnh trận Liverpool vs West Ham (tập huấn luyện) | Giữ nguyên dữ liệu gốc vì chỉ chiếm `1 / 289,690` khung bao, ảnh hưởng không đáng kể |
| Mẫu trùng lặp & rò rỉ trận | So khớp trùng lặp nội dung tuyệt đối trong từng tập và chéo giữa các tập; kiểm tra rò rỉ theo trận đấu | `0` ảnh trùng chéo giữa Train/Validation/Test; `0` trận rò rỉ chéo tập (`290 / 55 / 54`); phát hiện `10` cặp ảnh trùng nội bộ ở Train, `1` cặp ở Validation, `0` ở Test | Loại `10` bản sao dư ở tập huấn luyện ở bước tiền xử lý; giữ nguyên Validation và Test để bảo toàn so sánh công bằng với bài báo gốc |
| Nhãn rỗng | Kiểm tra các mẫu không chứa khung bao nào | `0` mẫu nhãn rỗng; mọi ảnh đều chứa ít nhất 1 đối tượng (`ball` hoặc `person`) | Không cần xử lý |

**Nguyên tắc làm sạch dữ liệu:** Loại `10` bản sao trùng nội dung tuyệt đối trên tập huấn luyện (còn `14,358` ảnh huấn luyện đã kiểm toán và loại trùng lặp); **giữ nguyên Validation (`2,726` ảnh) và Test (`2,692` ảnh)** để bảo toàn so sánh công bằng với bài báo gốc; **không xóa `4,295` ảnh `0-ball` (`21.71%`)** vì đây là mẫu âm hợp lệ dạy mô hình chống báo nhầm, và không xóa các khung bóng nhỏ.

---

## 3.3 Phân tích Khám phá Dữ liệu (EDA)

### Phân bố tập dữ liệu, độ phân giải và giải đấu

![Hình 3.2: Phân bố tập dữ liệu, độ phân giải, giải đấu và loại khung hình](figures/ch3_fig2_split_resolution_league.png)

*Hình 3.2: Phân bố các tập dữ liệu theo số ảnh/trận (a), độ phân giải (b), tỷ trọng giải đấu (c) và tỷ lệ trực tiếp/phát lại (d).*

Bộ dữ liệu gồm `19,786` ảnh từ `399` trận, chia hoàn toàn theo trận nên không có trận nào xuất hiện đồng thời ở hai tập. Hơn `98%` ảnh có độ phân giải `1280×720` (`67.90%`) hoặc `1920×1080` (`30.87%`); các kích thước hiếm còn lại chỉ xuất hiện ở tập huấn luyện. Dữ liệu thu thập từ 6 giải đấu châu Âu.

**Nhận xét định hướng phân tích:**
- Độ phân giải, tỷ lệ ảnh có bóng và tỷ lệ khung hình phát lại phân bố khá đồng đều giữa ba tập.
- Cơ cấu giải đấu có sự chênh lệch giữa các tập: Ligue 1 chiếm `10.48%` ở tập huấn luyện nhưng chỉ `1.71%` ở tập Test (`1` trận, `46` ảnh); Bundesliga là `5.80%` ở tập huấn luyện so với `11.92%` ở tập Test → cần thực hiện kiểm toán độ ổn định theo giải đấu (*League Shift Audit*) trên tập Test.
- Tập Test có `54` trận thay vì `55` như SoccerNet-v3 gốc do bộ lọc chiều cao `≤ 250 px` loại toàn bộ khung hình của một trận.
- Khoảng `39%` ảnh là khung hình phát lại (cùng khoảnh khắc từ góc máy khác), nên số tình huống độc lập thực tế ít hơn số ảnh danh nghĩa.

### Mất cân bằng lớp và mật độ đối tượng

![Hình 3.3: Phân bố mất cân bằng lớp và mật độ cầu thủ/bóng mỗi ảnh](figures/ch3_fig3_class_balance_counts.png)

*Hình 3.3: Tỷ lệ mất cân bằng giữa lớp cầu thủ và quả bóng cùng phân bố mật độ đối tượng trên mỗi khung hình.*

- Tỷ lệ `person : ball = 17.69 : 1` chưa đáng lo ngại về mặt số lượng mẫu: lớp `ball` có tới `15,502` thể hiện (`11,189` ở tập huấn luyện) là đủ lớn để bộ phát hiện hiện đại học tốt; chưa cần lấy mẫu tăng cường quá mức ngay, chỉ cần theo dõi sát `AP` và `Recall` tách riêng của `ball` trên Validation.
- Có `78.29%` ảnh chứa ít nhất `1` bóng (`15,491` ảnh) và `21.71%` ảnh không có bóng (`4,295` mẫu âm hợp lệ). Có `11` ảnh chứa `2` khung bóng (`8` ở huấn luyện, `3` ở kiểm định, `0` ở kiểm thử).
- Phân bố số người trên mỗi ảnh rất nhất quán giữa 3 tập: trung vị đều là `14` người/ảnh (phân vị `25–75%`: `11–17`, phân vị `95%`: `21–22`, tối đa `41` ở tập huấn luyện).

### Phân bố kích thước khung bao và kiểm chứng bộ lọc H250

![Hình 3.4: Phân bố kích thước khung bao cầu thủ và quả bóng theo 4 nhóm độ phân giải kèm ngưỡng lọc H250](figures/ch3_fig4_box_size_by_resolution.png)

*Hình 3.4: Phân bố kích thước pixel và kích thước chuẩn hóa của quả bóng và cầu thủ theo 4 nhóm độ phân giải (`1920×1080`, `1280×720`, `< 720p`, nhóm khác) kèm đường ngưỡng lọc H250 (`250 px`).*

- **Chênh lệch kích thước giữa hai lớp:** Lớp `ball` có kích thước gốc $\sqrt{w \times h}$ trung vị chỉ **`16.76 px`** (`14.89 px` trên `720p`, `20.96 px` trên `1080p`, tương đương `~2.0%` chiều cao ảnh), trong khi lớp `person` lớn rõ ràng hơn nhiều với chiều cao trung vị **`75.3 px`** ở `720p` và **`113.7 px`** ở `1080p` (`~10.5%` chiều cao ảnh).
- **Kiểm chứng ngưỡng lọc `H ≤ 250 px`:** Toàn bộ tập dữ liệu tuân thủ chặt ngưỡng chiều cao người lớn nhất mỗi khung (`max = 249.98 px` trên Train, `249.74 px` trên Validation, `249.15 px` trên Test), đồng thời bộc lộ 3 hệ quả thực tế của bộ lọc cứng theo pixel tuyệt đối: (i) trên nhóm `< 720p`, chiều cao người tương đối vẫn lên tới `51.9%` khung hình (so với tối đa `23.1%` ở `1080p`); (ii) `101` ảnh không có người (`0.51%`, gồm `97` ảnh phát lại) đi qua bộ lọc mang theo các khung bóng cận cảnh rất lớn (tới `230×216 px`); và (iii) `622` khung cầu thủ/thủ môn nằm ngang (`w/h ≥ 2.5`) vẫn thỏa `h ≤ 250 px` dù góc quay cận.

### Mô phỏng suy giảm kích thước `ball` dưới Letterbox Resize

![Hình 3.5: Mô phỏng suy giảm kích thước quả bóng sau co giãn giữ tỷ lệ ở các đầu vào 640, 960 và 1280](figures/ch3_fig5_ball_scale_after_resize.png)

*Hình 3.5: Phân bố kích thước quả bóng sau co giãn giữ tỷ lệ và tỷ lệ quả bóng co nhỏ xuống dưới cả 4 mốc ngưỡng `< 4 px`, `< 8 px`, `< 12 px`, `< 16 px` tại các đầu vào `640`, `960` và `1280`.*

- Ở đầu vào **`640`**: có **`2.5%` bóng `< 4 px`**, **`59.5%` bóng `< 8 px`** (dưới bước lưới tầng `P3`), **`86.4%` bóng `< 12 px`** và **`93.9%` bóng `< 16 px`** → suy giảm độ chi tiết đặc trưng rất mạnh.
- Ở đầu vào **`1280`**: tỷ lệ giảm mạnh xuống **`0.0% < 4 px`**, chỉ còn **`2.5% < 8 px`**, **`28.3% < 12 px`** và **`59.5% < 16 px`** (trung vị tăng gấp đôi từ `7.3 px` lên `14.6 px`) → cơ sở định lượng trực tiếp chọn **E2 (`1280`)** là thí nghiệm ưu tiên số 1.

### Phân bố không gian, mức chồng lấn bóng–người và tỷ lệ khung hình

![Hình 3.6: Bản đồ nhiệt phân bố không gian tâm bóng và tâm cầu thủ](figures/ch3_fig6_spatial_heatmaps.png)

*Hình 3.6: Bản đồ nhiệt phân bố không gian chuẩn hóa của tâm quả bóng và tâm cầu thủ — cả hai lớp đều tập trung dày đặc quanh dải trung tâm khung hình (góc máy theo bóng), rất ít xuất hiện sát rìa khung (`~2.1%` ở vùng biên `≤ 10%`).*

![Hình 3.7: Mức chồng lấn bóng–người theo IoA và phân bố tỷ lệ khung hình](figures/ch3_fig7_occlusion_and_outliers.png)

*Hình 3.7: Phân bố mức chồng lấn bóng–người theo 4 nhóm loại trừ nhau (tổng bằng `100%`, kèm mốc tích lũy ở phụ đề) và phân bố tỷ lệ khung hình (`w / h`) ở thang log cho hai lớp `ball` và `person`.*

Để định lượng mức độ quả bóng nằm sát hoặc bên trong khung cầu thủ, đồ án sử dụng chỉ số **Intersection over Area (`IoA`)** tính trên diện tích khung bóng:
$$\text{IoA} = \frac{|B_{\text{ball}} \cap B_{\text{person}}|}{|B_{\text{ball}}|}$$
trong đó $B_{\text{ball}}$ là khung nhãn chuẩn của bóng và $B_{\text{person}}$ là khung cầu thủ giao lớn nhất. Trên toàn bộ `15,502` quả bóng (**Hình 3.7**):
- **Phân loại 4 nhóm loại trừ nhau (tổng đúng `100.0%`):** Bóng cô lập `IoA = 0` chiếm **`52.7%`** (`8,167`); chạm nhẹ `0 < IoA < 0.5` chiếm **`16.0%`** (`2,483`); chồng lấn nặng `0.5 ≤ IoA < 0.95` chiếm **`15.4%`** (`2,382`); và nằm gần trọn trong khung người `IoA ≥ 0.95` chiếm **`15.9%`** (`2,470`).
- **Cách đọc tích lũy lồng nhau (không cộng trực tiếp với nhau):** Tổng cộng có **`47.32%`** quả bóng có tiếp xúc khung người (`IoA > 0`), trong đó **`31.30%`** chồng lấn từ một nửa diện tích trở lên (`IoA ≥ 0.5`) và **`15.93%`** nằm gần trọn trong khung người (`IoA ≥ 0.95`). Lưu ý rằng `IoA ≥ 0.5` đo mức chồng lấn của khung hình chữ nhật 2D (gồm cả bóng che khuất một phần lẫn bóng bay phía trước thân cầu thủ) → đây là trục phân tích lỗi trọng yếu nhất khi đánh giá mô hình và là cơ sở khảo sát bổ sung tầng theo dõi chuỗi thời gian.
- **Tỷ lệ khung hình (`w / h`):** Khung bóng có trung vị `1.01` nhưng đuôi kéo dài tới `3.43` do nhòe chuyển động (*motion blur*); khung người có trung vị `0.46` với `622` trường hợp `w / h ≥ 2.5` (thủ môn đổ người/cầu thủ nằm ngang).

---

# CHƯƠNG 4: PHƯƠNG PHÁP ĐỀ XUẤT VÀ THIẾT KẾ HỆ THỐNG

## 4.1 Tổng quan Kiến trúc Hệ thống

Luồng xử lý học sâu từ đầu vào đến đầu ra gồm **6 giai đoạn nối tiếp** (**Hình 4.1**), liên thông chặt chẽ từ Phát hiện đơn khung hình (Task 1) sang Theo dõi chuỗi thời gian cho Video (Task 2):
1. **Khung hình RGB đầu vào:** Ảnh hoặc chuỗi khung hình trận đấu độ phân giải `1280×720` hoặc `1920×1080`, 3 kênh màu trong dải `[0, 255]`.
2. **Tiền xử lý bảo toàn tỷ lệ:** Co giãn giữ nguyên tỷ lệ khung hình kèm đệm viền (*letterbox resize*) về kích thước vuông mục tiêu (`640×640` ở E0/E1 hoặc `1280×1280` ở E2) và chuẩn hóa tuyến tính `[0, 255] → [0, 1]` tương thích trọng số tiền huấn luyện tổng quát.
3. **Suy luận mạng `YOLO26n` (End-to-End):** Lan truyền qua Backbone → FPN/PAN Neck (`P3/P4/P5`) → Dual-Assignment Head xuất trực tiếp ứng viên khung bao ở nhánh *one-to-one* không cần NMS hậu kỳ.
4. **Tối ưu suy luận và tách ngưỡng theo lớp:** Áp dụng hai hồ sơ vận hành tối ưu từ Validation: (i) **3-View Multi-Scale WBF TTA** (`1280` gốc + `1280` lật ngang + `1536` gốc, **hợp nhất WBF tách riêng từng lớp** để không trộn nhãn giữa `ball` và `person`, ngưỡng bóng `0.20`) cho chế độ độ chính xác tối đa offline; và (ii) **suy luận đơn lượt `1408`/`1536`** (ngưỡng bóng `0.25`) đạt `~24–30 FPS` cho riêng bộ phát hiện (chưa gồm chi phí Tracking và giải mã video). Cả hai chế độ đều giữ ngưỡng người `0.25`.
5. **Đầu ra khung bao cấu trúc:** Tập khung bao $[x_1, y_1, x_2, y_2, c \in \{\text{ball}, \text{person}\}, s]$ quy đổi về tọa độ pixel gốc.
6. **Tầng Theo dõi chuỗi thời gian cho Video (Task 2 — Nguyên mẫu):** Kết nối trực tiếp đầu ra phát hiện vào **ByteTrack** [7] (giữ mã định danh cầu thủ ổn định) và **Bộ lọc Kalman** [12] kết hợp nội suy Hermite ngắn hạn `1–5` khung hình cho quả bóng nhằm lọc báo nhầm đơn khung và bù đoạn bóng bị che khuất thoáng qua.

![Hình 4.1: Kiến trúc tổng thể pipeline học sâu 6 giai đoạn từ phát hiện đối tượng đến theo dõi chuỗi video.](figures/ch4_fig1_pipeline_clean.png)

*Hình 4.1: Luồng xử lý 6 giai đoạn từ khung hình RGB đầu vào đến phát hiện đối tượng, tối ưu suy luận tách lớp và nguyên mẫu theo dõi chuỗi video.*

---

## 4.2 Mô hình Baseline (E0) và Lý do Lựa chọn

Đồ án chọn **`YOLO26n` tiền huấn luyện tổng quát (Objects365 + COCO [9])** (chưa fine-tune, đầu vào `640`, ánh xạ trực tiếp 2 lớp tương ứng `sports ball → ball` và `person → person`, lọc bỏ 78 lớp còn lại) làm **Baseline E0** vì 3 lý do phương pháp:
- **Thiết lập mốc đáy khách quan:** Đo chính xác năng lực *zero-shot* của bộ phát hiện tổng quát trên khung hình bóng đá truyền hình, từ đó tách bạch lợi ích ròng của *domain fine-tuning* (`E1`), *nâng độ phân giải* (`E2`) và *tối ưu suy luận không cần huấn luyện lại*.
- **Phù hợp ràng buộc GPU hạn chế:** Phiên bản *nano* chỉ có `2.39M` tham số sau hợp nhất tầng (`5.4 GFLOPs`), giúp thực hiện nhiều vòng kiểm chứng và huấn luyện khả thi ở độ phân giải `1280` trên GPU `8 GB VRAM`.
- **Tương thích kiến trúc với bài toán bóng nhỏ:** Tích hợp sẵn cơ chế suy luận End-to-End NMS-free và gán nhãn nhận thức vật nhỏ **STAL**.

---

## 4.3 Chi tiết Mô hình, Tiêu chí Chọn Checkpoint và Thiết lập Huấn luyện

- **Kiến trúc `YOLO26n` (2 lớp đích):** Gồm `260` tầng khi huấn luyện (`2,504,580` tham số, `5.9 GFLOPs`) và `121` tầng sau hợp nhất chuẩn hóa lô (`2,389,978` tham số, `5.4 GFLOPs`), 3 tầng đặc trưng `P3/P4/P5` (bước lưới `8/16/32`). Khi tinh chỉnh từ bộ trọng số tiền huấn luyện tổng quát (`80` lớp đích COCO, tiền huấn luyện Objects365) sang `2` lớp đích (`ball`, `person`), nền tảng YOLO26 áp dụng cơ chế ánh xạ kế thừa theo tên lớp cho hàng trọng số phân loại lớp `person` (trùng tên giữa nguồn và đích dù thay đổi số lớp và thứ tự chỉ số), trong khi hàng phân loại lớp `ball` (khác tên so với `sports ball`) được khởi tạo mới và học thích nghi trên đặc trưng backbone tiền huấn luyện. Không đóng băng Backbone để toàn bộ mạng điều chỉnh theo đặc trưng sân cỏ và nhòe chuyển động.
- **Hàm mất mát (Dual-Label Assignment + STAL):** Kết hợp nhánh phụ trợ huấn luyện *one-to-many* (top-10) và nhánh suy luận *one-to-one* (top-1). Mỗi nhánh tối ưu tổng có trọng số gồm mất mát định vị CIoU (trọng số `7.5`), mất mát phân loại BCE (trọng số `0.5`) và hồi quy L1 trực tiếp (không dùng DFL). Cơ chế **STAL** [9] nhắm tới vật thể dưới ngưỡng bước lưới cơ sở (`8 px`) bằng cách tạm nới sàn mọi cạnh khung chuẩn nhỏ hơn `16 px` (với 3 tầng `P3/P4/P5`, hoặc `8 px` nếu dùng tầng `P2`) trong bước chọn ứng viên dương mà không thay đổi khung chuẩn hồi quy.
- **Bộ tối ưu (`Optimizer`) & Lịch học:** Đặt tường minh **`MuSGD`** (tốc độ học khởi đầu `0.01`, động lượng `0.9`, suy giảm trọng số `0.0005`) cho toàn bộ các thí nghiệm chính, tránh cơ chế tự chọn đổi ngầm giữa `MuSGD` (khi số bước `> 10,000`) và `AdamW` (khi ít bước hơn) làm sai lệch so sánh. Lịch tốc độ học gồm giai đoạn khởi động tuyến tính `3` epoch (động lượng khởi động `0.8`, tốc độ học bias `0.1`), sau đó giảm tuyến tính về `1%` giá trị đầu (`1e-4`) qua trọn `80` epoch. Tăng cường dữ liệu chuẩn chỉ bật ở tập huấn luyện (ghép ảnh *Mosaic* toàn phần và tắt ở `10` epoch cuối, co giãn tỷ lệ `±50%`, lật ngang `50%`, tắt xóa ngẫu nhiên để không xóa bóng nhỏ) và tắt hoàn toàn trên Validation và Test.
- **Chính sách lưu và chọn Checkpoint ưu tiên quả bóng (`BallRank`):** Quá trình huấn luyện duy trì song song **3 loại bản lưu**: (i) lưu định kỳ mỗi `5` epoch theo chỉ số bắt đầu từ `0` (`0, 5, ..., 50, 55, 60, ..., 75`, trong đó mốc `50` tương ứng kết thúc Epoch `51` và mốc `60` tương ứng kết thúc Epoch `61` theo đếm từ `1`); (ii) tự động ghi đè bản lưu tốt nhất ngay tại bất kỳ epoch nào lập kỷ lục mới (tạo các mốc bất kỳ như Ep `63`, `68` ở E1 hay Ep `61`, `62` ở E2); và (iii) lưu liên tục bản cuối mỗi epoch phục vụ tạm dừng và khôi phục (tạo mốc kiểm chứng trung gian Ep `28`). Sau khi hoàn tất huấn luyện, vì tiêu chí mặc định lấy trung bình `mAP@0.5:0.95` của cả 2 lớp nên lớp `person` (áp đảo gấp `17.7×`) dễ kéo lệch điểm tối ưu của `ball`, đồ án xếp hạng **đồng nhất mọi ứng viên của cả E1 lẫn E2** trên tập Validation bằng công thức `BallRank` kết hợp điều kiện bảo vệ lớp cầu thủ ($\text{AP}_{50}^{\text{person}} \ge 0.80$):
  $$\text{BallRank} = 0.40\cdot R_{\text{center}, 5\text{px}}^{\text{ball}} + 0.35\cdot \text{AP}_{50}^{\text{ball}} + 0.15\cdot \text{AP}_{50:95}^{\text{ball}} + 0.10\cdot P_{\text{center}, 5\text{px}}^{\text{ball}} - 0.15\cdot \text{FP}_{0\text{-ball}}$$

---

## 4.4 Ma trận Thí nghiệm và Căn cứ Quyết định (Chạy vs Chủ động Bỏ qua)

Mọi vòng thí nghiệm tuân thủ nguyên tắc **chỉ thay đổi đúng 1 yếu tố mỗi lần chạy**, cố định hạt giống ngẫu nhiên `42`, bộ tối ưu `MuSGD`, tốc độ học `0.01 → 1e-4`, tổng `80` epoch, cơ chế dừng sớm kiên nhẫn `20` epoch, độ chính xác hỗn hợp FP16/FP32, kích thước lô hiệu dụng cố định `64`, trên cùng phân chia dữ liệu đã kiểm toán và loại trùng lặp tuyệt đối (`14,358 / 2,726 / 2,692`) và cùng chuẩn đánh giá thống nhất (**Bảng 4.1**).

**Bảng 4.1:** Ma trận thí nghiệm có kiểm soát và căn cứ khoa học cho từng quyết định thực hiện hoặc bỏ qua.

| Giai đoạn / Run | Cấu hình & Yếu tố thay đổi (1 biến / vòng) | Trạng thái | Câu hỏi nghiên cứu & Căn cứ quyết định |
| :--- | :--- | :---: | :--- |
| **E0** | `YOLO26n` tiền huấn luyện @ `640` (Baseline zero-shot) | Hoàn thành | Xác lập mốc đáy trước khi tinh chỉnh miền bóng đá. |
| **E1** | `YOLO26n` fine-tune @ `640` (trọn `80/80` ep) | Hoàn thành | Cô lập hiệu quả *domain fine-tuning* ở độ phân giải `640`. |
| **E2** | `YOLO26n` fine-tune @ `1280` (trọn `80/80` ep) | **Hoàn thành & Chốt mốc 50 (Ep 51)** | Giải quyết nút thắt co nhỏ bóng (`< 8 px`: `59.5% → 2.5%`). |
| **Tối ưu suy luận (Bước 1)** | Thử `1408/1536`, TTA mặc định, **3-View WBF TTA**, SAHI `1080p` trên Val | **Hoàn thành & Chọn 3-View WBF** | Khai thác cải thiện không cần huấn luyện lại, kéo đều cả `720p` và `1080p`. |
| **Tracking Video (Task 2)** | ByteTrack (cầu thủ) + Ball Kalman & nội suy `1–5` frame | **Nguyên mẫu đã kiểm chứng kịch bản** | Nhắm vào `51.8%` FN có chồng lấn nặng (`IoA ≥ 0.5`) và báo nhầm đơn khung (chưa đo MOT trên tập video có nhãn ID). |
| **Kiểm toán nhãn Train** | Quét mâu thuẫn độ tin cậy `> 0.60` trên `14,358` ảnh Train | **Hoàn thành** | Ước lượng cận dưới mức sai lệch nhãn (`0.53%`), kiểm định xem có lỗi hệ thống quy mô lớn hay không. |
| *Huấn luyện thêm (`> 80` ep)* | Kéo dài thêm số epoch cho E2 | **Chủ động bỏ** | Đã đi ngang bão hòa từ **Ep 50–65**; mất mát định vị Validation nhích nhẹ ở Ep 71–80. |
| *E3 Full (`YOLO26n-P2`)* | Thêm tầng phát hiện `P2` (stride 4) ở `1280` (`2.66M`, `9.5 GFLOPs`) | **Chủ động bỏ** | Đã qua thử nghiệm ngắn (`5.04 GB` ở lô vật lý `4`), nhưng tăng **`+61%` FLOPs** (`9.5` vs `5.9` huấn luyện) và chậm hơn (`118.4` vs `99.7 s/ep`) trong khi bóng `< 8 px` ở `1280` chỉ còn `2.5%` và tầng `P2` không giải quyết che khuất. |
| *E4 Full (`YOLO26s`)* | Tăng dung lượng mô hình lên `~10M` tham số ở `1280` | **Chủ động bỏ** | Đã kiểm chứng VRAM (`5.71 GB` ở lô vật lý `4`), nhưng số tham số lớn gấp `~4×` `YOLO26n`, làm giảm biên tốc độ trong khi nút thắt còn lại của E2 là che khuất vật lý. |
| *Dò siêu tham số tự động* | Chạy nhiều vòng tinh chỉnh siêu tham số | **Chủ động bỏ** | Sai số chuẩn ước lượng trên toàn tập Validation (`2,205` quả bóng) khoảng `±0.9%` Recall, tương đương hoặc lớn hơn mức cải thiện kỳ vọng mỗi vòng chạy. |
| *RT-DETR / RF-DETR* | Đổi sang họ kiến trúc Transformer thời gian thực [10, 11] | **Chủ động ngoài phạm vi** | Giữ kiểm soát chặt trên một họ kiến trúc nhẹ (`2.39M` tham số) phù hợp ngân sách GPU 8 GB cục bộ; không đưa ra kết luận hơn kém khi chưa thực nghiệm chéo. |
| *E5 Pilot (Augmentation nhẹ)* | Giảm co giãn (`0.25`), giảm Mosaic (`0.5`), thêm *Motion Blur* (`20` ep) | **Dự phòng mở rộng** | Chỉ chạy thử nghiệm ngắn nếu còn ngân sách GPU để nhắm vào co nhỏ bóng và nhòe chuyển động. |

---

# CHƯƠNG 5: THỰC NGHIỆM, ĐÁNH GIÁ VÀ PHÂN TÍCH LỖI

## 5.1 Môi trường Phần cứng và Kiểm chứng Trước Huấn luyện

- **Phần cứng thực thi & thời gian huấn luyện:**
  - Giai đoạn kiểm chứng, huấn luyện **E1** (trọn `80` epoch), giai đoạn 1 của **E2** (`Epoch 1 → 47`, lô vật lý `8`, lô hiệu dụng `64`, VRAM đỉnh `6.03 / 8.00 GB`, tổng **`7.36 giờ`**, `564.1 giây/epoch`) và toàn bộ đo tốc độ suy luận thực hiện trên **NVIDIA GeForce RTX 4060 Laptop (`8.00 GB VRAM`)**.
  - Giai đoạn 2 của **E2** (`Epoch 48 → 80`, phục hồi liên tục cùng hạt giống và lịch tốc độ học) chạy trên **NVIDIA A100 (`40 GB VRAM`)** với lô vật lý `32` (cộng dồn `2×`, giữ nguyên lô hiệu dụng `64`) trong **`1.23 giờ`** (`133.9 giây/epoch`), nâng **tổng thời gian trọn 80/80 epoch của E2 lên `8.59 giờ`**. Toàn bộ huấn luyện và suy luận sử dụng độ chính xác hỗn hợp FP16/FP32.
- **Kiểm chứng 2 tầng trước khi huấn luyện toàn phần:**
  1. **Kiểm chứng tính nhất quán logic pipeline:** Xác minh đầy đủ tính chính xác của toàn bộ công thức đánh giá (`AP11`, `COCO AP`, khoảng cách tâm `r = 5 px`), quy trình kiểm toán/chuẩn bị dữ liệu loại trùng lặp, cơ chế chọn checkpoint ưu tiên lớp `ball` và cơ chế cách ly chống rò rỉ chọn mô hình trên tập Test.
  2. **Thử nghiệm ngắn trên tập con (`1.5%` dữ liệu, `2` epoch) kèm kiểm tra phục hồi huấn luyện liên tục:** Đạt `100%` ổn định (`0` tràn bộ nhớ) trên GPU `8 GB` với kích thước lô vật lý điều chỉnh theo kiến trúc (giữ nguyên lô hiệu dụng `64`): `E1 (640, lô 32)` = `4.77 GB`, `E2 (1280, lô 8)` = `5.79 GB`, `E3 P2 (1280, lô 4)` = `5.04 GB` (xác minh kế thừa trọn vẹn `100%` trọng số Backbone từ mô hình tiền huấn luyện), và `E4 YOLO26s (1280, lô 4)` = `5.71 GB` (giảm một nửa kích thước lô vật lý giải thích vì sao mức VRAM của E3/E4 thấp hơn E2 ở `lô 8`).

---

## 5.2 Phân tích Vòng lặp Huấn luyện (`E0 → E1 → E2 trọn 80/80 epoch`) và Quyết định Chọn Checkpoint

Quá trình huấn luyện vận hành theo **vòng lặp có kiểm soát (*Controlled Iterative Training Loop*)**: sau mỗi vòng, nhóm phân tích đường cong hội tụ và 7 lát cắt lỗi trên tập Validation (`2,726` ảnh) để ra quyết định **Dừng hay Tiếp tục** có bằng chứng định lượng, thay vì chạy tràn lan mọi cấu hình.

### Vòng 0 — Baseline E0 (`YOLO26n` tiền huấn luyện Zero-Shot @ `640`)
- **Thiết lập:** Suy luận trực tiếp trọng số tiền huấn luyện tổng quát (`Objects365 + COCO`, ánh xạ 2 lớp mục tiêu `sports ball → ball` và `person → person`, từng ảnh độc lập ở độ chính xác FP16, kiến trúc End-to-End NMS-free) trên `2,726` ảnh Validation nhằm xác lập mốc đáy.
- **Kết quả & Quyết định:** `Person AP@0.5 = 0.8607` đạt nền tốt, nhưng **`Ball AP@0.5 = 0.1843`**, `Ball AP11 = 0.2159`, `Ball Center r = 5 px Recall = 23.08%`; đặc biệt bóng chồng lấn nặng với người sập xuống chỉ còn **`3.19%` Recall**, ảnh `1920×1080` tụt còn `AP@0.5 = 0.1454`. → **Quyết định: Chưa đạt; chuyển sang Vòng 1 (E1) để cô lập hiệu quả của tinh chỉnh miền (*Domain Fine-Tuning*) ở cùng độ phân giải `640`.**

### Vòng 1 — E1 (`YOLO26n` Fine-Tune @ `640`, trọn `80 / 80` epochs)
- **Thiết lập & Vận hành:** Fine-tune toàn mạng trên `14,358` ảnh huấn luyện đã loại trùng lặp (lô thực tế `32`, lô hiệu dụng `64`, bộ tối ưu `MuSGD` tốc độ học `0.01`). Chạy trọn **`80 / 80` epoch trong tổng `3.46 giờ`** (`12,447 giây`, bao gồm khởi tạo và đánh giá tổng kết cuối chu kỳ; trung bình riêng mỗi epoch `154.7 giây/epoch` × 80 = `3.44 giờ`), VRAM đỉnh `5.30 / 8.00 GB`. Trên **cùng tiêu chí `BallRank` hậu huấn luyện**, bản lưu tại **Epoch `68`** đạt hạng #1 (`BallRank = 0.48935`, `0-ball FP/img = 0.1317`) vượt nhẹ bản theo dõi trung gian tại Epoch `63` (`0.48710`, `0-ball FP/img = 0.1374`) — qua đó **cả E1 và E2 được tuyển chọn thống nhất bằng cùng một công thức `BallRank`**.
- **Phân tích đường cong & Bằng chứng chạm trần ở `640` (Hình 5.1 và Hình 5.2):**
  - Tinh chỉnh miền tạo bước nhảy lớn trên tập Validation: `Ball AP@0.5` tăng **`2.6×`** (`0.1843 → 0.4816`), `Ball AP11 = 0.4903` (mang tính đối chiếu tham khảo chéo tập so với mốc `YOLOv8n @ 640` `0.3093` trên Test của bài gốc; E1 không chấm trên Test), `Center r = 5 px Recall` tăng **`23.08% → 57.14%`**, `0-ball FP/img` giảm còn **`0.1317`**, `Person AP@0.5 = 0.9564`.
  - Tuy nhiên, **Hình 5.1** cho thấy mất mát định vị trên Validation (`~1.021`), `mAP@0.5` và `mAP@0.5:0.95` **bão hòa phẳng suốt từ Epoch 55–80** (kể cả sau khi tắt *Mosaic* ở Epoch 70 — không quá khớp nhưng không tăng thêm). Trên **Hình 5.2**, đường Precision–Recall của `ball` (`0.478`, đo ở `IoU = 0.5` vốn khắt khe với vật nhỏ) tiệm cận trần Recall quanh `~0.65`, phù hợp với nhận định EDA rằng phần lớn bóng bị suy giảm độ chi tiết mạnh ở đầu vào `640`. Nhóm bóng chồng lấn nặng mới đạt `29.2%` Recall và ảnh `1080p` (`51.4%`) tụt `-8.1 điểm %` so với `720p` (`59.5%`).
- **Quyết định sau Vòng 1:** **Chưa đủ để dừng** do còn dưới mục tiêu đối chiếu `YOLOv8n @ 1200` và bị nghẽn cổ chai độ phân giải → **Tiếp tục sang Vòng 2 (E2 ở độ phân giải `1280`).**

![Hình 5.1: Đường cong hàm mất mát và độ chính xác suốt 80 epoch của E1 (YOLO26n @ 640).](../experiments/runs/e1_yolo26n_640/monitor/results.png)

*Hình 5.1: E1 (`640`) không quá khớp nhưng bão hòa phẳng trên Validation từ Epoch 55–80 do chạm trần độ phân giải.*

![Hình 5.2: Đường cong Precision–Recall của E1 trên Validation cho hai lớp ball và person.](../experiments/runs/e1_yolo26n_640/monitor/BoxPR_curve.png)

*Hình 5.2: Đường PR của E1 (tại `IoU = 0.5`) cho thấy lớp `person` (`0.976`) gần đạt ngưỡng tối đa trong khi `ball` (`0.478`) tiệm cận trần Recall khoảng `0.65`.*

### Vòng 2 — E2 (`YOLO26n` Fine-Tune @ `1280`, hoàn tất trọn `80 / 80` epochs) và Quyết định Chọn Checkpoint
- **Thiết lập & Đối chiếu dự báo EDA:** Giữ nguyên toàn bộ siêu tham số như E1, chỉ đổi **đúng 1 biến độ phân giải `640 → 1280`** (lô hiệu dụng `64`, giảm tỷ lệ bóng `< 8 px` từ `59.5%` xuống `2.5%`). Như thể hiện ở **Hình 5.4b**, **ngay tại Epoch 1**, E2 (`1280`) đã đạt `Ball AP@0.5 = 0.4804` — **ngang bằng toàn bộ E1 (`640`) sau khi chạy hết `80` epoch (`0.4818` theo dõi nội bộ)**.
- **Phân tích động học hội tụ qua trọn `80 / 80` epoch (Hình 5.3 và Hình 5.4):**
  *(Lưu ý phân biệt nguồn số liệu: các giá trị đường cong trong mục này là chỉ số **theo dõi nội bộ trong huấn luyện** đánh giá theo lô hình chữ nhật co giãn theo tỷ lệ ảnh; vì vậy tổng thể `mAP@0.5` nội bộ quanh `0.811–0.814` cao nhẹ hơn `~0.006` so với bộ đánh giá chuẩn hóa hậu huấn luyện kích thước vuông cố định ở Bảng 5.1–5.3.)*
  1. *Pha hội tụ nhanh (Epoch 1 → 45):* Mất mát định vị và phân loại trên cả Train lẫn Validation giảm mượt; mất mát định vị Validation chạm đáy toàn cục tại **Epoch 45 (`0.9392`)**.
  2. *Pha bão hòa ổn định (Epoch 50 → 65):* Tổng thể `mAP@0.5` nội bộ (`0.8110 → 0.8144`) và `mAP@0.5:0.95` nội bộ (`0.5340 → 0.5345`, lập đỉnh tại **Epoch `61`**) gần như đi ngang; mất mát định vị Validation ổn định trong biên rất hẹp `0.9397–0.9408`.
  3. *Pha sau tắt Mosaic (Epoch 71 → 80):* Khi tắt tăng cường ghép ảnh *Mosaic* ở 10 epoch cuối, mất mát định vị tập Train rơi mạnh (`0.9607 → 0.9059`) chủ yếu do bản thân phân bố ảnh Train trở nên dễ hơn khi không còn ghép ảnh; tuy nhiên đồng thời **mất mát định vị Validation nhích tăng nhẹ (`0.9419 → 0.9442`)** và `mAP@0.5:0.95` nội bộ giảm rất nhẹ (`0.5335 → 0.5327`, `-0.0008`). Điều này cho thấy mô hình đã bão hòa và bắt đầu có xu hướng quá khớp định vị nhẹ → **căn cứ hợp lý để DỪNG huấn luyện ở 80 epoch, không kéo dài thêm.**

![Hình 5.3: Đường cong hàm mất mát và độ chính xác trọn vẹn 80/80 epoch của E2 (YOLO26n @ 1280).](../experiments/runs/e2_yolo26n_1280/monitor/results.png)

*Hình 5.3: Quá trình hội tụ trọn vẹn 80 epoch của E2 (`1280`): mất mát định vị Validation chạm đáy ở Epoch 45, đi ngang ở Epoch 50–65 và nhích nhẹ ở 10 epoch cuối sau khi tắt Mosaic.*

![Hình 5.4: So sánh trực tiếp động học huấn luyện trọn 80 epoch giữa E1 (640) và E2 (1280).](figures/ch5_fig4_e1_vs_e2_80ep.png)

*Hình 5.4: Động học huấn luyện trọn 80 epoch giữa E1 (`640`) và E2 (`1280`) theo 4 góc nhìn: (a) mất mát định vị Validation (đáy Ep 45, mốc chốt 50 / Epoch 51 và pha tắt Mosaic Ep 71–80); (b) `mAP@0.5` tổng thể nội bộ (chú thích bước nhảy ngay từ Epoch 1 và vùng bão hòa Ep 50–65); (c) `mAP@0.5:0.95` nội bộ (đỉnh Ep 61 = `0.5345` so với Ep 80 = `0.5327`); (d) phóng to Ep 40–80 của E2 tách rõ hiệu ứng giảm mất mát Train do tắt Mosaic với xu hướng nhích nhẹ của mất mát Validation.*

- **Phân tích quyết định chọn Checkpoint `Mốc 50 (Epoch 51)` thay vì `Mốc 60 (Epoch 61 — best mặc định)` hay `Epoch 80 (last)` (Bảng 5.1):**
  Toàn bộ các checkpoint ứng viên trong vùng hội tụ được đánh giá đồng loạt trên tập Validation (`2,726` ảnh) ở chế độ suy luận đơn lượt `1280` (chạy trên GPU A100 ngay sau khi gộp chu kỳ 80 epoch). Lưu ý cơ chế lưu định kỳ đánh số từ `0`, nên bản lưu mang nhãn định kỳ `50` tương ứng kết thúc **Epoch 51** và bản lưu `60` tương ứng kết thúc **Epoch 61** — trùng khớp tuyệt đối với bản lưu `best` mặc định tại đỉnh `mAP@0.5:0.95 = 0.5345` của Epoch 61:

**Bảng 5.1:** Xếp hạng các checkpoint ứng viên của E2 (`1280`, suy luận đơn lượt trên A100) trên tập Validation (`2,726` ảnh).

| Checkpoint ứng viên *(đánh số 0-based / Epoch đếm từ 1)* | Điểm ưu tiên bóng (`BallRank`) | Ball AP@0.5 | Ball AP11 | Ball COCO mAP | Center R (`r=5px`) | Center P (`r=5px`) | **Center F1 (`r=5px`)** | Ngưỡng bóng tối ưu | **0-Ball FP/img** | Person AP@0.5 |
| :--- |---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mốc 50 (Epoch 51) ★ (Chốt)** | **0.63000** | 0.6430 | 0.6412 | 0.3142 | 0.7451 | **0.8611** | **0.7989** | `0.25` | **0.1756** (`83.6%` sạch) | 0.9665 |
| Mốc 60 (Epoch 61 — `best` mặc định) | 0.62971 | 0.6463 | 0.6455 | **0.3159** | 0.7438 | 0.8582 | 0.7969 | `0.25` | 0.1813 | 0.9665 |
| Mốc 75 (Epoch 76) | 0.62904 | **0.6481** | **0.6468** | 0.3142 | 0.7442 | 0.8601 | 0.7980 | `0.25` | 0.1908 | 0.9665 |
| Mốc 70 (Epoch 71) | 0.62898 | 0.6449 | 0.6436 | 0.3143 | 0.7460 | 0.8577 | 0.7980 | `0.25` | 0.1870 | 0.9666 |
| Mốc 65 (Epoch 66) | 0.62822 | 0.6458 | 0.6445 | 0.3145 | **0.7646** | 0.8351 | 0.7983 | `0.20` | 0.2290 | 0.9665 |
| Epoch 80 (`last`) | 0.62653 | 0.6446 | 0.6428 | 0.3127 | 0.7410 | 0.8596 | 0.7959 | `0.25` | 0.1889 | 0.9665 |

*Ghi chú căn cứ chọn và sai số lấy mẫu:* Trên cỡ mẫu `2,205` quả bóng Validation (sai số chuẩn khoảng `±0.9%` Recall), **toàn bộ 6 ứng viên trong dải Ep 51 → Ep 80 đều nằm rất sát nhau** (`BallRank` từ `0.6265` đến `0.6300`, biên độ chênh lệch chỉ `0.0035`, tức nằm trong cùng vùng nhiễu lấy mẫu). Mặc dù **Mốc 50 (Epoch 51)** có `Ball AP@0.5` (`0.6430`) thấp nhất trong 6 ứng viên, nhóm vẫn khóa chọn Mốc 50 tuân thủ đúng công thức `BallRank` đã định sẵn trước thực nghiệm vì: (1) đạt **hạng #1 `BallRank` (`0.63000`)**, **hạng #1 Center F1 (`0.7989`)**, **Precision cao nhất (`86.11%`)** và **tỷ lệ báo nhầm trên ảnh không bóng thấp nhất (`0.1756 FP/img`, `83.6%` ảnh sạch)**; và (2) đứng ở đầu vùng bão hòa ổn định (trước pha tắt Mosaic Ep 71–80). Lưu ý rằng khi chấm lại cùng checkpoint Mốc 50 trên **GPU RTX 4060 Laptop** cục bộ ở Bảng 5.2, sai số làm tròn FP16 giữa hai thế hệ GPU tạo chênh lệch rất nhỏ `~0.001` (chênh đúng `2` dự đoán biên trên tổng `6,493` dự đoán bóng: `Ball AP@0.5 = 0.6443`, `Ball COCO mAP = 0.3146`, `R = 0.7456`, `0-ball FP/img = 0.1775`); từ Bảng 5.2 trở đi, toàn bộ so sánh Validation dùng thống nhất cùng bộ đo RTX 4060 cục bộ.

---

## 5.3 Tối ưu Suy luận Không Huấn luyện lại trên Tập Validation và Quét Ngưỡng

Sau khi khóa **`E2 Mốc 50 (Epoch 51)`**, phân tích lát cắt trên Validation (bộ đo RTX 4060 cục bộ) cho thấy nhóm ảnh `1920×1080` (`N = 850`, `675` bóng) vẫn tụt `-3.90%` Recall so với `1280×720` (`71.85%` so với `75.75%`) do bị thu nhỏ khi suy luận ở `1280`. Thay vì huấn luyện lại một kiến trúc nặng hơn với hiệu suất biên thấp, nhóm khảo sát **8 chiến lược tối ưu thời điểm suy luận không cần huấn luyện lại** trên toàn bộ `2,726` ảnh Validation trên cùng GPU RTX 4060 Laptop (**Hình 5.5** và **Bảng 5.2**).

![Hình 5.5: So sánh 8 chiến lược tối ưu suy luận không huấn luyện lại và đường đánh đổi chính xác – tốc độ trên Validation.](figures/ch5_fig5_inference_tweaks_val.png)

*Hình 5.5: (a) Hiệu năng Ball AP@0.5 và Center Recall `r = 5 px` của 8 chiến lược suy luận; (b) Biểu đồ đánh đổi Chính xác – Tốc độ tách bạch hai hồ sơ vận hành (Offline tối đa độ chính xác vs Bộ phát hiện đơn lượt tốc độ cao).*

**Bảng 5.2:** So sánh 8 chiến lược tối ưu suy luận trên `E2 Mốc 50 (Epoch 51)` (Tập Validation, `2,726` ảnh, đo trên RTX 4060 Laptop).

| Hạng | Chiến lược suy luận | BallRank | **Ball AP@0.5** | Ball AP11 | **Ball COCO mAP** | **Center R (`r=5px`)** | Center P (`r=5px`) | **Center F1 (`r=5px`)** | Ngưỡng bóng tối ưu | 0-Ball FP/img | `1080p` R (`r=5px`) | Person AP@0.5 | Thời gian tổng (ms/ảnh) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **3-View WBF TTA (`1280` + Flip + `1536`) ★** | **0.65460** | **0.6742** (`+2.98%`) | **0.6623** | **0.3397** (`+2.51%`) | **0.7778** (`+3.22%`) | **0.8635** | **0.8184** (`+1.92%`) | `0.20` | 0.1985 *(cao nhất)* | 0.7496 (`+3.11%`) | **0.9756** | `92.9 ms` (`~10.8 FPS`) |
| #2 | 2-View WBF TTA (`1280` + Flip) | 0.64458 | 0.6586 (`+1.43%`) | 0.6523 | 0.3268 | 0.7701 (`+2.45%`) | 0.8593 | 0.8123 | `0.20` | 0.1927 | 0.7526 (`+3.41%`) | 0.9752 | `50.5 ms` (`~19.8 FPS`) |
| #3 | Đơn lượt nâng phân giải `1536` | 0.64273 | 0.6630 (`+1.86%`) | 0.6556 | 0.3273 | 0.7628 (`+1.72%`) | 0.8569 | 0.8071 | `0.25` | 0.1947 | 0.7304 | 0.9745 | `41.7 ms` (`~24.0 FPS`) |
| #4 | Đơn lượt nâng phân giải `1408` | 0.64136 | 0.6587 (`+1.44%`) | 0.6525 | 0.3217 | 0.7615 (`+1.59%`) | 0.8632 | 0.8092 | `0.25` | 0.1889 | 0.7244 | 0.9666 | **`33.4 ms` (`~30.0 FPS`)** |
| #5 | Cơ sở đơn lượt `1280` (Mốc 50) | 0.63043 | 0.6443 | 0.6431 | 0.3146 | 0.7456 | 0.8612 | 0.7992 | `0.25` | 0.1775 | 0.7185 | 0.9665 | `35.7 ms`* (`~28.0 FPS`) |
| #6 | SAHI `1080p` (lai: chỉ cắt lát cho bóng) | 0.63029 | 0.6448 | 0.6393 | 0.3197 | 0.7433 | 0.8568 | 0.7960 | `0.30` | **0.1756** | 0.7600 (`+4.15%`) | 0.9662 | `57.7 ms` |
| #7 | SAHI `1080p` (đầy đủ 2 lớp + NMM) | 0.62945 | 0.6455 | 0.6394 | 0.3184 | 0.7460 | 0.8484 | 0.7939 | `0.30` | 0.1832 | **0.7689** (`+5.04%`) | 0.9644 | `58.5 ms` |
| #8 | TTA mặc định (thu nhỏ `1.0 / 0.83 / 0.67`) | 0.62596 | 0.6398 (`-0.45%`) | 0.6331 | 0.3053 (`-0.92%`) | 0.7456 | 0.8461 | 0.7927 | `0.30` | 0.1775 | 0.7170 | 0.9742 | `89.2 ms` |

*\*Ghi chú đo tốc độ và ngưỡng (Bảng 5.2):* (i) Các chỉ số phụ thuộc ngưỡng (`Center R/P/F1`, `0-ball FP/img`) được báo cáo tại ngưỡng tối ưu F1 riêng của từng chiến lược (`0.20 / 0.25 / 0.30`); các chỉ số `AP` độc lập ngưỡng. (ii) Trong chuỗi đo tuần tự trên RTX 4060 Laptop, dòng cơ sở `1280` chạy đầu tiên chịu dao động xung nhịp/nhiệt động khởi động nên ghi nhận `35.7 ms` (nhỉnh hơn `1408` `33.4 ms`); khi đo độc lập ở trạng thái ổn định trên cùng RTX 4060, `1280` đơn lượt đạt `~29.9 ms` tổng (`17.9 ms` suy luận mạng), và trên A100 đạt `20.7 ms` tổng (`10.9 ms` suy luận). Tốc độ FPS nêu trong bảng là của **riêng bộ phát hiện**, chưa tính Tracking và mã hóa video.

**Phân tích 4 quyết định khoa học rút ra từ Bảng 5.2:**
1. **Vì sao TTA mặc định làm tụt điểm (`-0.45%` Ball AP@0.5, `-0.92%` Ball COCO mAP)?** Cơ chế TTA chuẩn sử dụng các tỷ lệ thu nhỏ (`0.83×` và `0.67×`), đẩy ngược quả bóng nhỏ xuống dưới ngưỡng bước lưới `8 px`. Điều này chứng minh phải thiết kế chiến lược suy luận theo đúng đặc thù vật thể nhỏ.
2. **Hiệu quả và đánh đổi của 3-View Multi-Scale WBF TTA:** Kết hợp `1280` gốc + `1280` lật ngang (tạo bất biến đối xứng) + phóng lớn lên `1536` và hợp nhất tách lớp bằng **Weighted Boxes Fusion (WBF)** giúp tinh chỉnh sát tâm bóng và tăng mạnh trên **toàn bộ chỉ số độc lập ngưỡng lẫn `Center R/P/F1`** mà không cần huấn luyện lại: **`+2.98%` Ball AP@0.5**, **`+2.51%` Ball COCO mAP**, **`+3.22%` Center r = 5 px Recall**, **`+1.92%` F1** và **`+0.91%` Person AP@0.5**. Tuy nhiên chiến lược này đi kèm **hai đánh đổi rõ ràng**: mức **`0-ball FP/img` cao nhất trong 8 chiến lược (`0.1985` tại ngưỡng `0.20`**, dù vẫn trong giới hạn mục tiêu `≤ 0.25`) và **độ trễ cao nhất (`92.9 ms/ảnh`)**.
3. **Vì sao không chọn SAHI `1080p` làm cấu hình tổng thể?** Trên riêng nhóm `1920×1080`, SAHI cắt lưới `2×2` chồng lấn kéo Recall nhảy vọt **`+5.04%`** (`0.7185 → 0.7689`), xác nhận độ phân giải là điểm nghẽn chính của `1080p`. Tuy nhiên 4 ô cắt làm tăng báo nhầm rìa ô, buộc ngưỡng chung nâng lên `0.30` khiến nhóm `720p` giảm Recall (`0.7575 → 0.7360`). Ngược lại, **3-View WBF TTA kéo tăng đồng đều cả `720p` (`+3.27%`) lẫn `1080p` (`+3.11%`)**.
4. **Quyết định tách 2 hồ sơ vận hành:** Khóa **3-View WBF TTA** làm hồ sơ độ chính xác tối đa offline (`~10.8 FPS`), và dùng **đơn lượt `1408` (`~30 FPS` detector, `+1.44%` AP@0.5) / `1536` (`~24 FPS` detector, `+1.86%` AP@0.5)** làm nền tảng cho video tốc độ cao.

**Bảng 5.3:** Tổng hợp đóng góp từng quyết định (Ablation) trên tập Validation (`2,726` ảnh, thống nhất bộ đo chuẩn hóa hậu huấn luyện trên RTX 4060).

| Giai đoạn trong Pipeline | Biến đóng góp thêm | Ball AP@0.5 | Ball AP11 | Ball COCO mAP | Ball Center R (`r=5px`) | Ball Center F1 (`r=5px`) | **0-Ball FP/img** | Person AP@0.5 | Overall mAP@0.5 |
| :--- | :--- |---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** (`YOLO26n` tiền huấn luyện @ `640`) | Baseline zero-shot | 0.1843 | 0.2159 | 0.0816 | 23.08% | 0.3123 | 0.1927 | 0.8607 | 0.5225 |
| **E1** (`YOLO26n` @ `640`, Ep 68 — #1 `BallRank`) | + Tinh chỉnh miền (`80` ep) | 0.4816 (`+0.297`) | 0.4903 | 0.2094 | 57.14% (`+34.1`) | 0.6686 | **0.1317** | 0.9564 | 0.7190 |
| **E2** (`YOLO26n` @ `1280`, Mốc 50 đơn lượt) | + Nâng phân giải `640 → 1280` | 0.6443 (`+0.163`) | 0.6431 | 0.3146 | 74.56% (`+17.4`) | 0.7992 | 0.1775 | 0.9665 | 0.8054 |
| **E2 Chốt** (`Mốc 50 + 3-View WBF TTA`) ★ | + Tối ưu suy luận không train lại | **0.6742** (`+0.030`) | **0.6623** | **0.3397** | **77.78%** (`+3.2`) | **0.8184** | 0.1985 | **0.9756** | **0.8249** |

*Lưu ý trung thực về đánh đổi `0-ball FP/img` qua các vòng:* Trong khi `Ball AP@0.5` tăng liên tục (`0.1843 → 0.4816 → 0.6443 → 0.6742`) và `Recall` tăng `+20.64 điểm %` từ E1 lên cấu hình chốt (`57.14% → 77.78%`), tỷ lệ báo nhầm trên ảnh không bóng tăng nhẹ từ **`0.1317` (E1)** lên **`0.1775` (E2 đơn lượt)** và **`0.1985` (3-View WBF TTA)**. Mức này vẫn nằm dưới ràng buộc thiết kế `≤ 0.25`, và nếu ưu tiên giảm báo nhầm tối đa trên Validation, việc nâng ngưỡng từ `0.20` lên `0.25` (Bảng 5.4) hạ `0-ball FP/img` xuống còn **`0.1584`** (`84.54%` ảnh sạch) mà chỉ giảm `F1` đúng `0.0016` (`0.8184 → 0.8168`).

**Quét ngưỡng tin cậy quả bóng cho cấu hình chốt trên Validation (Bảng 5.4):** Điểm tối ưu F1 tâm `r = 5 px` (thỏa mãn ràng buộc `0-ball FP/img ≤ 0.25`) là **`0.20`** (`F1 = 0.8184`, `Recall = 77.78%`, `Precision = 86.35%`, `r = 10 px Recall = 80.68%`). Ngưỡng **`0.20`** này được khóa cứng trước khi chạy đánh giá Held-Out Test.

**Bảng 5.4:** Quét ngưỡng tin cậy riêng cho lớp `ball` của cấu hình chốt (`E2 Mốc 50 + 3-View WBF TTA`) trên tập Validation (`2,726` ảnh).

| Ngưỡng tin cậy bóng | TP (`r=5px`) | FP | FN | Precision (`r=5px`) | Recall (`r=5px`) | **F1 (`r=5px`)** | Recall (`r=10px`) | 0-Ball FP (`N=524`) | **0-Ball FP/img** | % Ảnh 0-ball sạch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.05` | 1,847 | 1,364 | 358 | 0.5752 | 0.8376 | 0.6821 | 0.8730 | 334 | 0.6374 | 53.44% |
| `0.10` | 1,801 | 574 | 404 | 0.7583 | 0.8168 | 0.7865 | 0.8490 | 187 | 0.3569 | 69.27% |
| `0.15` | 1,754 | 368 | 451 | 0.8266 | 0.7955 | 0.8107 | 0.8268 | 135 | 0.2576 | 75.76% |
| **`0.20` ★ (Khóa)** | **1,715** | **271** | **490** | **0.8635** | **0.7778** | **0.8184** | **0.8068** | **104** | **0.1985** | **80.92%** |
| `0.25` | 1,672 | 217 | 533 | 0.8851 | 0.7583 | 0.8168 | 0.7873 | 83 | **0.1584** | **84.54%** |
| `0.30` | 1,610 | 173 | 595 | 0.9030 | 0.7302 | 0.8074 | 0.7583 | 65 | 0.1240 | 87.98% |
| `0.40` | 1,440 | 108 | 765 | 0.9302 | 0.6531 | 0.7674 | 0.6757 | 38 | 0.0725 | 92.94% |
| `0.50` | 980 | 51 | 1,225 | 0.9505 | 0.4444 | 0.6057 | 0.4571 | 18 | 0.0344 | 96.56% |

---

## 5.4 Kết quả Held-Out Test Chính thức và So sánh với Baseline Paper

**Giao thức cách ly tập Test:** Trong toàn bộ quá trình phát triển, tập Held-Out Test (`2,692` ảnh thuộc `54` trận độc lập, `2,108` bóng chuẩn, `38,004` người chuẩn, `584` ảnh `0-ball`) **không bao giờ được dùng để chọn mô hình, chọn checkpoint hay chọn ngưỡng**. Theo lịch sử thực nghiệm, tập Test từng được chấm một lần cho mốc kiểm chứng trung gian `E2 Ep 28` đơn lượt trước khi mở rộng huấn luyện lên trọn 80 epoch (giữ lại trong Bảng 5.5 làm mốc đối chiếu đơn lượt lịch sử); sau khi hoàn tất 80 epoch và tối ưu suy luận thuần túy trên Validation, cấu hình chốt cuối (**`E2 Mốc 50 + 3-View Multi-Scale WBF TTA`**, **khóa cứng ngưỡng tin cậy `0.20` từ Validation**) được chấm **1 lần duy nhất** trên tập Test. **Hình 5.6** tách bạch hoàn toàn tiến trình Ablation trên Validation (a) với đối chiếu trên Held-Out Test (b), không trộn lẫn hai tập.

![Hình 5.6: Tách bạch đối chiếu Ablation trên Validation (a) và so sánh với bài báo gốc trên Held-Out Test (b).](figures/ch5_fig6_ablation_ep50_vs_paper.png)

*Hình 5.6: (a) Tiến trình cải tiến `E0 → E1 → E2 Mốc 50 đơn lượt → E2 Chốt 3-View WBF` trên cùng tập Validation (`2,726` ảnh); (b) Đối chiếu trên cùng tập Held-Out Test (`2,692` ảnh) giữa bài báo gốc (`YOLOv8n @ 640 / 1200`), mốc đối chiếu đơn lượt (`E2 Ep 28`) và cấu hình chốt (`E2 Mốc 50 + 3-View WBF TTA`).*

**Bảng 5.5:** Đối chiếu trên cùng tập Held-Out Test `SoccerNet_v3_H250` (`2,692` ảnh) với nghiên cứu gốc (Moutselos & Maglogiannis 2023, Table I).

| Mô hình (Tập Test — `2,692` ảnh) | Số lượt / Tham số | Person AP11 | Person COCO mAP | **Ball AP11** | **Ball AP@0.5** | **Ball COCO mAP** | **Ball Center R (`r=5px`)** | Ball Center F1 (`r=5px`) | 0-Ball FP/img (`N=584`) |
| :--- | :---: |---:|---:|---:|---:|---:|---:|---:|---:|
| FootAndBall huấn luyện lại *(Moutselos 2023)* | 1 lượt / 0.20M | 0.3905 | 0.1045 | 0.0165 | — | 0.0029 | 0.6780 | — | — |
| YOLOv8n COCO gốc @ `640` *(Moutselos 2023)* | 1 lượt / 3.01M | 0.7127 | 0.5195 | 0.1333 | — | 0.0370 | 0.1180 | — | — |
| YOLOv8n fine-tune @ `640` *(Moutselos 2023)* | 1 lượt / 3.01M | 0.9052 | 0.6824 | 0.3093 | — | 0.1207 | 0.4100 | — | — |
| **YOLOv8n fine-tune @ `1200`, Ep 56 *(Moutselos 2023)*** | **1 lượt / 3.01M** | **0.9058** | **0.7025** | **0.5361** | — | **0.2362** | **0.7070** | — | — |
| *E2 đơn lượt — YOLO26n @ `1280` (Ep 28, đối chiếu đơn lượt)* | *1 lượt / 2.39M* | *0.9054* | *0.7123* | *0.6301* | *0.6305* | *0.2745* | *0.7467* | *0.7848* | *0.1849* |
| **E2 Chốt — YOLO26n Mốc 50 + 3-View WBF TTA ★** | **3 lượt / 2.39M** | **0.9058** *(hòa trần AP11; AP@0.5: 0.9728)* | **0.7254** *(+0.0229)* | **0.6576** *(+0.1215)* | **0.6660** | **0.3091** *(+0.0729)* | **0.7827** *(+7.57 pts)* | **0.8150** *(P=85.0%)* | **0.1884** *(82.0% sạch)* |

- **Kết quả chính trên tập Held-Out Test (tại ngưỡng khóa `0.20`):** Mô hình chốt đạt **`Ball AP@0.5 = 0.6660`**, **`Ball AP11 = 0.6576`** (`+0.1215` so với mốc `0.5361`), **`Ball COCO mAP = 0.3091`** (`+0.0729` so với `0.2362`), **`Ball Center r = 5 px Recall = 78.27%`** (`+7.57 điểm %` so với `70.70%`, `Precision = 85.01%`, **`F1 = 81.50%`**), **`Person COCO mAP = 0.7254`** (`+0.0229` so với `0.7025`, `Person AP@0.5 = 0.9728`), **`0-Ball FP/img = 0.1884`** (`82.0%` ảnh sạch) và **Overall mAP@0.5 = `0.8194`**. Tại bán kính `r = 10 px`, Recall đạt **`81.50%`** kèm `Precision = 88.51%`, `F1 = 84.86%` *(lưu ý giá trị `81.50%` trùng hợp ngẫu nhiên giữa F1 ở `r = 5 px` và Recall ở `r = 10 px`, là hai đại lượng độc lập đã kiểm tra khớp từ bảng TP/FP/FN)*. Riêng **`Person AP11 = 0.9058`** là **ngang bằng (không vượt)** mốc `0.9058` của bài gốc — đây là hệ quả tất yếu của trần bão hòa toán học `10/11 ≈ 0.9091` ở thước đo 11-point AP khi Recall cực đại `< 1.0` (mục 2.3), không phải lỗi sao chép.
- **Đánh giá độ công bằng khi đối chiếu với bài báo gốc:** Khi diễn giải mức cải thiện so với `YOLOv8n @ 1200` (Table I), cần ghi nhận minh bạch 4 khác biệt thực nghiệm: (1) cấu hình chốt sử dụng **3 lượt suy luận (3-View WBF TTA, `~93–100 ms/ảnh`)** để tối đa hóa độ chính xác offline thay vì 1 lượt — nếu xét **so sánh đơn lượt công bằng hơn**, mốc `E2 Ep 28` đơn lượt (`1280`, ít hơn `20.5%` tham số) vẫn vượt mốc bài gốc (`Ball AP11 +0.094`, `Ball COCO mAP +0.038`, `Recall +4.0 điểm %`, `Person COCO mAP +0.010`); (2) đầu vào `1280` lớn hơn nhẹ `1200`; (3) trọng số tiền huấn luyện chính thức của YOLO26 sử dụng **Objects365 + COCO** trong khi YOLOv8n dùng COCO; và (4) phần cứng đo (`RTX 4060 Laptop` / `A100` vs `RTX 3080`) và bộ tính chỉ số độc lập chưa hiệu chuẩn trực tiếp trên tệp dự đoán gốc của bài báo. Do nhiều yếu tố thay đổi đồng thời giữa hai họ mô hình, báo cáo không quy kết đơn lẻ phần vượt cho riêng STAL hay MuSGD mà xem đây là lợi ích tổng hợp của toàn bộ pipeline.
- **Kiểm toán độ tổng quát (`Validation vs Test`) & Độ ổn định theo Giải đấu (Bảng 5.6):** Chênh lệch giữa Validation và Held-Out Test rất nhỏ — `Ball AP@0.5` lệch `-0.0082` (`0.6742 → 0.6660`), `Ball Center r = 5 px Recall` tăng nhẹ (`77.78% → 78.27%`), `0-ball FP/img` giảm nhẹ (`0.1985 → 0.1884`), lát cắt `1920×1080` đạt `77.06%` Recall (sát `1280×720` `79.00%`). Xét **5 giải đấu có cỡ mẫu lớn (`321–773` ảnh) trong tổng số 6 giải đấu trên tập Test** (riêng Ligue 1 chỉ có `1` trận / `46` ảnh nên tách riêng, không dùng kết luận tổng quát), `Ball AP@0.5` duy trì ổn định trong dải `0.636–0.706` và Recall `74.3%–81.6%` dù tỷ trọng ảnh giữa Train và Test dịch chuyển đáng kể (như Bundesliga tăng gấp đôi từ `5.8%` lên `11.9%` vẫn giữ `AP@0.5 = 0.6358`, La Liga tăng từ `20.2%` lên `28.7%` đạt `0.6741`).

**Bảng 5.6:** Kiểm toán độ ổn định theo giải đấu (*League Shift Audit*) của cấu hình chốt trên tập Held-Out Test (`2,692` ảnh) kèm tỷ trọng Train vs Test.

| Giải đấu trên Tập Test | Tỷ trọng Train / Test (%) | Số ảnh Test (`N`) | Số bóng GT | Ball AP@0.5 | Ball COCO mAP | Center R (`r=5px`) | Center F1 (`r=5px`) |
| :--- | :---: |---:|---:|---:|---:|---:|---:|
| Ngoại hạng Anh (EPL) | `23.9%` / `17.9%` | 483 | 366 | **0.7060** | 0.3206 | 79.78% | 0.8343 |
| La Liga (Tây Ban Nha) | `20.2%` / `28.7%` | 773 | 634 | **0.6741** | 0.3192 | 74.45% | 0.7913 |
| UEFA Champions League | `23.9%` / `23.0%` | 619 | 490 | **0.6661** | 0.2968 | **81.63%** | **0.8439** |
| Serie A (Ý) | `15.7%` / `16.7%` | 450 | 322 | **0.6469** | 0.3018 | 80.75% | 0.8176 |
| Bundesliga (Đức) | `5.8%` / `11.9%` | 321 | 257 | **0.6358** | 0.3142 | 74.32% | 0.7733 |
| *Ligue 1 (Pháp — chỉ `1` trận, tách riêng)* | *`10.5%` / `1.7%`* | *46* | *39* | *0.8946* | *0.4985* | *89.74%* | *89.74%* |

---

## 5.5 Demo Kết quả Suy luận Trực quan (Trước / Sau Fine-Tuning)

**Hình 5.7** trình bày kết quả suy luận trực quan trên **4 khung hình trích từ tập Validation** (không sử dụng ảnh tập Test), đối chiếu trực tiếp giữa **Baseline E0** (`@ 640`) và mô hình tinh chỉnh đơn lượt **E2** (`@ 1280`, mốc trung gian Ep 28):
1. **Khung hình trực tiếp `1080p` bóng siêu nhỏ (trận Real Madrid vs Napoli):** E0 bỏ sót bóng và chỉ phát hiện `8` cầu thủ; E2 bắt trúng quả bóng và đủ `16` cầu thủ.
2. **Bóng chồng lấn nặng dưới chân cầu thủ (trận Chelsea vs Swansea, `IoA ≥ 0.5`):** E0 bỏ sót hoàn toàn; E2 tách rạch ròi cả cầu thủ lẫn quả bóng ngay cạnh chân nhờ đặc trưng phân giải cao ở `1280` trên kiến trúc End-to-End NMS-free.
3. **Bóng *motion-blur* tốc độ cao + thủ môn bay ngang (trận Villarreal vs Real Madrid):** E0 bỏ sót cả bóng kéo vệt lẫn thủ môn nằm ngang (`0` bóng, `10` người); E2 bắt chính xác cả quả bóng nhòe, thủ môn bay ngang và đủ `19` người.
4. **Khung hình âm `0-ball` (trận Arsenal vs Southampton):** E0 báo nhầm chấm phạt đền trắng trên cỏ là bóng (độ tin cậy `0.42`); E2 cho kết quả sạch tuyệt đối (`0` bóng, `8` người).

![Hình 5.7: Demo suy luận trực quan trên tập Validation so sánh Baseline E0 (trái) và Mô hình E2 đơn lượt (phải) trên 4 tình huống thực tế.](../experiments/comparison/plots/04_demo_e0_vs_e2_qualitative.jpg)

*Hình 5.7: So sánh định tính trên 4 khung hình thuộc tập Validation giữa Baseline E0 và E2 đơn lượt (`1280`, Ep 28): bóng nhỏ 1080p, bóng sát chân cầu thủ, bóng motion-blur và ảnh âm tính 0-ball.*

---

## 5.6 Phân tích Lỗi 7 Lát cắt, Kiểm toán Nhãn Train và Nguyên mẫu Tracking Video

### Phân tích lỗi theo 7 trục lát cắt và Error Gallery
Kết nối kết quả dự đoán trên Validation (bộ đo RTX 4060 thống nhất) với nhãn phân loại tình huống từ bước EDA, **Hình 5.8** và **Bảng 5.7** phân rã hiệu năng phát hiện bóng qua **7 trục lát cắt** xuyên suốt từ E0 → E1 (Ep 68) → E2 Mốc 50 đơn lượt → E2 Chốt 3-View WBF TTA. Mức độ tin cậy thống kê được phân 3 ngưỡng rõ ràng: `N < 20` (*không đủ mẫu — không kết luận*), `20 ≤ N < 100` (*cỡ mẫu nhỏ — sai số khoảng `±6–7 điểm %`, chỉ tham khảo xu hướng*, áp dụng cho lát cắt rìa khung `N = 46`), và `N ≥ 100` (*đủ mẫu phân tích*).

![Hình 5.8: Cải thiện Recall phát hiện bóng qua các giai đoạn trên các lát cắt trọng yếu của tập Validation.](figures/ch5_fig7_slice_improvement_80ep.png)

*Hình 5.8: Bước nhảy Recall phát hiện bóng trên các lát cắt khó nhất của tập Validation — bóng chồng lấn nặng tăng 20.2× so với E0 (`3.2% → 64.7%`), ảnh 1080p tăng từ `20.4% → 71.9% → 75.0%`.*

**Bảng 5.7:** So sánh hiệu năng phát hiện `ball` theo 7 trục lát cắt trên tập Validation (`2,726` ảnh, thống nhất bộ đo RTX 4060). *(Lưu ý: trục Kích thước phân nhóm theo **kích thước gốc trước co giãn**.)*

| Trục lát cắt | Giá trị lát cắt | Ảnh (`N`) | GT Balls | Tin cậy mẫu | **E0** AP@0.5 / R@5px | **E1 (Ep 68)** AP@0.5 / R@5px | **E2 Mốc 50 (`1280`)** AP@0.5 / R@5px | **E2 Chốt (3-View TTA)** AP@0.5 / R@5px | **E2 Chốt** F1 (`r=5px`) | Bước nhảy `E0→Chốt` |
| :--- | :--- |---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| **Chồng lấn** | Bóng cô lập (`IoA = 0`) | 1,117 | 1,118 | Đủ mẫu | `0.357` / `40.2%` | `0.657` / `73.7%` | `0.767` / `82.5%` | **`0.783` / `85.1%`** | **0.882** | **+44.9 pts** |
| | Chạm nhẹ cầu thủ | 366 | 367 | Đủ mẫu | `0.075` / `10.1%` | `0.440` / `60.8%` | `0.627` / `76.6%` | **`0.647` / `81.2%`** | **0.855** | **+71.1 pts** |
| | **Chồng lấn nặng (`IoA ≥ 0.5`)** | **719** | **720** | Đủ mẫu | `0.022` / `3.2%` | `0.233` / `29.2%` | `0.494` / `61.3%` | **`0.546` / `64.7%`** | **0.756** | **+61.5 pts (20.2×)** |
| | Không có bóng *(FP/img)* | 524 | 0 | Đủ mẫu | `0.1927` | **`0.1317`** | `0.1775` | `0.1985` *(0.158@0.25)* | — | — |
| **Kích thước gốc** | Siêu nhỏ (`< 10 px`) | 418 | 418 | Đủ mẫu | `0.184` / `19.9%` | `0.542` / `58.9%` | `0.711` / `76.3%` | **`0.748` / `78.9%`** | **0.865** | **+59.0 pts** |
| | Nhỏ (`10–16 px`) | 999 | 1,001 | Đủ mẫu | `0.210` / `21.9%` | `0.522` / `58.0%` | `0.725` / `76.9%` | **`0.754` / `79.6%`** | **0.868** | **+57.7 pts** |
| | Trung bình (`16–32 px`) | 589 | 589 | Đủ mẫu | `0.170` / `25.3%` | `0.432` / `56.7%` | `0.559` / `74.0%` | **`0.587` / `78.4%`** | **0.842** | **+53.1 pts** |
| | Lớn cận cảnh (`≥ 32 px`) | 196 | 197 | Đủ mẫu | `0.258` / `29.4%` | `0.489` / `48.7%` | `0.567` / `60.4%` | **`0.579` / `64.0%`** | **0.648** | **+34.6 pts** |
| **Phân giải** | `1280×720` | 1,876 | 1,530 | Đủ mẫu | `0.204` / `24.2%` | `0.493` / `59.5%` | `0.646` / `75.8%` | **`0.679` / `79.0%`** | **0.831** | **+54.8 pts** |
| | **`1920×1080`** | **850** | **675** | Đủ mẫu | `0.145` / `20.4%` | `0.452` / `51.4%` | `0.641` / `71.9%` | **`0.669` / `75.0%`** | **0.791** | **+54.6 pts** |
| **Loại khung** | Trực tiếp góc rộng (`live`) | 1,699 | 1,358 | Đủ mẫu | `0.142` / `19.2%` | `0.436` / `55.2%` | `0.613` / `74.5%` | **`0.644` / `78.0%`** | **0.829** | **+58.8 pts** |
| | Phát lại góc gần (`replay`) | 1,027 | 847 | Đủ mẫu | `0.255` / `29.3%` | `0.546` / `59.9%` | `0.693` / `74.6%` | **`0.722` / `77.5%`** | **0.801** | **+48.2 pts** |
| **Vị trí** | Trung tâm / Rìa khung (`≤ 10%`) | 2,156 / 46 | 2,158 / 47 | Đủ mẫu / **Mẫu nhỏ** *(±6–7 pts)* | `22.9%` / `31.9%` | `57.0%` / `55.3%` | `74.8%` / `63.8%` | **`77.9%` / `70.2%`** | `0.841` / `0.776` | **+55.0 / +38.3** |
| **Mật độ** | Đông (`> 18`) / Thường / Thưa | 412 / 1,647 / 652 | 338 / 1,299 / 553 | Đủ mẫu | `15.7%` / `21.0%` / `31.3%` | `56.2%` / `54.2%` / `63.7%` | `75.4%` / `73.5%` / `76.5%` | **`78.4%` / `77.0%` / `79.4%`** | `0.820` / `0.819` / `0.818` | **+62.7 / +56.0 / +48.1** |
| | `0 người` | 15 | 15 | `N < 20` *(không kết luận)* | `0.845` / `66.7%` | `0.991` / `73.3%` | `1.000` / `73.3%` | `1.000` / `73.3%` | `0.710` | *(không kết luận)* |

*Nhận xét cơ chế nâng độ phân giải (`E1 → E2`) trên trục Kích thước gốc:* Mức tăng Recall diễn ra đồng đều trên cả 3 nhóm bóng nhỏ và trung bình (`+17.4 pts` cho `< 10 px`, `+18.9 pts` cho `10–16 px` và `+17.3 pts` cho `16–32 px`). Điều này cho thấy nâng đầu vào `640 → 1280` không chỉ tác động đơn lẻ lên ngưỡng `< 8 px` mà nâng tổng thể mật độ điểm ảnh biểu diễn biên bóng và giảm sai số lượng tử hóa (đồng thời lưu ý bóng gốc `16–24 px` trên ảnh `1080p` khi co tỷ lệ `1/3` về `640` thực tế vẫn rơi xuống `5.3–8.0 px`).

Kiểm tra trực quan các ca lỗi điển hình trong thư viện phân tích lỗi (**Hình 5.9**) làm rõ **4 nhóm nguyên nhân gốc**:
1. **Bóng chồng lấn nặng với khung cầu thủ (`IoA ≥ 0.5`):** Dù Recall đã tăng gấp **`20.2×`** so với E0 (`3.2% → 64.7%`), nhóm này vẫn chiếm **`254 / 490` (`51.8%`) tổng số FN** còn lại của cấu hình chốt trên Validation (cộng cả nhóm chạm nhẹ là **`65.9%`** FN có liên quan cầu thủ).
2. **Báo nhầm vật thể trắng/tròn đặc thù trên sân (True FP — Hình 5.9b, 5.9c):** Chủ yếu là **găng tay trắng của thủ môn khi đổ người** (trận Dortmund vs Darmstadt) và **bàn tay mờ sát mặt cỏ** trong cảnh phát lại cận (trận Elche vs Real Madrid).
3. **Giới hạn của tiêu chí `r = 5 px` trên bóng cận cảnh lớn (`≥ 32 px` — Hình 5.9a):** Nhiều tình huống (như trận Villarreal vs Real Madrid, Toulouse vs Paris SG, Lille vs Paris SG) mô hình đã bắt rất khít (`IoU > 0.70`), nhưng vì bóng cỡ `50–200 px` có khung chuẩn vẽ rộng nên lệch tâm `6–8 px` bị `r = 5 px` đánh trượt (khi nới `r = 10 px`, Recall trên Held-Out Test đạt **`81.50%`**).
4. **Nhiễu nhãn Ground Truth trong `SoccerNet_v3_H250` (Hình 5.9d):** Khung hình gắn nhãn `0-ball` thực chất vẫn có bóng thật bị người gán nhãn bỏ sót (trận Paris SG vs Nantes), hoặc khung chuẩn vẽ lệch rộng hơn bóng thật (trận Southampton vs Chelsea).

![Hình 5.9: Trích xuất Error Gallery (kèm ô phóng to 4×) minh họa 4 nhóm nguyên nhân lỗi trên Validation.](figures/ch5_fig_e2_error_gallery_2x2.jpg)

*Hình 5.9: Phân tích trực quan Error Gallery: (a) giới hạn bán kính `r = 5 px` trên bóng motion-blur lớn; (b, c) True FP do găng tay/bàn tay trắng sát cỏ; (d) nhiễu nhãn GT bỏ sót bóng thật.*

### Kiểm toán mâu thuẫn nhãn trên tập huấn luyện (`14,358` ảnh)
Để khảo sát liệu có tồn tại lỗi nhãn hệ thống quy mô lớn trên tập huấn luyện hay không, nhóm dùng mô hình `E2 Mốc 50` quét toàn bộ **`14,358` ảnh Train** (chỉ đọc, không chỉnh sửa dữ liệu gốc) để lọc mọi dự đoán bóng có độ tin cậy cao **`> 0.60`** mâu thuẫn với nhãn chuẩn:
- Phát hiện **`76 / 14,358` ảnh (`0.53%`)** có mâu thuẫn bóng ở mức tin cậy `> 0.60`, chia thành 3 nhóm đã xác minh trực quan:
  1. **`45` ca khung nhãn chuẩn vẽ rộng hoặc lệch (`IoU < 0.30` dù tâm cách `≤ 15 px`):** Ví dụ trận *Manchester City vs Leicester* (độ tin cậy `0.806`), dự đoán ôm khít mép bóng trong khi hộp chuẩn rộng gấp ~3× (`IoU = 0.10`).
  2. **`26` ca bỏ sót nhãn bóng trên ảnh `0-ball`:** Ví dụ trận *Ath. Bilbao vs Barcelona* (độ tin cậy `0.820`), quả bóng trắng bay rõ trên không nhưng ảnh bị gắn nhãn không có bóng.
  3. **`5` ca gắn nhầm đối tượng xa (`> 15 px`, `IoU = 0`):** Ví dụ trận *Napoli vs Pescara* (độ tin cậy `0.802`), người gán nhãn đánh nhầm chiếc giày cam của cầu thủ là bóng trong khi quả bóng thật nằm cách đó `133 px`.
- **Diễn giải đúng phạm vi và ý nghĩa cho quyết định pipeline:** Vì mô hình quét chính là mô hình đã huấn luyện trên tập Train này (có thể đã học theo một phần nhãn lỗi), tỷ lệ `0.53%` chỉ nên hiểu là **ước lượng cận dưới của mâu thuẫn nhãn ở ngưỡng tin cậy cao**, không đồng nghĩa tập Train "sạch tuyệt đối 99.5%". Tuy nhiên kết quả cho thấy không tồn tại lỗi nhãn hệ thống quy mô lớn → chưa cần sửa thủ công `76` mẫu để huấn luyện lại ngay. Lưu ý thêm rằng khoảng cách lớn giữa `Ball COCO mAP` (`0.3091`) và `Center Recall r = 5 px` (`78.27%`) trên Validation/Test **chủ yếu bắt nguồn từ độ nhạy rất cao của chỉ số IoU ở ngưỡng `0.75–0.95` đối với vật thể nhỏ `~16 px` (Hình 2.2)**; `45` ca khung chuẩn vẽ rộng trên Train chỉ là bằng chứng phụ minh họa sự không đồng nhất độ khít nhãn chứ không phải lời giải thích trực tiếp cho trần `AP@0.5:0.95` trên tập Validation/Test.

### Nguyên mẫu Tầng Theo dõi chuỗi thời gian cho Video (Task 2 — ByteTrack & Ball Kalman)
Vì hơn một nửa số FN còn lại của cấu hình chốt (`51.8%`) gắn với nhóm bóng chồng lấn nặng với khung cầu thủ (`IoA ≥ 0.5` — dù lưu ý chồng lấn khung 2D chưa đồng nghĩa mọi trường hợp đều bị che khuất quang học hoàn toàn) và nhiều FP là vật thể trắng xuất hiện chớp tắt đơn khung, phát hiện đơn khung đã gần tiệm cận giới hạn. Nhóm xây dựng **nguyên mẫu (prototype) Tầng Tracking chuỗi thời gian** cho video gồm 3 cơ chế phối hợp:
1. **Lọc báo nhầm đơn khung:** Kết hợp cổng không gian theo vận tốc dự báo của bộ lọc Kalman [12] với xác nhận đa khung cho các phát hiện độ tin cậy trung bình, nhằm loại bỏ báo nhầm chớp tắt 1 khung ở xa quỹ đạo (như găng tay thủ môn).
2. **Bù khoảng mất bóng ngắn hạn (`1–5` khung hình):** Khi bóng biến mất từ `1` đến `5` khung hình liên tiếp giữa hai điểm neo phát hiện thật có chuyển động hợp lý (không phải chuyển cảnh), bộ lọc Kalman kết hợp **nội suy Hermite mượt** tái tạo vị trí và vận tốc quả bóng; nếu khoảng mất bóng dài hơn `5` khung hình, hệ thống ngừng nối để tránh sinh quỹ đạo giả.
3. **Theo dõi cầu thủ bằng ByteTrack [7]:** Liên kết hai giai đoạn theo độ tin cậy cao trước rồi tận dụng độ tin cậy thấp cho các quỹ đạo đang hoạt động nhằm duy trì mã định danh cầu thủ qua các pha tranh chấp đông người.

**Phạm vi kiểm chứng và giới hạn:** Do `SoccerNet_v3_H250` là tập **ảnh tĩnh rời** (không phải chuỗi video liên tục có nhãn ID), nguyên mẫu Tracking hiện chỉ mới được **kiểm chứng cơ học trên kịch bản tổng hợp có kiểm soát và đoạn video thử nghiệm ngắn**: xác nhận bộ lọc loại được báo nhầm đơn khung xa quỹ đạo, nối được khoảng che khuất ngắn (3 khung liên tiếp trong mẫu thử), không nối sai trên khoảng mất bóng dài `8` khung và giữ ổn định ID cầu thủ khi độ tin cậy giảm tạm thời. Kết quả này **chưa đủ để kết luận định lượng về hiệu năng theo dõi thực tế**; việc đánh giá bằng các chỉ số chuẩn MOT (`MOTA`, `IDF1`, `HOTA`) trên tập video có nhãn ID như *SoccerNet-Tracking* [4] được đặt làm bước đánh giá bắt buộc tiếp theo.

---

## 5.7 Hạn chế của Hệ thống Hiện tại

1. **Chưa đánh giá định lượng MOT trên dữ liệu chuỗi video chuẩn và giới hạn che khuất `> 5` khung hình:** Nguyên mẫu Tracking Task 2 mới được kiểm chứng cơ học trên kịch bản tổng hợp và đoạn video thử nghiệm ngắn (chưa đo `MOTA`, `IDF1`, `HOTA` trên *SoccerNet-Tracking*); với tình huống che khuất kéo dài trên `5` khung hình hoặc bóng ra ngoài khung quay, cần mô hình dự báo quỹ đạo phi tuyến dài hạn hơn.
2. **Đánh đổi giữa độ chính xác tối đa, tỷ lệ báo nhầm và tốc độ toàn tuyến:** Cấu hình **3-View WBF TTA** tối đa hóa độ chính xác offline (`~10.8 FPS`), nhưng làm tăng nhẹ `0-ball FP/img` lên `0.1985` trên Validation (so với `0.1317` của E1). Chế độ đơn lượt `1408`/`1536` đạt `~24–30 FPS` cho **riêng bộ phát hiện** (chấp nhận giảm `~1.1–1.5%` Ball AP@0.5 so với 3-View TTA và chưa cộng chi phí Tracking cũng như giải mã/mã hóa video).
3. **Giới hạn miền dữ liệu và phân tách vai trò cầu thủ:** Dữ liệu thuộc phát sóng truyền hình chuyên nghiệp châu Âu giai đoạn 2014–2017 (chưa kiểm thử trên góc máy nghiệp dư hoặc sân cỏ nhân tạo); lớp `person` hiện gộp chung cầu thủ hai đội, thủ môn, trọng tài và ban huấn luyện.

---

# CHƯƠNG 6: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 6.1 Kết luận

Đồ án đã hoàn thành mục tiêu bắt buộc (**Task 1: Phát hiện cầu thủ và quả bóng**) và xây dựng nguyên mẫu mở rộng (**Task 2: Theo dõi đa đối tượng & Quỹ đạo bóng cho Video**) với 5 kết quả chính có căn cứ định lượng:
1. **Xây dựng pipeline Học sâu có kiểm soát và cách ly chọn mô hình:** Kiểm toán `19,786` ảnh (`0` rò rỉ trận), loại `10` ảnh trùng lặp nội dung trên Train, vận hành vòng lặp có kiểm soát `E0 → E1 (80 ep) → E2 (trọn 80 ep)` và cách ly hoàn toàn tập Held-Out Test khỏi mọi bước chọn mô hình, checkpoint và ngưỡng.
2. **Kết quả thực nghiệm phù hợp mạnh với giả thuyết độ phân giải từ EDA và tuyển chọn Checkpoint thống nhất bằng `BallRank`:** Nâng độ phân giải `640 → 1280` (giảm bóng `< 8 px` từ `59.5%` xuống `2.5%`) kéo `Ball AP@0.5` trên Validation từ `0.4816 → 0.6443` và tăng đồng đều Recall trên mọi nhóm bóng nhỏ/trung bình; phân tích động học 80 epoch cho thấy mô hình bão hòa ở Ep 50–65 và có xu hướng quá khớp định vị nhẹ ở Ep 71–80, giúp khóa **Checkpoint Mốc 50 (Epoch 51)** (đạt hạng #1 `BallRank`, Center F1 cao nhất và `0-ball FP/img` thấp nhất `0.1756` trong nhóm ứng viên).
3. **Khai thác cải thiện không cần huấn luyện lại nhờ tối ưu suy luận phù hợp vật thể nhỏ:** Thiết kế **3-View Multi-Scale WBF TTA** (`1280` + lật ngang + `1536`, hợp nhất WBF tách lớp) tăng thêm **`+2.98%` Ball AP@0.5 (`0.6742`)** và **`+3.22%` Recall (`77.78%`)** trên Validation (đổi lại độ trễ `92.9 ms` và mức `0-ball FP/img = 0.1985` vẫn trong ngưỡng `≤ 0.25`), đồng thời làm rõ vì sao TTA mặc định thu nhỏ tỷ lệ gây giảm điểm trên vật thể nhỏ.
4. **Kết quả Held-Out Test (`2,692` ảnh) vượt mốc bài báo gốc trên toàn bộ chỉ số lớp `ball` và `Person COCO mAP`:** Tại ngưỡng khóa `0.20` từ Validation, cấu hình chốt **E2 (Mốc 50 + 3-View WBF TTA)** đạt **`Ball AP@0.5 = 0.6660`**, **`Ball AP11 = 0.6576`** (`+0.1215` so với `0.5361`), **`Ball COCO mAP = 0.3091`** (`+0.0729`), **`Ball Center r = 5 px Recall = 78.27%`** (`+7.57 điểm %`, `F1 = 81.50%`, `r = 10 px Recall = 81.50%`), **`Person COCO mAP = 0.7254`** (`+0.0229`, `Person AP@0.5 = 0.9728`) và ngang bằng ở trần bão hòa **`Person AP11 = 0.9058`** (ghi nhận minh bạch sự khác biệt về 3 lượt suy luận và nguồn tiền huấn luyện Objects365 + COCO; đồng thời mốc đối chiếu đơn lượt `E2 Ep 28` gọn nhẹ hơn `20.5%` tham số vẫn vượt bài gốc trên các chỉ số mục tiêu).
5. **Khép kín phân tích lỗi 7 lát cắt → Kiểm toán mâu thuẫn nhãn Train → Nguyên mẫu Tracking Video:** Kiểm toán `14,358` ảnh huấn luyện ghi nhận cận dưới mâu thuẫn nhãn độ tin cậy cao là `0.53%` (`76` ca, không có lỗi hệ thống quy mô lớn); đồng thời xây dựng và kiểm chứng cơ học nguyên mẫu **ByteTrack + Ball Kalman & nội suy `1–5` khung hình** để sẵn sàng đánh giá MOT ở giai đoạn kế tiếp.

---

## 6.2 Hướng Phát triển Tiếp theo

1. **Đánh giá định lượng MOT cho Task 2 trên dữ liệu chuỗi video chuẩn:** Đánh giá nguyên mẫu ByteTrack + Ball Kalman trên bộ *SoccerNet-Tracking* [4] bằng các chỉ số `MOTA`, `IDF1`, `HOTA`, đồng thời đo tốc độ toàn tuyến gồm giải mã video, phát hiện và theo dõi.
2. **Thử nghiệm ngắn cải thiện chống nhòe chuyển động (`E5 Pilot`):** Nếu có thêm ngân sách GPU cho Task 1, chạy thử nghiệm ngắn `20` epoch giảm mức co giãn quá mạnh khi tăng cường dữ liệu (`0.25`, giảm Mosaic `0.5`) kết hợp tăng cường *Motion Blur*; chỉ mở rộng toàn phần nếu vượt rõ rệt E2 trên tập Validation.
3. **Tối ưu suy luận lượng tử hóa tốc độ cao:** Tối ưu hóa đồ thị suy luận ở độ chính xác thấp hơn nhằm tăng thông lượng xử lý video dài ở độ phân giải cao.
4. **Hoàn thiện chuỗi phân tích chiến thuật tự động (Task 3 → Task 5):** Tham khảo kiến trúc hệ thống phân tích sân bóng như Football-PitchVision [13], nối trực tiếp đầu ra Detection + Tracking sang **Team Assignment** (phân tách đội bóng, thủ môn và trọng tài bằng màu áo/đặc trưng nhúng) → **Pitch Keypoint Mapping** (phép chiếu Homography lên sơ đồ sân 2D) → **Thống kê chiến thuật tự động** (cự ly di chuyển, tốc độ, tỷ lệ kiểm soát bóng, đội hình).

---

# TÀI LIỆU THAM KHẢO

1. Moutselos, K., & Maglogiannis, I. (2023). *Setting a Baseline for long-shot real-time Player and Ball detection*. arXiv preprint arXiv:2311.06892. https://arxiv.org/pdf/2311.06892
2. Moutselos, K., & Maglogiannis, I. (2023). *SoccerNet_v3_H250 (Version 1.0)* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.7808511 (CC BY 4.0).
3. Cioppa, A., Deliège, A., Giancola, S., Ghanem, B., & Van Droogenbroeck, M. (2022). *Scaling up SoccerNet with multi-view spatial localization and re-identification (SoccerNet-v3)*. In *Proceedings of the IEEE/CVF CVPR Workshops (CVPRW)*, 2022. https://pmc.ncbi.nlm.nih.gov/articles/PMC9210334
4. Cioppa, A., Giancola, S., Deliège, A., Kang, L., Zhou, X., Cheng, Z., Ghanem, B., & Van Droogenbroeck, M. (2022). *SoccerNet-Tracking: Multiple Object Tracking Dataset and Benchmark in Soccer Videos*. In *CVPRW 2022* (arXiv:2204.06918). https://arxiv.org/pdf/2204.06918
5. Komorowski, J., Kurzejamski, G., & Sarwas, G. (2020). *FootAndBall: Integrated player and ball detector*. In *Proceedings of VISIGRAPP / VISAPP 2020*.
6. Solovyev, R., Wang, W., & Gabruseva, T. (2021). *Weighted Boxes Fusion: Ensembling boxes from different object detection models*. *Image and Vision Computing*, 107, 104117.
7. Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., Luo, P., Liu, W., & Wang, X. (2022). *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*. In *ECCV 2022*.
8. Akyon, F. C., Altinuc, S. O., & Temizel, A. (2022). *Slicing Aided Hyper Inference and Fine-Tuning for Small Object Detection (SAHI)*. In *IEEE ICIP 2022*.
9. Jocher, G., Qiu, J., Liu, M., Lyu, S., Akyon, F. C., & Kalfaoglu, M. E. (2026). *Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models*. arXiv preprint arXiv:2606.03748. https://arxiv.org/abs/2606.03748
10. Zhao, Y., Lv, W., Xu, S., Wei, J., Wang, G., Dang, Q., Liu, Y., & Chen, J. (2024). *DETRs Beat YOLOs on Real-Time Object Detection*. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2024)*.
11. Robinson, I., Robicheaux, P., Popov, M., Ramanan, D., & Peri, N. (2026). *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*. In *International Conference on Learning Representations (ICLR 2026)* (arXiv:2511.09554). https://arxiv.org/abs/2511.09554
12. Kalman, R. E. (1960). *A New Approach to Linear Filtering and Prediction Problems*. *Journal of Basic Engineering*, 82(1), 35–45.
13. Football-PitchVision Open-Source Pipeline Reference. https://github.com/DesusLove/Football-PitchVision
14. Nghiên cứu quy trình phân tích video bóng đá (Giải hạng nhất Phần Lan). https://jyx.jyu.fi/bitstreams/c64e12c2-5cf7-4c72-93fa-419eb01bcf97/download
