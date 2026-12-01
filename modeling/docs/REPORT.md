---
title: Football Object Detection - Pipeline Overall
doc_type: Pipeline
version: 1.0.0
status: ready_for_report
---

# Tóm tắt context cho agent

- **Trọng tâm duy nhất:** model **object detection** phát hiện `ball` và `person` (cầu thủ) tốt trên frame bóng đá truyền hình.
- **Ngoài phạm vi (mục tương lai):** tracking, re-id, phân đội, pitch mapping, thống kê trận đấu.
- **Dữ liệu:** dùng bản gốc `SoccerNet_v3_H250` của Moutselos & Maglogiannis (2023) trên [GitHub](https://github.com/kmouts/SoccerNet_v3_H250) / [Zenodo](https://zenodo.org/records/7808511) (DOI `10.5281/zenodo.7808511`, CC BY 4.0) đặt tại `modeling/data/raw/SoccerNet_v3_H250/`.
- **Môi trường & Cấu trúc:** toàn bộ cấu trúc ML tính từ thư mục `modeling/`; hỗ trợ chạy đồng bộ cả **Local Windows (RTX 4060 Laptop 8 GB VRAM)** lẫn **Google Colab + Google Drive** qua `modeling/src/utils/paths.py`.
- **Khởi tạo & Mô hình đã chốt:** `yolo26n.pt` (COCO pretrained, `2.39M` fused params, NMS-free end-to-end) fine-tune có kiểm soát qua chuỗi `E0 (Zero-Shot 640) → E1 (Fine-tune 640) → E2 (Fine-tune 1280)`. **Không** dùng weights đã train/fine-tune sẵn trên dữ liệu bóng đá của bên thứ ba.
- **Ràng buộc chung:** không bịa số liệu; mọi con số metric đều được đo trực tiếp bằng mã nguồn đánh giá thống nhất (`modeling/scripts/evaluate.py`).

---

# 1. Business Requirement

## Nội dung giải thích

- **Bối cảnh:** Huấn luyện viên và analyst cần xem lại trận đấu để rút kinh nghiệm. Việc xem video và ghi số liệu thủ công tốn nhiều thời gian. `[Giả định]`
- **Các users liên quan:** HLV, analyst video, cầu thủ (người nhận phản hồi), ban quản lý đội/CLB. `[Giả định]`
- **Quy trình hiện tại:** Quay trận → cắt và tag clip thủ công bằng phần mềm → vẽ chú thích → trình bày cho đội; chu kỳ lặp theo tuần. `[Kỹ sư xác nhận, hiện chỉ có nguồn tham khảo]`
- **Điều quan trọng nhất:** Biết **ai và bóng ở đâu** trong từng frame, vì đây là nền cho mọi phân tích sau này. `[Kỹ sư điền]`
- **Các ngoại lệ:** Bóng nhỏ, nhanh, bị che; cầu thủ đứng sát nhau; nhiều góc quay và độ phân giải khác nhau. `[Kỹ sư điền]`
- **Business objectives:** Giảm thời gian xem và tag thủ công; có dữ liệu vị trí tự động với chi phí thấp. `[Giả định]`
- **User pain points:** Tag thủ công tốn thời gian; phần mềm và dịch vụ đắt; thiếu dữ liệu tự động; công cụ phân mảnh.
- **Họ cung cấp được gì:** Dataset gốc `SoccerNet_v3_H250` (frame truyền hình long-shot có nhãn bbox định dạng YOLO cho `ball` và `person`).
- **Mong muốn của họ:** Hệ thống giúp phân tích trận bóng đá.

## Nội dung kỹ thuật

- **Input:**
- **Output:**

## Tham khảo

- Nghiên cứu về analyst ở giải hạng nhất Phần Lan: https://jyx.jyu.fi/bitstreams/c64e12c2-5cf7-4c72-93fa-419eb01bcf97/download
- Blog quy trình và case study: Hudl, Veo, Catapult.
- Tin VFF mở lớp phân tích đầu tiên (4/2025): https://7bong.com/tin-tuc/bong-da-viet-nam-lan-dau-co-lop-hoc-phan-tich/281

---

# 2. Problem Definition layer

## Nội dung báo cáo

- **Tên đề tài:** Xây dựng hệ thống phân tích trận bóng đá từ video truyền hình bằng thị giác máy tính; hoàn thành tối thiểu: model object detection cầu thủ và bóng.
- **Hướng chính:** Tự động hoá (xử lý offline, chưa yêu cầu realtime).
- **Các bài toán (ML task) của hệ thống:**

  | #   | Task                           | Input                          | Output                                               | Mức                          |
  | --- | ------------------------------ | ------------------------------ | ---------------------------------------------------- | ---------------------------- |
  | 1   | **Object detection**           | Ảnh/frame RGB                  | Bounding box + class (`ball`, `person`) + confidence | **Bắt buộc (mức tối thiểu)** |
  | 2   | Multi-object tracking (gán ID) | Chuỗi frame + kết quả Task 1   | ID ổn định cho từng người/bóng qua các frame         | Mở rộng                      |
  | 3   | Team assignment (phân đội)     | Vùng ảnh của người từ Task 1/2 | Nhãn đội                                             | Mở rộng `[Kỹ sư xác nhận]`   |
  | 4   | Pitch mapping                  | Frame + điểm mốc trên sân      | Tọa độ trên sân                                      | Mở rộng `[Kỹ sư xác nhận]`   |
  | 5   | Analytics                      | Tọa độ + ID + đội              | Quãng đường, tốc độ, possession, đội hình            | Mở rộng `[Kỹ sư xác nhận]`   |

  Task 2 đến 5 đều phụ thuộc đầu ra của Task 1.

- **Input (hệ thống):** Video trận đấu truyền hình (chuỗi frame RGB, 1280x720 hoặc 1920x1080). Dữ liệu được cung cấp hiện là ảnh rời, chỉ phục vụ Task 1.
- **Output (hệ thống):** Vị trí người và bóng trong từng frame (Task 1); ID, đội, tọa độ sân, thống kê (Task 2 đến 5, mở rộng).
- **Target:**
  - _Mức tối thiểu phải hoàn thành:_ Task 1, model detect tốt cả `ball` và `person`. `ball` là class quyết định vì nhỏ, nhanh, hay bị che.
  - _Ngưỡng mục tiêu đã chốt sau E0 và đối chiếu Paper Table I (Moutselos & Maglogiannis, 2023):_
    - Vượt rõ rệt Baseline nội bộ **E0** (`Ball AP@0.5 = 0.1843`, `Center r=5px Recall = 0.2308`, `Person AP@0.5 = 0.8607`).
    - Cạnh tranh/vượt mốc mạnh nhất của paper gốc **`YOLOv8n @ 1200`** trên cùng tập Test (`Ball AP11 >= 0.5361`, `Ball COCO mAP >= 0.2362`, `Ball Center r=5px Recall >= 0.707`, `Person COCO mAP >= 0.7025`) với kích thước model gọn nhẹ (`~2.4M` params). → **Đã đạt & vượt toàn diện ở E2 (Layer 8).**
  - _Mở rộng:_ chỉ ghi mục tiêu đo lường khi bắt đầu làm từng task; chưa gắn tiêu chí chấp nhận.

- **Dữ liệu:**
  - _Nguồn:_ Bản gốc `SoccerNet_v3_H250` v1.0 do tác giả Moutselos & Maglogiannis (2023) công bố trên [Zenodo](https://zenodo.org/records/7808511) (DOI `10.5281/zenodo.7808511`) và [GitHub](https://github.com/kmouts/SoccerNet_v3_H250), dẫn xuất từ SoccerNet-v3 bằng bộ lọc long-shot (`max_player_height <= 250 px`). Không dùng bản re-upload `Ultralytics Platform (chutso)` do lệch nhẹ số ảnh.
  - _Định dạng dữ liệu:_ ảnh `.jpg` và nhãn YOLO `.txt` (`<class> <x_center> <y_center> <w> <h>` chuẩn hóa trong `[0, 1]`), chia theo thư mục `<split>/{images, labels}`. Class `0: ball`, `1: person`.
  - _Quy mô:_ `19,786` ảnh (`train`: `14,368` / `valid`: `2,726` / `test`: `2,692`), `399` trận (`290` / `55` / `54`), tổng `289,690` bounding box (`15,502` `ball`, `274,188` `person`) — đã xác minh trực tiếp bằng audit/EDA.
  - _Giới hạn:_ ảnh rời, không có ID đối tượng, nên **chỉ đủ cho Task 1**.
  - _Quyền sử dụng:_ Giấy phép **CC BY 4.0**, bắt buộc ghi nguồn: _Moutselos, K., & Maglogiannis, I. (2023). SoccerNet_v3_H250 (Version 1.0) [Dataset]. Zenodo._
  - _Phương án thay thế:_ tự chuyển từ SoccerNet-v3 gốc nếu cần tách riêng 7 class người hoặc lọc ngưỡng chiều cao động theo độ phân giải.
- **Scope:**
  - _Bắt buộc:_ Task 1: baseline, fine-tune, error analysis trên Validation, đánh giá Test 1 lần.
  - _Mở rộng:_ Task 2 đến 5, làm khi Task 1 đã đạt.
- **Constraints:**
  - Khởi tạo từ pretrained tổng quát (COCO/ImageNet); không dùng checkpoint bóng đá của bên thứ ba.
  - Full training do kỹ sư chạy; agent chỉ chạy smoke test.
  - Chỉ tune trên Validation; Test chấm 1 lần cuối.
  - Không bịa số liệu.
  - Phạm vi dữ liệu: bóng đá truyền hình châu Âu, mùa 2014-2017.
- **Evaluation:**
  - _Task 1:_ AP, Precision, Recall **riêng cho `ball` và `person`**; mAP@0.5 và mAP@0.5:0.95.

  - _Cách chia dữ liệu:_ dùng split có sẵn, audit leakage theo trận (tên file chứa mã trận); nếu rò rỉ thì chia lại theo trận.
  - _Task mở rộng:_ chọn chỉ số khi bắt đầu làm (ví dụ chỉ số tracking chuẩn cho Task 2).

- **Kế hoạch và rủi ro:**
  - _Phân công, mốc hoàn thành:_ `[Kỹ sư điền]`
  - _Rủi ro và cách xử lý:_

    | Rủi ro                                     | Cách xử lý                                                          |
    | ------------------------------------------ | ------------------------------------------------------------------- |
    | Ôm nhiều task làm Task 1 bị làm nông       | Khóa mức tối thiểu là Task 1; chỉ sang task mở rộng khi Task 1 xong |
    | Ball rất nhỏ khi train ở độ phân giải thấp | Thử tăng độ phân giải đầu vào, slicing khi inference; đo riêng ball |
    | Split rò rỉ giữa các frame cùng trận       | Audit theo trận, chia lại nếu cần                                   |
    | Nhãn là bản chuyển đổi từ SoccerNet-v3     | Vẽ 40 ảnh mẫu kèm crop vùng ball để kiểm tra trực quan              |
    | Tuân thủ giấy phép CC BY 4.0               | Ghi đầy đủ citation trong `SOURCE.md` và `REPORT.md`                |
    | `person` gộp cầu thủ, thủ môn, trọng tài   | Ghi rõ trong Scope; tách là mở rộng                                 |
    | Mất đồng bộ đường dẫn giữa Local và Colab  | Dùng module `modeling/src/utils/paths.py` và relative POSIX path    |
    | Chưa chốt model                            | So sánh các model ứng viên trên Validation, chọn theo số liệu thật  |
    | GPU hạn chế                                | Thử trên tập con trước; ưu tiên model nhỏ khi thử nghiệm            |

- **Sơ đồ phát triển task:**

```mermaid
flowchart LR
    A[Analyst / HLV] --> B[Đưa video trận đấu]
    B --> C[Task 1: Detect người và bóng - BẮT BUỘC]
    C --> D[Bounding box + class + confidence]
    D -.-> E[Task 2: Tracking ID - mở rộng]
    E -.-> F[Task 3: Phân đội - mở rộng]
    E -.-> G[Task 4: Pitch mapping - mở rộng]
    F -.-> H[Task 5: Thống kê - mở rộng]
    G -.-> H
```

## Nội dung kỹ thuật

---

# 3. Project Reference Layer

## Nội dung báo cáo

### 3.1 SoccerNet-Tracking

- **Task giải quyết:** Theo dõi nhiều đối tượng (player, referee, ball) trong video bóng đá.
- **Literature review:** Benchmark có bounding box và tracklet ID cho bóng đá.
- **Cách làm, core idea:** 200 đoạn 30 giây và một hiệp 45 phút, 25fps, có nhãn box và ID.
- **Result:** Tác giả nhận xét bài toán chưa được giải quyết tốt, nhất là khi chuyển động nhanh hoặc bị che nặng. Số liệu benchmark: `[Agent trích từ bài]`.
- **Link:** https://arxiv.org/pdf/2204.06918

### 3.2 SoccerNet-v3

- **Task giải quyết:** Annotation không gian cho bóng đá; là nguồn nhãn gốc của dataset được cung cấp.
- **Literature review:** Bộ ảnh đa góc nhìn có box cho người trên sân và ball.
- **Cách làm, core idea:** 33,986 ảnh, 1,324,732 annotation; gán nhãn player (trái/phải), goalkeeper, referee, staff và ball.
- **Result:** Là tập nhãn gốc. Chất lượng nhãn của bản chuyển đổi cần audit.
- **Link:** https://pmc.ncbi.nlm.nih.gov/articles/PMC9210334

### 3.3 Setting a Baseline for long-shot real-time Player and Ball detection (Moutselos & Maglogiannis, 2023)

- **Task giải quyết:** Detect `player` và `ball` ở cảnh quay xa (long-shot), tốc độ gần realtime; đồng thời dựng một baseline đánh giá công bằng để các bài sau so sánh.
- **Link:** Paper https://arxiv.org/pdf/2311.06892 · Dataset https://github.com/kmouts/SoccerNet_v3_H250 · Code model và metric https://github.com/kmouts/FootAndBall

**Description**

**1. Dataset họ dùng**

- Tự tạo `SoccerNet_v3_H250` từ SoccerNet-v3 (400 trận, chia theo trận 290/55/55 cho train/val/test).
- Chỉ giữ frame cảnh quay xa: chiều cao box của người không quá 250 px. Ảnh đổi từ png sang jpg, nhãn sang định dạng YOLO.
- 2 class: `0 = ball`, `1 = person`. `person` gộp cả 7 loại người trong nhãn gốc (cầu thủ và thủ môn trái/phải, trọng tài chính/phụ, staff).
- Ảnh train có 5 kích thước, phần lớn là 1280x720 và 1920x1080; val và test chỉ có hai kích thước này. Bài cho biết phân bố ở val/test tương tự train nên đánh giá không bị lệch.
- Giữ nguyên split của SoccerNet: `14,368` / `2,726` / `2,692` ảnh. **Đây chính là bộ dataset gốc đang đặt tại `modeling/data/raw/SoccerNet_v3_H250/`.**
- Vì sao họ tự tạo thay vì dùng dataset cũ (ISSIA-CNR, Soccer Player Detection): nhãn có lỗi (box chỉ ôm một phần người, thiếu thủ môn, ball chỉ có tâm chứ không có box, một bộ không có ball) và cách chia train/test thường không rõ.

**2. Có dùng pretrained không**

- **YOLOv8n:** có, transfer learning từ COCO pretrained.
- **FootAndBall:** không, train from scratch (chỉ 198,840 tham số).
- Họ còn đánh giá thêm hai bản "gốc" chưa train trên dữ liệu này (FootAndBall công bố sẵn, YOLOv8n COCO) để làm mốc so sánh.

**3. Vì sao chọn hai model này**

- FootAndBall: model chuyên cho player và ball ở cảnh quay xa, dùng FPN để bắt vật rất khác kích thước (bóng và người), rất nhẹ, được xem là chuẩn của lĩnh vực.
- YOLOv8n: bản YOLO mới nhất lúc đó, anchor-free, cỡ nhỏ nhất (3,006,038 tham số). Câu hỏi nghiên cứu: YOLO mới có cạnh tranh được với FootAndBall khi bóng nhỏ hơn người rất nhiều và phải chạy nhanh không. Có ý kiến lo YOLOv7 yếu ở vật nhỏ, nhưng đó đúng là khó khăn của bóng đá nên họ thử.

**4. Fine-tune hay from scratch, và kỹ thuật dùng**

|              | FootAndBall                                                                             | YOLOv8n                                                                                               |
| ------------ | --------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| Khởi tạo     | From scratch                                                                            | COCO pretrained (transfer)                                                                            |
| Huấn luyện   | 200 epoch, lr 1e-3, batch 12                                                            | Tối đa 100 epoch, early stopping patience 5, SGD lr 0.01, AutoBatch (batch 53 ở 640, batch 14 ở 1200) |
| Augmentation | CenterCrop 1280x720, ColorJitter, RandomAffine (xoay ±5°, scale 0.8-1.2, lật ngang 0.5) | Bài không nêu chi tiết                                                                                |
| Độ phân giải | Giữ nguyên ảnh                                                                          | Thử `imgsz` 640 và 1200                                                                               |

Kỹ thuật đáng học:

- **So sánh độ phân giải đầu vào** (640 và 1200) cho cùng một model, để thấy tác động lên bóng.
- **Sửa lỗi augmentation của FootAndBall:** code gốc xóa box nếu crop chạm box dù chỉ 1 pixel; họ đổi thành chỉ xóa khi quá nửa diện tích box nằm ngoài ảnh.
- **Đánh giá công bằng:** cùng code, cùng metric, batch size 1, cùng phần cứng (RTX 3080). Metric gồm AP11 (IoU lớn hơn 0.5, giống FootAndBall) và COCO mAP (IoU từ 0.5 đến 0.95, khắt khe hơn). Riêng ball còn tính Precision/Recall theo điểm: dự đoán đúng khi tâm box cách tâm nhãn không quá 5 px.
- Với YOLOv8n 1200, early stopping được kích hoạt và model ở epoch 56 được chọn là tốt nhất. Khi suy luận, ảnh được resize rồi đệm thành hình vuông (640x640 cho bản 640; 1280x1280 cho bản 1200).

**5. Kết quả (tập Test của SoccerNet_v3_H250)**

| Model                   | Person AP11 | Person COCO mAP | Ball AP11 | Ball COCO mAP | Ball Recall (tâm trong 5 px) | Thời gian (ms) |
| ----------------------- | ----------- | --------------- | --------- | ------------- | ---------------------------- | -------------- |
| FootAndBall gốc         | 0.3254      | 0.0771          | 0.0096    | 0.0003        | 0.022                        | 9.5            |
| FootAndBall train lại   | 0.3905      | 0.1045          | 0.0165    | 0.0029        | 0.678                        | 9.4            |
| YOLOv8n gốc, 640        | 0.7127      | 0.5195          | 0.1333    | 0.0370        | 0.118                        | 7.2 / 9.0      |
| YOLOv8n fine-tune, 640  | 0.9052      | 0.6824          | 0.3093    | 0.1207        | 0.410                        | 7.3 / 9.2      |
| YOLOv8n fine-tune, 1200 | 0.9058      | 0.7025          | 0.5361    | 0.2362        | 0.707                        | 7.4 / 10.2     |

Với YOLO, thời gian ghi dạng "chỉ inference / tổng gồm tiền xử lý".

**6. Họ rút ra kinh nghiệm gì**

- Fine-tune trên dữ liệu bóng đá giúp **ball cải thiện rất mạnh**, còn person chỉ tăng nhẹ ở FootAndBall. Ví dụ recall ball của FootAndBall tăng từ 2% lên 68%.
- **Tăng độ phân giải 640 lên 1200 giúp ball rõ rệt** (COCO mAP ball từ 0.1207 lên 0.2362, recall từ 0.410 lên 0.707) nhưng person gần như không đổi.
- YOLOv8n thắng FootAndBall dù nhiều tham số hơn hơn 15 lần, mà thời gian inference chỉ chênh khoảng 1 ms trên phần cứng của họ.
- Khó so sánh công bằng giữa các bài vì: dataset cũ lỗi nhãn, split không rõ, thiếu code đánh giá, mỗi bài dùng metric khác nhau, phần cứng khác nhau. Bài khuyên ghi rõ metric, phiên bản code, batch size, phần cứng.
- Hạn chế họ tự nêu: ngưỡng 250 px chưa tối ưu (nên lọc theo độ phân giải ảnh), chưa thử mixed precision, chỉ so hai kiến trúc.

**7. Áp dụng cho project (chỉ tham khảo, không sao chép)**

- Giải thích nguồn gốc dataset: `person` gộp mọi loại người là do tác giả chủ động; split theo trận được kế thừa từ SoccerNet.
- Bài dùng YOLOv8n nhưng project **chưa chốt model**; coi đây là một ứng viên và một mốc so sánh, không phải quyết định.
- Giả thuyết "tăng độ phân giải giúp ball" đã có bằng chứng ở bài này, nên đưa vào kế hoạch thí nghiệm, và vẫn phải tự đo.
- Không dùng checkpoint họ đã train; chỉ học kỹ thuật và cách đánh giá.
- Gợi ý kỳ vọng cho baseline E0: trong bài, YOLOv8n COCO chưa train thêm đạt Person AP11 0.7127 nhưng Ball AP11 chỉ 0.1333 và recall 0.118 (bài không nêu rõ cách ánh xạ class). Đây chỉ là kỳ vọng tham khảo, số của bạn phải tự đo.
- Khi so số của bạn với số trong bài, ghi rõ metric nào. Cách tính ball theo điểm (5 px) khác COCO mAP, và số của bạn sẽ khác nếu model, phiên bản code hoặc số ảnh khác.

### 3.4 Football-PitchVision (repo)

- **Task giải quyết:** Pipeline phân tích bóng đá end-to-end.
- **Literature review:** Repo demo, không phải benchmark.
- **Cách làm, core idea:** Detect player/goalkeeper/referee/ball; tracking bằng ByteTrack; phân đội bằng embedding và KMeans; ball được xử lý riêng.
- **Result:** Chưa thấy benchmark định lượng `[Agent xác nhận]`.
- **Link:** https://github.com/DesusLove/Football-PitchVision

## Nội dung kỹ thuật

- **Input:** Paper, repo và trang dataset ở trên.
- **Output:** Mục 3 của `modeling/docs/REPORT.md`.

---

# 4. Experiment Reference Layer

tạm thời bỏ layer này
do tính chưa rõ ràng.

---

# 6. Data Engineering Layer

## Sơ đồ tổng thể Layer 6

```mermaid
flowchart LR
    A["6.1 Data Collection\nmodeling/data/raw/SoccerNet_v3_H250/\n(19,786 ảnh, bất biến)"] --> B["6.2 Data Cleaning Audit\nmodeling/src/data/audit.py\n→ data/interim/{cleaning_log.csv, problems.json, exclude_list.txt}"]
    B --> C["6.3 Exploratory Data Analysis\nmodeling/src/data/eda.py + visualize.py\n→ experiments/eda/{summary.json, image_tags.csv, plots/, samples/}"]
    C --> D["6.4 Data Preprocessing\n(Chốt sau EDA: exclude 10 train MD5 dups,\nconfigs/data.yaml portable Local ↔ Colab)"]
```

## Nội dung kỹ thuật tổng thể Layer 6

- **Root path & Portability (Local Windows ↔ Google Colab + Google Drive):**
  - Toàn bộ cấu trúc ML nằm gọn trong `modeling/`.
  - Đường dẫn được quản lý tập trung qua `modeling/src/utils/paths.py` theo thứ tự ưu tiên: CLI `--root` → env `MODELING_ROOT` → tự suy ra từ `Path(__file__).resolve()` (không phụ thuộc `cwd`). Hỗ trợ tách riêng `DATA_ROOT` (`--data-root` / env `DATA_ROOT`) cho trường hợp đọc dataset từ SSD tạm `/content/data` trên Colab trong khi vẫn lưu runs/artifacts trên Google Drive.
- **Input:** `modeling/data/raw/SoccerNet_v3_H250/`, `modeling/configs/eda.yaml`.
- **Output:** `modeling/data/raw/SoccerNet_v3_H250/SOURCE.md`, `modeling/data/interim/{cleaning_log.csv, problems.json, exclude_list.txt}`, `modeling/experiments/eda/{summary.json, match_splits.csv, image_tags.csv, box_stats.csv, plots/*.png, samples/*.jpg}`.

---

## 6.1 Data Collection

### 6.1.1 Nguồn thu thập & Lưu trữ

- **Nguồn thu thập:**
  - Bản gốc từ tác giả trên Zenodo: https://zenodo.org/records/7808511 (DOI `10.5281/zenodo.7808511`, Version 1.0, 07/04/2023).
  - Giấy phép **CC BY 4.0**, bắt buộc ghi nguồn: Moutselos, K., & Maglogiannis, I. (2023). _SoccerNet_v3_H250_ (Version 1.0) [Dataset]. Zenodo.
  - Mô tả và code của tác giả: https://github.com/kmouts/SoccerNet_v3_H250.
  - Bản re-upload trên Ultralytics Platform (`chutso`) không dùng (audit mục 6.2 xác nhận đúng 10 ảnh train + 1 ảnh valid chênh lệch chính là 11 cặp ảnh trùng MD5 mà nền tảng này tự loại bỏ).
- **Lưu ở đâu:** **folder**, không dùng database. Dữ liệu là ảnh `.jpg` và nhãn `.txt` tĩnh (~2.5 GB), framework đọc thẳng từ đĩa. Đặt tại `modeling/data/raw/SoccerNet_v3_H250/`, bất biến (chỉ đọc), đã cấu hình trong `.gitignore` (chỉ giữ `SOURCE.md` trên Git).
- **Cấu trúc thực tế sau giải nén:** dạng `<split>/{images, labels}` với `train` (`14,368` ảnh / `14,368` nhãn + `labels.cache`), `valid` (`2,726` ảnh / `2,726` nhãn + `labels.cache`), `test` (`2,692` ảnh / `2,692` nhãn). Hai file `labels.cache` có sẵn trong gói giải nén được giữ nguyên để đảm bảo `raw/` bất biến; toàn bộ script tự đọc trực tiếp `.jpg`/`.txt`.
- **Đảm bảo toàn vẹn:** file `YOLO.zip` (~2.5 GB, Zenodo MD5 `cdc2401a3275615da894a1b8edfec119`), đã ghi nguồn, giấy phép và số liệu kiểm đếm vào `modeling/data/raw/SoccerNet_v3_H250/SOURCE.md`.

### 6.1.2 Data Feature (Đặc trưng dữ liệu)

| Nhóm         | Đặc trưng                       | Nội dung                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Nguồn                                                                                 |
| :----------- | :------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------ |
| **Phạm vi**  | Miền dữ liệu                    | Bóng đá chuyên nghiệp châu Âu (phát sóng truyền hình)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Bài SoccerNet-v3                                                                      |
|              | Giải đấu (`league`)             | **6 giải:** `england_epl` (EPL), `spain_laliga` (La Liga), `italy_serie-a` (Serie A), `germany_bundesliga` (Bundesliga), `france_ligue-1` (Ligue 1), `europe_uefa-champions-league` (UEFA Champions League)                                                                                                                                                                                                                                                                                                                                        | EDA (suy từ tên file; bài gốc chỉ nói "6 giải châu Âu lớn")                           |
|              | Mùa giải (`season`)             | 3 mùa giải trong giai đoạn 2014–2017 (`2014-2015`, `2015-2016`, `2016-2017`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Bài SoccerNet-v3, EDA                                                                 |
|              | Số trận (`match`)               | **Tổng `399` trận:** `train 290` / `valid 55` / `test 54`. SoccerNet-v3 gốc có `400` trận (`290/55/55`); bộ lọc H250 làm mất hẳn 1 trận ở `test` (đã xác minh `0` lỗi parse tên file)                                                                                                                                                                                                                                                                                                                                                              | Bài H250, EDA                                                                         |
| **Ảnh**      | Loại dữ liệu                    | **Ảnh tĩnh rời rạc (discrete RGB images)** trích từ video truyền hình theo từng khoảnh khắc sự kiện — **không phải chuỗi frame video liên tục** theo thời gian                                                                                                                                                                                                                                                                                                                                                                                     | Zenodo, Bài SoccerNet-v3                                                              |
|              | Đơn vị mẫu                      | 1 ảnh tĩnh (`.jpg`), tổng **`19,786` ảnh**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Zenodo                                                                                |
|              | Cách chọn frame                 | Chọn quanh các khoảnh khắc hành động đã gắn nhãn từ SoccerNet-v2 (action spotting), kèm các frame replay của cùng khoảnh khắc — không lấy đều ngẫu nhiên theo toàn bộ thời lượng trận                                                                                                                                                                                                                                                                                                                                                              | Bài SoccerNet-v3                                                                      |
|              | Định dạng, kênh màu             | `.jpg` (tác giả chuyển từ `.png`); **100% ảnh màu 3 kênh `RGB`** (đã kiểm chứng bằng code trên đủ `19,786/19,786` ảnh, không có ảnh grayscale hay RGBA)                                                                                                                                                                                                                                                                                                                                                                                            | Bài H250, kiểm chứng bằng code (PIL)                                                  |
|              | Độ phân giải                    | `1280x720` (`67.90%`), `1920x1080` (`30.87%`); còn lại `854x480` (`143`), `1366x768` (`63`), `704x576` (`37`) chiếm `1.23%` và chỉ xuất hiện ở `train`                                                                                                                                                                                                                                                                                                                                                                                             | EDA                                                                                   |
|              | Góc máy, cảnh                   | Camera truyền hình, chủ yếu cảnh quay xa (long-shot). Bộ lọc H250 giữ các frame có chiều cao box `person` lớn nhất không quá `250 px`; chiều cao `person` trung vị khoảng `10.5%` chiều cao ảnh                                                                                                                                                                                                                                                                                                                                                    | Bài H250, EDA                                                                         |
|              | Loại frame (**Live vs Replay**) | **Live frame (`12,031` ảnh — `60.8%`):** khung hình lấy từ luồng phát sóng chính (main broadcast) tại thời điểm sự kiện diễn ra (đuôi 1 chỉ số `_<idx>.jpg`).<br>**Replay frame (`7,755` ảnh — `39.2%`):** khung hình phát lại cùng khoảnh khắc đó từ các góc máy phụ như sau cầu môn, đường biên thấp, hoặc góc zoom cận hơn (đuôi 2 chỉ số `_<idx>_<k>.jpg`).<br>So với SoccerNet-v3 gốc (`12,764` live + `21,222` replay = `33,986` ảnh), H250 giữ lại khoảng **`94.3%`** live nhưng chỉ khoảng **`36.5%`** replay vì replay thường là cảnh cận | Bài SoccerNet-v3; phân loại live/replay từ hậu tố tên file & xác minh trực quan (EDA) |
| **Nhãn**     | Loại nhãn                       | Bounding box hình chữ nhật (2D). Không có mask, keypoint, hay track ID                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | Bài H250                                                                              |
|              | Định dạng                       | 1 file `.txt` cùng tên ảnh; mỗi dòng 1 box: `class x_center y_center width height`, chuẩn hóa về `[0, 1]` theo chiều rộng `W` và chiều cao `H` ảnh                                                                                                                                                                                                                                                                                                                                                                                                 | Zenodo                                                                                |
|              | Quy đổi sang pixel              | `w_px = w * W`, `h_px = h * H`, `x1 = (xc - w/2) * W`, `y1 = (yc - h/2) * H`                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Công thức chuẩn YOLO                                                                  |
|              | Class                           | `0 = ball`, `1 = person` (gộp 7 nhóm người trong SoccerNet-v3: cầu thủ và thủ môn đội trái/phải, trọng tài chính/phụ, staff)                                                                                                                                                                                                                                                                                                                                                                                                                       | Zenodo, bài H250                                                                      |
|              | Quy tắc gắn `ball`              | Chỉ gắn **bóng đang trong cuộc**; bóng dự phòng ngoài biên không có nhãn. Mỗi ảnh thường có tối đa 1 box `ball` (ngoại lệ `11` ảnh có `2` box `ball` trong toàn dataset)                                                                                                                                                                                                                                                                                                                                                                           | Bài SoccerNet-v3, EDA                                                                 |
|              | Quy tắc gắn `person`            | **Có gắn:** cầu thủ, thủ môn, trọng tài, HLV và cầu thủ dự bị (nhóm `staff`). **Không gắn:** khán giả, nhân viên an ninh/bảo vệ, quay phim, nhiếp ảnh gia. Người bị cắt ở mép ảnh chỉ gắn nếu còn nhận diện rõ                                                                                                                                                                                                                                                                                                                                     | Bài SoccerNet-v3                                                                      |
|              | Quy trình gắn nhãn              | Gắn tay bởi 83 sinh viên (mỗi ảnh qua nhiều lượt + kiểm tra ngẫu nhiên); box `person` khởi tạo bằng detector huấn luyện trên COCO rồi chỉnh tay. Bài gốc không công bố chỉ số đồng thuận (inter-annotator agreement)                                                                                                                                                                                                                                                                                                                               | Bài SoccerNet-v3                                                                      |
| **Quy mô**   | Tổng số box                     | **`289,690`** box = `15,502` `ball` + `274,188` `person` (tỉ lệ `person:ball = 17.69 : 1`)                                                                                                                                                                                                                                                                                                                                                                                                                                                         | EDA                                                                                   |
|              | Mật độ                          | `78.29%` ảnh có `ball` (`15,491` ảnh); `21.71%` không có `ball` (`4,295` mẫu âm); `person` trung vị `14` box/ảnh                                                                                                                                                                                                                                                                                                                                                                                                                                   | EDA                                                                                   |
| **Tên file** | Quy ước                         | `<vùng>_<giải>_<mùa>_<ngày-giờ+đội+tỉ-số>_<số-frame>[_<k>].jpg`, ví dụ `europe_uefa-champions-league_2015-2016_2015-11-03-22-45ShakhtarDonetsk4-0MalmoFF_12.jpg`. Hậu tố `_<k>` là frame replay liên kết với frame `<số-frame>`                                                                                                                                                                                                                                                                                                                    | Mẫu file, EDA                                                                         |
| **Cấu trúc** | Thư mục                         | `<split>/{images, labels}` với `split ∈ {train, valid, test}`, chia theo trận (0 trận rò rỉ chéo split)                                                                                                                                                                                                                                                                                                                                                                                                                                            | Local, Audit                                                                          |
| **Không có** | Thành phần thiếu                | ID đối tượng (tracking), nhãn đội, phân tách trọng tài/thủ môn/staff, keypoint sân (pitch mapping), chuỗi frame video liên tục                                                                                                                                                                                                                                                                                                                                                                                                                     | Suy từ định dạng nhãn                                                                 |

- **Ví dụ đọc nhãn YOLO:** dòng `0 0.56077 0.48331 0.01236 0.01387` trên ảnh `1280×720` biểu diễn 1 quả bóng (`class 0`) có tâm tại `(717.8, 348.0) px` (≈ `(718, 348)`), rộng `15.8 px` và cao `10.0 px`.
- **Hàm ý thực tế khi sử dụng dataset:**
  - Dữ liệu thiên về khoảnh khắc hành động và cảnh quay xa; hiệu năng có thể suy giảm ở cảnh cận thuần túy hoặc video nghiệp dư góc máy thấp (sân phong trào).
  - Model phát hiện bóng dự phòng nằm ngoài sân sẽ bị tính là False Positive dù đó là bóng thật, vì quy tắc nhãn chỉ gắn bóng trong cuộc.
  - Khán giả/nhân viên an ninh không có nhãn trong khi HLV/cầu thủ dự bị (`staff`) có nhãn → ranh giới nhãn ở đường biên kỹ thuật có thể sinh False Positive/False Negative cho `person`.
- **Điểm lưu ý nguồn gốc chưa ghi trực tiếp trong bài gốc:** Danh sách tên 6 giải đấu được trích xuất trực tiếp từ tên file qua EDA (`0` tên file lỗi parse); bài gốc SoccerNet-v3 mô tả là "6 giải đấu lớn châu Âu". _(Số kênh màu đã được xác nhận bằng code: `19,786/19,786` ảnh đều là `RGB` 3 kênh)._

#### Mẫu dữ liệu trực quan kèm Ground-Truth Bounding Box (`train`/`valid`)

![00. Representative Dataset Samples with Ground-Truth Boxes](../experiments/eda/plots/00_dataset_samples_with_boxes.jpg)

_Ghi chú hình mẫu:_ khung **xanh lá** là `person` (`class 1`), khung **đỏ viền vàng** là `ball` (`class 0`) kèm ô **phóng to 4× vùng bóng** ở góc phải trên. Sáu ảnh minh họa các tình huống điển hình của `SoccerNet_v3_H250`: (1) Live long-shot `1080p` chuẩn, (2) bóng siêu nhỏ `6×6 px` sát biển LED trắng, (3) bóng nằm trọn bên trong box `person` (`IoA ≈ 1.0`), (4) cảnh đông `21` người có gắn nhãn HLV ở khu kỹ thuật, (5) replay cận cảnh sau lưới (bóng nhòe chuyển động + thủ môn bay ngang), và (6) mẫu âm hợp lệ không có bóng (`21.7%` tập dữ liệu).

### Nội dung kỹ thuật

- **Input:** Gói `YOLO.zip` tải từ Zenodo `7808511`.
- **Output:** `modeling/data/raw/SoccerNet_v3_H250/{train,valid,test}/{images,labels}/` (bất biến, ignore trên Git), `modeling/data/raw/SoccerNet_v3_H250/SOURCE.md`, và ảnh minh họa mẫu `modeling/experiments/eda/plots/00_dataset_samples_with_boxes.jpg` (tracked trên Git).

---

## 6.2 Data Cleaning

### Nội dung báo cáo

| Loại xử lý        | Kiểm tra                                                                    | Kết quả audit thực tế (`19,786` ảnh / `289,690` box)                                                                                                                                              | Cách xử lý                                                                                                                                      |
| ----------------- | --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| Corrupted data    | Mở và verify cấu trúc giải mã toàn bộ 19,786 ảnh                            | **`0`** ảnh hỏng                                                                                                                                                                                  | Không cần loại                                                                                                                                  |
| Missing / Orphan  | Đối chiếu 1-1 giữa `images/*.jpg` và `labels/*.txt`                         | **`0`** thiếu nhãn, **`0`** nhãn thừa (orphan)                                                                                                                                                    | Không cần loại                                                                                                                                  |
| Incorrect labels  | Số cột `!= 5`, NaN/Inf, class `∉ {0, 1}`, tọa độ ngoài `[0, 1]`, `w/h <= 0` | **`0`** lỗi format/giá trị, **`0`** box tràn biên; **`1`** cặp box `person` trùng nhau (`IoU = 0.9514`) trên `train` (`Liverpool2-2WestHam_12`)                                                   | Giữ nguyên `raw/`; ghi nhận cặp box trùng (ảnh hưởng không đáng kể trên 274k box)                                                               |
| Duplicate samples | MD5 toàn bộ ảnh (trong từng split & chéo split); parse tên file theo trận   | **`0`** ảnh trùng chéo split; **`0`** trận rò rỉ chéo split (`290 / 55 / 54` trận, `0` tên file lỗi regex). Trùng MD5 **nội bộ**: **`10`** cặp ở `train`, **`1`** cặp ở `valid`, **`0`** ở `test` | Khuyến nghị loại **`10` bản sao dư trong `train`** qua `exclude_list.txt` ở Layer 6.4; giữ nguyên `valid`/`test` để đối chiếu 1-1 với paper gốc |
| Missing values    | Kiểm tra file nhãn `.txt` rỗng (0 box)                                      | **`0`** file nhãn rỗng (mọi ảnh đều có ít nhất 1 `ball` hoặc `person`)                                                                                                                            | Không cần xử lý                                                                                                                                 |

Ghi chú quan trọng từ audit thực tế:

- **Không loại ảnh không có ball** (`4,295` ảnh — `21.71%`). Đây là mẫu âm hợp lệ giúp model giảm báo nhầm bóng.
- **Không loại box ball nhỏ.** Đó là đặc trưng khó cốt lõi của bài toán.
- **Nguyên nhân của 11 cặp trùng MD5 nội bộ (`10` train + `1` valid):** Toàn bộ 11 cặp đều là cặp frame live `<idx>.jpg` và frame replay `<idx>_0.jpg` (hoặc `_1.jpg`) trùng hệt nhau từng byte (ví dụ `...Napoli2-0Empoli_7.jpg` và `...Napoli2-0Empoli_7_0.jpg`). Phát hiện này giải thích chính xác lý do bản re-upload `chutso` trên Ultralytics Platform ít hơn đúng 10 ảnh train và 1 ảnh valid so với bản gốc Zenodo.
- **Số mẫu khuyến nghị loại ở Layer 6.4:** `10` bản sao trùng MD5 trong `train` (liệt kê tại `modeling/data/interim/exclude_list.txt`). Không đụng tới `valid` (`2,726`) và `test` (`2,692`) nhằm bảo toàn độ tương đương với benchmark Moutselos & Maglogiannis (2023).

### Nội dung kỹ thuật

- **Input:** `modeling/data/raw/SoccerNet_v3_H250/`, `modeling/configs/eda.yaml`.
- **Code:** `modeling/src/data/audit.py`, `modeling/scripts/run_eda.py`.
- **Output:** `modeling/data/interim/cleaning_log.csv`, `modeling/data/interim/problems.json`, `modeling/data/interim/exclude_list.txt` (10 dòng thuộc `train`; không sao chép 2.5 GB dữ liệu thô).

---

## 6.3 Exploratory Data Analysis (EDA)

### Nội dung báo cáo

#### 1. Tổng quan split, trận đấu, độ phân giải, giải đấu & Live vs Replay

![01. Split, Resolution, League & Frame Type](../experiments/eda/plots/01_split_resolution_league.png)

| Split    |       Số ảnh | Số trận (duy nhất) |      Tổng box |   Box `ball` |  Box `person` | Tỉ lệ `person:ball` | % ảnh có `ball` | % frame replay | Độ phân giải ảnh                                                                                    |
| -------- | -----------: | -----------------: | ------------: | -----------: | ------------: | ------------------: | --------------: | -------------: | --------------------------------------------------------------------------------------------------- |
| `train`  |     `14,368` |              `290` |     `210,539` |     `11,189` |     `199,350` |         `17.82 : 1` |        `77.82%` |       `39.76%` | `1280x720` (`9,845`), `1920x1080` (`4,280`), `854x480` (`143`), `1366x768` (`63`), `704x576` (`37`) |
| `valid`  |      `2,726` |               `55` |      `39,039` |      `2,205` |      `36,834` |         `16.71 : 1` |        `80.78%` |       `37.67%` | `1280x720` (`1,876`), `1920x1080` (`850`)                                                           |
| `test`   |      `2,692` |               `54` |      `40,112` |      `2,108` |      `38,004` |         `18.03 : 1` |        `78.31%` |       `37.70%` | `1280x720` (`1,714`), `1920x1080` (`978`)                                                           |
| **Tổng** | **`19,786`** |          **`399`** | **`289,690`** | **`15,502`** | **`274,188`** |     **`17.69 : 1`** |    **`78.29%`** |   **`39.19%`** | 98.77% là `720p` (`67.90%`) & `1080p` (`30.87%`)                                                    |

- **Xác minh 54 trận trên tập `test` (vs 55 trận trong SoccerNet-v3 gốc):** Đã kiểm tra trực tiếp prefix 4 trường đầu trên toàn bộ `2,692` tên file của `test/images/` → đúng **`54` mã trận duy nhất**, `0` tên file có cấu trúc bất thường (`len(tokens) ∉ {5, 6}` là `0`). Như vậy **không phải lỗi regex**, mà bản gốc `SoccerNet_v3_H250` tập `test` thực sự chỉ còn `54` trận (bộ lọc H250 loại hết frame của 1 trận; tương tự trên `train` có trận chỉ còn đúng `1` frame). Không có trận nào rò rỉ chéo split (`290 + 55 + 54 = 399`).
- **Lệch phân bố giải đấu (Domain Shift giữa các split — paper gốc không đo):**
  - Dù độ phân giải, chiều cao người và tỉ lệ ảnh có `ball` tương đồng giữa `train`/`valid`/`test`, cơ cấu **giải đấu lệch rõ rệt** vì split theo trận không phân tầng theo giải:

  | Giải đấu (`league`)            | `train` (trận / % ảnh) | `valid` (trận / % ảnh) |     `test` (trận / % ảnh) |
  | ------------------------------ | ---------------------: | ---------------------: | ------------------------: |
  | `england_epl`                  |        `68` (`23.89%`) |         `9` (`17.35%`) |           `10` (`17.94%`) |
  | `europe_uefa-champions-league` |        `71` (`23.88%`) |        `11` (`19.33%`) |           `12` (`22.99%`) |
  | `spain_laliga`                 |        `54` (`20.23%`) |        `12` (`24.80%`) |           `13` (`28.71%`) |
  | `italy_serie-a`                |        `45` (`15.72%`) |        `10` (`16.98%`) |           `10` (`16.72%`) |
  | `france_ligue-1`               |        `30` (`10.48%`) |         `6` (`11.78%`) | **`1` (`1.71%`, 46 ảnh)** |
  | `germany_bundesliga`           |         `22` (`5.80%`) |          `7` (`9.76%`) |            `8` (`11.92%`) |
  - **Hệ quả:** Kết quả tốt trên `valid` chưa tự động đảm bảo giữ nguyên trên `test` nếu model overfit vào màu sân/biển quảng cáo/góc máy đặc thù của một vài giải.

- **Xác minh phân tách `Live` vs `Replay` (~38–40% là replay):**
  - _Cách suy luận:_ Dựa theo quy ước đặt tên gốc của SoccerNet-v3 (trang 3 paper `2311.06892v1.pdf` mô tả liên kết giữa frame "live" và chuỗi replay): đuôi 1 chỉ số `_<idx>.jpg` (`12,031` ảnh) là **action/live frame**, đuôi 2 chỉ số `_<idx>_<k>.jpg` (`7,755` ảnh, `k = 0..7`) là **replay frame liên kết**.
  - _Bằng chứng xác minh trực tiếp:_ (i) Đối chiếu trực quan cặp `Chelsea1-1Burnley_0.jpg` (đồng hồ `04:31`, góc phát sóng trực tiếp) vs `_0_0.jpg` (đồng hồ `04:45` — 14 giây sau, phát lại cùng pha bóng từ góc khác); (ii) Phân bố định lượng tách biệt rõ: `ball` trên nhóm live có median `15.54 px` (`p95 = 29.54 px`), còn nhóm replay có median `19.63 px` (`p95 = 52.74 px`); **`235/241` (`97.5%`) bóng `> 60 px`** và **`97/101` (`96.0%`) ảnh `0 person`** đều nằm ở nhóm replay.
  - **Hệ quả về cỡ mẫu hiệu dụng:** Vì nhiều frame replay chụp lại **cùng một tình huống từ nhiều góc**, số pha bóng thực sự độc lập trong `train` ít hơn con số danh nghĩa `14,368`.

#### 2. Mất cân bằng class & mật độ đối tượng

![02. Class Imbalance & Object Density](../experiments/eda/plots/02_class_balance_counts.png)

- **Tỉ lệ `person : ball = 17.69 : 1` (`274,188` vs `15,502`) ít đáng lo về mặt số lượng:** `ball` có tới `15,502` instance (`11,189` trong `train`) là đủ lớn để detector hiện đại học tốt; **chưa cần oversample ngay**, chỉ cần theo dõi sát AP/Recall riêng của `ball` trên Validation.
- `78.29%` ảnh có ít nhất 1 `ball` (`15,491` ảnh), `21.71%` ảnh không có `ball` (`4,295` mẫu âm hợp lệ). Có `11` ảnh chứa `2` box `ball` (`8` train, `3` valid, `0` test).
- Phân bố `person` mỗi ảnh rất nhất quán giữa 3 split: median đều là **`14`** người/ảnh (p25–p75: `11–17`, p95: `21–22`, max `41` ở `train`).

#### 3. Kích thước bounding box theo độ phân giải & kiểm chứng bộ lọc H250

![03. Box Geometry by Resolution](../experiments/eda/plots/03_box_size_by_resolution.png)

| Đối tượng / Nhóm ảnh                    |    Số box | `sqrt(area)` p05 (px) | `sqrt(area)` Median (px) | `sqrt(area)` p95 (px) | `h_px` Median (px) | `h_norm` Median (% chiều cao ảnh) | `h_norm` Max (% H) |
| --------------------------------------- | --------: | --------------------: | -----------------------: | --------------------: | -----------------: | --------------------------------: | -----------------: |
| `ball` — **Tổng thể**                   |  `15,502` |                `9.33` |              **`16.76`** |               `39.17` |            `16.67` |                           `2.00%` |           `29.98%` |
| `ball` — `1280x720`                     |  `10,486` |                `8.89` |                  `14.89` |               `37.20` |            `14.71` |                           `2.04%` |           `29.98%` |
| `ball` — `1920x1080`                    |   `4,836` |               `12.72` |                  `20.96` |               `41.82` |            `20.99` |                           `1.94%` |           `18.52%` |
| `ball` — `<720p` (`854x480`, `704x576`) |     `125` |                `7.65` |                  `12.72` |               `40.09` |            `12.85` |                           `2.51%` |            `8.91%` |
| `person` — **Tổng thể**                 | `274,188` |               `31.45` |              **`58.18`** |              `113.21` |            `84.45` |                          `10.49%` |           `51.90%` |
| `person` — `1280x720`                   | `183,834` |               `29.99` |                  `51.63` |               `94.67` |            `75.32` |                          `10.46%` |           `34.72%` |
| `person` — `1920x1080`                  |  `87,419` |               `43.11` |                  `78.33` |              `126.08` |           `113.66` |                          `10.52%` |           `23.14%` |
| `person` — `<720p`                      |   `2,040` |               `23.71` |                  `37.84` |              `106.86` |            `57.43` |                          `11.36%` |       **`51.90%`** |

- **`person` thuộc nhóm dễ nhận diện:** chiều cao median đạt `75.3 px` ở `720p` và `113.7 px` ở `1080p` (`~10.5%` chiều cao ảnh), kích thước rất lớn và rõ ràng cho mọi detector phổ biến.
- **Kiểm chứng trực tiếp bộ lọc H250 theo chiều cao lớn nhất mỗi frame (`max_person_height_px` trong `image_tags.csv`):**
  _(Lưu ý: biểu đồ 03c vẽ mọi box `person`, còn bộ lọc H250 áp lên chiều cao lớn nhất mỗi frame — đã kiểm chứng riêng trên `image_tags.csv`)_:
  - `train` (`14,295` frame có người, `73` frame `0` người): median `119.58 px`, p95 `212.35 px`, p99 `240.93 px`, **`max = 249.98 px`**.
  - `valid` (`2,711` frame có người, `15` frame `0` người): median `123.02 px`, p95 `217.85 px`, p99 `241.74 px`, **`max = 249.74 px`**.
  - `test` (`2,679` frame có người, `13` frame `0` người): median `126.06 px`, p95 `212.79 px`, p99 `241.60 px`, **`max = 249.15 px`**.
- **3 hạn chế thực tế của bộ lọc cứng `H <= 250 px` được EDA chứng minh:**
  1. **Lệch tỷ lệ theo độ phân giải** (khớp Section IV của paper): trên ảnh `<720p`, `person` vẫn chiếm tới `51.9%` chiều cao ảnh (`p99 = 43.8%`), trên `720p` tối đa `34.7%`, còn `1080p` chỉ tối đa `23.1%`.
  2. **Lỗ hổng tập rỗng (`101` ảnh `0 person` — `0.51%` dataset):** `97/101` là frame replay và `96/101` có bóng cỡ `large` (tới `230×216 px` cận cảnh bóng sau lưới như `Chelsea5-1NewcastleUtd_1_1.jpg`) lọt qua bộ lọc H250 vì không có box `person` nào; chỉ `4/101` là frame live góc rộng lia nhanh theo bóng trên mặt cỏ trống (`ManchesterUnited2-0WestBrom_11.jpg`).
  3. **Lỗ hổng cầu thủ nằm ngang (`622` box `person` có `w/h >= 2.5`):** vì lọc chỉ xét `h <= 250` mà không xét `w`, các cảnh **replay cực cận của cầu thủ nằm sấp hoặc thủ môn bay ngang** vẫn lọt qua (xem mục 5 bên dưới).

#### 4. Mô phỏng suy giảm kích thước `ball` dưới Letterbox Resize (Trọng tâm cho Model Selection Layer 7.1)

![04. Ball Scale After Letterbox Resize](../experiments/eda/plots/04_ball_scale_after_resize.png)

| `imgsz` giả lập (Letterbox giữ tỉ lệ) | `ball` `sqrt(area)` Median (px) | `ball` `sqrt(area)` p10 (px) | `% ball < 4 px` (dưới P2 stride) | **`% ball < 8 px` (dưới P3 stride)** | `% ball < 12 px` | `% ball < 16 px` | `% min_side < 8 px` |
| ------------------------------------- | ------------------------------: | ---------------------------: | -------------------------------: | -----------------------------------: | ---------------: | ---------------: | ------------------: |
| **`640`**                             |                      **`7.31`** |                       `4.86` |                          `2.47%` |                         **`59.48%`** |         `86.43%` |         `93.89%` |        **`66.73%`** |
| **`960`**                             |                     **`10.96`** |                       `7.29` |                          `0.08%` |                         **`17.08%`** |         `59.48%` |         `81.13%` |            `23.89%` |
| **`1280`**                            |                     **`14.62`** |                       `9.71` |                      **`0.00%`** |                          **`2.47%`** |         `28.34%` |         `59.48%` |             `4.79%` |

- **Phát hiện then chốt:** Khó khăn cốt lõi của `ball` là **kích thước**, không phải số lượng.
  - **Lưu ý toán học khi đọc bảng / Biểu đồ 04:** ba ô đường chéo `(< 8 px ở 640)`, `(< 12 px ở 960)` và `(< 16 px ở 1280)` cùng bằng **`59.48%`** không phải ba phát hiện độc lập mà là hệ quả tỷ lệ tuyến tính của letterbox (`8/640 = 12/960 = 16/1280 = 1.25%` bề rộng ảnh).
  - **Con số quyết định kiến trúc** nằm ở việc so **cùng một cột ngưỡng stride cố định của backbone** — cụ thể là cột **`< 8 px` (stride P3 cố định của đa số detector chuẩn)** khi tăng `imgsz`: từ **`59.48%`** ở `640` (`66.73%` theo cạnh nhỏ nhất) giảm mạnh xuống **`17.08%`** ở `960`, và chỉ còn **`2.47%`** ở `1280` (`0.00% < 4 px`). Điều này lý giải trực tiếp bước nhảy Ball COCO mAP (`0.1207 → 0.2362`) và Ball Recall (`0.410 → 0.707`) khi paper nâng `imgsz` từ `640` lên `1200`. Vì vậy **`imgsz` là thí nghiệm ưu tiên số 1**, và **head `P2` (stride 4)** rất đáng cân nhắc ở Layer 7.1.

#### 5. Vị trí không gian, Chồng lấn `ball`–`person` & Kiểm tra nhãn Outliers

![05. Spatial Distribution Heatmaps](../experiments/eda/plots/05_spatial_heatmaps.png)

![06. Ball-Person Overlap & Aspect Ratio](../experiments/eda/plots/06_occlusion_and_outliers.png)

- **Vị trí không gian (Biểu đồ 05):**
  - Cả `ball` và `person` đều tập trung mạnh ở vùng giữa khung hình (`ball` p25–p75: `x ∈ [0.36, 0.63], y ∈ [0.40, 0.61]`; p05–p95: `x ∈ [0.19, 0.80], y ∈ [0.27, 0.78]`).
  - Rìa khung hình có rất ít mẫu: chỉ **`0.70%`** bóng nằm trong dải `5%` sát mép (`person`: `6.56%`). Do đó độ tin cậy của Recall bóng ở vùng rìa sẽ thấp hơn → **nên tách thêm nhóm vị trí (giữa vs rìa) khi làm Error Analysis trên Validation**.
- **Chồng lấn `ball`–`person` rất cao (Biểu đồ 06a):**
  - _Phân rã 4 nhóm rời nhau trên Biểu đồ 06a (tổng đúng `100.0%` trên `15,502` quả bóng):_
    - Cô lập (`IoA = 0`): **`52.68%`** (`8,167`).
    - Chạm nhẹ (`0 < IoA < 0.5`): **`16.02%`** (`2,483`).
    - Chồng lấn nặng (`0.5 <= IoA < 0.95`): **`15.37%`** (`2,382`).
    - Nằm gần trọn trong box `person` (`IoA >= 0.95`): **`15.93%`** (`2,470`).
  - _Cách đọc lũy kế (tập lồng nhau, không cộng trực tiếp với nhau):_ tổng bóng chạm người **`IoA > 0` = `47.32%`** (`7,335`, gồm 3 nhóm sau); trong đó bị che từ một nửa trở lên **`IoA >= 0.5` = `31.30%`** (`4,852`, gồm 2 nhóm cuối); và nằm gần như trọn vẹn bên trong box `person` **`IoA >= 0.95` = `15.93%`** (`2,470`).
  - **Hệ quả trực tiếp:** Tuyệt đối **không bật `agnostic_nms=True`** (NMS không phân biệt class sẽ xóa box `ball` nằm trong box `person`), và **tách riêng 2 nhóm "ball cô lập" vs "ball dính người"** trong Error Analysis trên Validation.
- **Kiểm tra trực quan các nhóm nhãn ngoại lệ & 40 ảnh mẫu (`train`/`valid`, không nhìn vào `test`):**
  - **Nhóm `person` có `w/h >= 2.5` (`622` box: `471` train, `71` valid, `80` test — Biểu đồ 06c hiển thị toàn miền không clip trên trục Y log, đuôi trải dài tới `max = 6.82`):** Kiểm tra trực quan các ca lớn nhất (`Elche0-2RealMadrid_12_0` rộng `953×216 px`, `ar = 4.4` và `BayernMunich5-1Arsenal_5_1` rộng `871×186 px`, `ar = 4.7`) cho thấy đây **không phải nhãn lỗi**, mà là **cảnh replay cực cận của cầu thủ nằm sấp / thủ môn bay người ngang** (box ôm đúng cơ thể người theo chiều ngang, lọt bộ lọc H250 vì `h <= 250 px`).
  - **Nhóm `0 person` (`101` ảnh: `73` train, `15` valid, `13` test):** Kiểm tra trực quan cho thấy **nhãn đúng**, gồm 2 dạng: (a) `97/101` là cảnh replay cận cảnh chỉ có quả bóng (vd `Chelsea5-1NewcastleUtd_1_1.jpg` bóng `230×216 px` sau lưới, không có người trong khung) lọt bộ lọc H250 do tập `person` rỗng; (b) `4/101` là frame live camera lia nhanh theo đường chuyền dài trên sân trống (`ManchesterUnited2-0WestBrom_11.jpg`, bóng `28×18 px`).
  - **40 ảnh mẫu phân tầng (`modeling/experiments/eda/samples/`, kèm ô phóng to 4× vùng `ball`):** Nhãn `ball` bám rất khít ngay cả ở ca siêu nhỏ (`4.5×6.4 px` ở góc phạt góc và `6.2×6.0 px` sát biển LED). Lưu ý 2 nguồn nhiễu thực tế cần theo dõi ở Error Analysis: bóng siêu nhỏ sát biển quảng cáo LED trắng dễ lẫn với chữ/logo nền; khán giả và nhân viên an ninh sau biển quảng cáo không gán nhãn `person`, còn HLV trong khu kỹ thuật đôi khi được gán nhãn.

#### 6. Hàm ý kỹ thuật cho Layer 6.4 (Preprocessing) & Layer 7.1 (Model Selection — chưa chốt model)

- **Cho Layer 6.4 (Data Preprocessing):**
  - Giữ nguyên split gốc theo trận (0 leakage trận, 0 trùng chéo split); chỉ áp dụng `exclude_list.txt` loại `10` bản sao trùng MD5 trên `train`, giữ nguyên `valid` (`2,726`) và `test` (`2,692`).
  - Với augmentation cho `train`: tránh scale-down mạnh, CutOut/Random Erasing lớn hoặc Mosaic làm co nhỏ bóng vốn đã mảnh; giữ quy tắc chỉ xóa box khi quá 50% diện tích ra ngoài khung.
- **Cho Layer 7.1 (Model Selection trên Google Colab — chưa chốt model):**
  - **Thí nghiệm ưu tiên số 1 là độ phân giải `imgsz` (`640` chỉ làm mốc baseline; ưu tiên `960`–`1280`) và kiến trúc hỗ trợ vật nhỏ** (như **head `P2` stride 4**, nhóm detector hiện đại YOLO / RT-DETR / RF-DETR, hoặc tiling/SAHI khi inference).
  - **Chưa cần oversample `ball`** dù tỉ lệ `17.7:1` (`15.5k` instance đủ lớn); tập trung đo riêng AP/Recall của `ball` và `person`.
  - **Bắt buộc Class-Aware NMS** (không dùng `agnostic_nms`) vì `47.3%` bóng chồng lấn với `person`.
  - **Chuẩn hóa Slice Error Analysis trên Validation** bằng `modeling/experiments/eda/image_tags.csv` theo đủ 5 lát cắt: (1) kích thước bóng `tiny/small/medium/large`, (2) `ball` cô lập vs `ball` dính người, (3) `Live` vs `Replay`, (4) vị trí giữa vs rìa khung hình, và (5) giải đấu / độ phân giải (`720p` vs `1080p`).

### Nội dung kỹ thuật

- **Input:** `modeling/data/raw/SoccerNet_v3_H250/`, `modeling/configs/eda.yaml`.
- **Code:** `modeling/src/utils/paths.py`, `modeling/src/data/{audit.py, eda.py, visualize.py}`, `modeling/scripts/run_eda.py`.
- **Output (tracked trên Git cho Local ↔ Colab):**
  - `modeling/experiments/eda/summary.json`
  - `modeling/experiments/eda/match_splits.csv`
  - `modeling/experiments/eda/image_tags.csv` (`19,786` dòng — tái sử dụng cho Slice Error Analysis trên Validation)
  - 6 biểu đồ phân tích tại `modeling/experiments/eda/plots/` (`01_split_resolution_league.png` → `06_occlusion_and_outliers.png`)
- **Output (local only, đã ignore trên Git):**
  - `modeling/experiments/eda/box_stats.csv` (`289,690` dòng)
  - `modeling/experiments/eda/samples/` (`40` ảnh mẫu có bbox + ô phóng to 4× vùng `ball` và `samples_index.csv`)

---

## 6.4 Data Preprocessing

### Nội dung báo cáo

- **Chia tập & làm sạch trùng lặp (đã thực thi):** giữ nguyên split gốc theo trận (`0` rò rỉ trận, `0` ảnh trùng chéo split). Script `modeling/scripts/prepare_data.py` áp dụng danh sách chuẩn `modeling/configs/exclude_train_md5_dups.txt` (tracked trên Git để Local và Colab tái lập 100% giống nhau) để loại đúng `10` bản sao trùng MD5 trên `train`, tạo cây thư mục `modeling/data/processed/SoccerNet_v3_H250/` gồm **`14,358` train / `2,726` valid / `2,692` test** (`19,776` ảnh).
- **Cơ chế zero-copy bảo vệ `data/raw/` bất biến:** sử dụng **NTFS hardlink** trên Windows (`0` byte dung lượng đĩa thừa) và **POSIX symlink** trên Linux/Colab. Vì Ultralytics ghi `labels.cache` cạnh thư mục `labels/`, việc tách `data/processed/` đảm bảo `data/raw/SoccerNet_v3_H250/` không bị thay đổi hay ghi thêm bất kỳ file nào.
- **Resize / letterbox & Normalize:** do Ultralytics xử lý on-the-fly (`[0, 255] → [0, 1]`, chia `255.0`, **không** chuẩn hóa theo mean/std của ImageNet hay tự tính mean/std trên dataset vì checkpoint COCO của YOLO26 được train trên đầu vào `[0, 1]`). Kích thước đầu vào `imgsz` (`640` vs `1280`) là biến thí nghiệm chính ở Layer 7.1.
- **Augmentation:** chỉ áp dụng cho `train`, tắt hoàn toàn ở `valid`/`test`. E1–E4 giữ mặc định YOLO26 (`mosaic=1.0`, `close_mosaic=10`, `scale=0.5`, `fliplr=0.5`, `erasing=0.0`); E5 thử giảm co nhỏ bóng (`scale=0.25`, `mosaic=0.5`, `close_mosaic=20`).
- **Class mapping:** dữ liệu đã chuẩn hóa 2 class (`0: ball`, `1: person`). Riêng Baseline **E0** (COCO zero-shot) ánh xạ tường minh `32 (sports ball) → 0` và `0 (person) → 1`.
- **File cấu hình dataset:** `modeling/configs/data.yaml` (đường dẫn relative POSIX `data/processed/SoccerNet_v3_H250`, được `write_runtime_data_yaml()` phân giải sang đường dẫn tuyệt đối theo máy hiện tại khi train/eval trên Local hoặc Colab).

### Nội dung kỹ thuật

- **Input:** `modeling/data/raw/SoccerNet_v3_H250/`, `modeling/configs/exclude_train_md5_dups.txt`.
- **Code:** `modeling/src/data/prepare.py`, `modeling/scripts/prepare_data.py`.
- **Output:** `modeling/data/processed/SoccerNet_v3_H250/{train,valid,test}/{images,labels}/` + `prepare_manifest.json` (local/Colab, ignored Git) và `modeling/configs/data.yaml` (tracked Git).

---

## 7. Model Engineering Layer

> Quy ước: mọi thông số kiến trúc/loss/optimizer/fitness dưới đây đã được **kiểm chứng trực tiếp trong mã nguồn `ultralytics 8.4.215`** (PyTorch `2.15.0+cu132`, CUDA `13.2`) và đo thực nghiệm trên **RTX 4060 Laptop GPU (8 GB VRAM)**. Toàn bộ số metric chỉ ghi sau khi chạy thật.

### 7.1 Model Selection

**Đánh giá mức phù hợp của pretrained với dataset (dựa trên EDA 6.3):**

| Câu hỏi                     | Kết luận                                                                                                                                                                          | Căn cứ            |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------- |
| Pretrained COCO có phù hợp? | Có. COCO có sẵn `person` (class 0) và `sports ball` (class 32). Khi fine-tune, Ultralytics 8.4.215 (`cls_remap=True`) tự ánh xạ sẵn nhánh `person` (`1/2 cls head rows`)         | Class mapping 6.4 |
| Có gap scale không?         | **Có, rất mạnh ở `ball`.** Ball median `16.8 px`; ở `imgsz=640` có `59.48%` ball `< 8 px` (nhỏ hơn stride P3). Person lớn hơn nhiều (cao median `10.5%` chiều cao ảnh) nên gap nhỏ | EDA 6.3 mục 3, 4  |
| Có gap domain không?        | Có. Dữ liệu là bóng đá truyền hình long-shot 2014–2017, thiên về pha hành động, `39.2%` replay, nhiều bóng bị motion blur và dính cầu thủ (`47.3%`). COCO không đặc thù như vậy   | 6.1.2, Eval E0    |
| Có data leakage không?      | Giữa các split thì không (`0` trận rò rỉ, `0` ảnh trùng chéo split). Trong train còn frame replay cùng một pha nên mẫu độc lập ít hơn `14,358`, nhưng không gây leakage sang valid/test | Audit 6.2         |

**Baseline (E0) và kết quả đã đo thực tế (`valid`, `2,726` ảnh):** `yolo26n.pt` (COCO zero-shot, remap `32 → 0, 0 → 1`), `imgsz=640`, `batch=1`, FP16 (`quantize=16`), `agnostic_nms=False`:

- **`person`:** `AP@0.5 = 0.8607`, `AP11 = 0.8373`, `AP@0.5:0.95 = 0.5644` (`P = 0.9346`, `R = 0.7769` tại `conf=0.25`).
- **`ball`:** `AP@0.5 = 0.1843`, `AP11 = 0.2159`, `AP@0.5:0.95 = 0.0816`; Center-Distance `r=5px` đạt `Recall = 0.2308`, `Precision = 0.4825`, `F1 = 0.3123` tại `conf_ball* = 0.20`, báo nhầm trên `524` ảnh `0-ball` là `0.1927 FP/img` (`83.21%` ảnh sạch).
- **Lát cắt tệ nhất của E0 (xác nhận trực tiếp dự báo EDA):** bóng chồng lấn nặng với người (`heavy_or_inside_person`, `N=720`) chỉ đạt `Recall = 3.19%` (`AP@0.5 = 0.0219`) so với `40.16%` ở bóng cô lập; ảnh `1920x1080` tụt còn `AP@0.5 = 0.1454` (vs `0.2044` ở `720p`); `live` tụt còn `0.1417` (vs `0.2545` ở `replay`).
- **Tốc độ suy luận (RTX 4060 Laptop, `batch=1`, FP16):** `13.81 ms` inference / `22.66 ms` tổng (`p95 = 26.50 ms`).
- Chi tiết đầy đủ bảng quét ngưỡng, 7 trục lát cắt và Error Gallery xem tại [`pipelines/evaluation.md`](pipelines/evaluation.md).

**Backbone & Kiến trúc đã xác minh (`ultralytics 8.4.215`):**

- `yolo26n` (`26/yolo26.yaml`, `nc=2`): `2,504,580` tham số (`5.9 GFLOPs` train; fused `2,389,978` params, `5.4 GFLOPs`), **NMS-free end-to-end (`end2end=True`)**, `reg_max=1` (bỏ DFL), đầu ra 3 tầng `P3/P4/P5` (stride `8/16/32`).
- `yolo26n-p2` (`26/yolo26-p2.yaml`): `2,662,400` tham số (`9.5 GFLOPs`), thêm nhánh `P2` (stride `4`, 4 tầng `P2/P3/P4/P5`). Không dùng freeze backbone; giải quyết gap scale bằng nâng `imgsz` (`E2`) và thêm `P2` (`E3`).

**Loss (đã kiểm chứng mã nguồn `ultralytics 8.4.215`)**

|       |                                                                                                                                                                                                                                          |
| ----- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| What  | `E2EDetectLoss = one2many(topk=10) + one2one(topk=1)`, mỗi nhánh gồm `box_loss` (CIoU, `box=7.5`) + `cls_loss` (BCE, `cls=0.5`) + `l1_loss` (thay DFL do `reg_max=1`). **STAL** trong `TaskAlignedAssigner.select_candidates_in_gts`: tự mở rộng cạnh GT nhỏ hơn `stride_val = self.stride[1]` (`16 px` trên P3/P4/P5; `8 px` trên P2/P3/P4/P5) khi gán ứng viên dương |
| Why   | Không tự viết loss. Loss đi liền kiến trúc NMS-free và trọng số pretrained. STAL nới vùng gán nhãn cho box nhỏ, khớp trực tiếp với phân phối bóng nhỏ của `SoccerNet_v3_H250`                                                           |
| Which | Tích hợp sẵn trong `ultralytics 8.4.215` (`ultralytics/utils/loss.py`, `ultralytics/utils/tal.py`)                                                                                                                                      |

**Optimizer (đã kiểm chứng mã nguồn `ultralytics 8.4.215`)**

|       |                                                                                                                                                                                                                   |
| ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| What  | `optimizer=auto` chọn `MuSGD(lr=0.01, momentum=0.9)` khi `iterations > 10,000`, ngược lại chọn `AdamW(lr=0.001667, momentum=0.9)`. `MuSGD` kết hợp cập nhật Muon cho ma trận 2D và SGD cho các tham số còn lại  |
| Why   | `MuSGD` là optimizer gốc dùng huấn luyện YOLO26; fine-tune bằng `MuSGD` giữ độ ổn định và công bằng tuyệt đối giữa mọi run bất kể số iteration                                                                     |
| Which | **Đặt tường minh `optimizer: MuSGD, lr0: 0.01, momentum: 0.9, weight_decay: 0.0005`** trong mọi file `configs/train_e*.yaml` (không phụ thuộc `auto`)                                                            |

**Scheduler & Hyperparameters mặc định (đã kiểm chứng `DEFAULT_CFG` + `args.yaml` trên `ultralytics 8.4.215`)**

|       |                                                                                                                                                                                                                   |
| ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| What  | Warmup `warmup_epochs=3.0` (`warmup_momentum=0.8`, `warmup_bias_lr=0.1`), sau đó giảm tuyến tính từ `lr0=0.01` xuống `lr0 × lrf` (`lrf=0.01`, tức `1e-4`), `cos_lr=False`. `erasing=0.4` mặc định chỉ chạy ở tác vụ classification, vẫn đặt tường minh `erasing=0.0` cho rõ ràng |
| Why   | Giữ ổn định scheduler mặc định trong E1–E5 để mỗi thí nghiệm chỉ khác đúng 1 yếu tố; chỉ cân nhắc `cos_lr=True` sau khi đọc đường cong hội tụ thực tế                                                            |
| Which | Khóa cứng trong `modeling/configs/train_e1_*.yaml` → `train_e5_*.yaml` và lưu snapshot đầy đủ tại `experiments/runs/<run_name>/monitor/resolved_config.yaml`                                                     |

- **Input:** `modeling/data/processed/SoccerNet_v3_H250/`, `modeling/configs/data.yaml`, `modeling/configs/hardware/{local_rtx4060,colab}.yaml`.
- **Output:** `modeling/configs/{eval_e0_baseline,train_e1..e5}.yaml`, `modeling/src/training/{runner,callbacks}.py`, `modeling/src/evaluation/{metrics,error_analysis}.py`.

---

### 7.1.2 Experiments Management

**Nguyên tắc:** chạy lặp có điều kiện, không chạy full cả loạt. Mỗi vòng: chạy → chấm trên Validation (`evaluate.py --compare-run`) → phân tích lát cắt lỗi (`slice_metrics.csv` + `error_gallery/`) → chọn run tiếp theo theo đúng loại lỗi. Mỗi run chỉ đổi **một** yếu tố; cố định `seed=42`, `nbs=64`, `optimizer=MuSGD`, cùng split và cùng mã đánh giá.

**Danh sách cấu hình ứng viên** (chi tiết cấu hình & trạng thái xem [`pipelines/experiment.md`](pipelines/experiment.md)):

| Run | Config | Model | `imgsz` | Yếu tố đổi | Câu hỏi trả lời |
| :--- | :--- | :--- |---:| :--- | :--- |
| **E0** | `eval_e0_baseline.yaml` | `yolo26n.pt` (COCO, remap) | 640 | Baseline zero-shot (**Đã hoàn thành**) | COCO sẵn làm được bao nhiêu? (`Ball AP@0.5 = 0.1843`) |
| **E1** | `train_e1_yolo26n_640.yaml` | `yolo26n` fine-tune | 640 | Fine-tune trên `SoccerNet_v3_H250` | Domain fine-tune giúp bao nhiêu? |
| **E2** | `train_e2_yolo26n_1280.yaml` | `yolo26n` fine-tune | 1280 | Độ phân giải `640 → 1280` | Tăng `imgsz` cứu được bao nhiêu ball nhỏ/1080p? |
| **E3** | `train_e3_yolo26n_p2_1280.yaml` | `yolo26n-p2` fine-tune | 1280 | Thêm head `P2` (stride 4) | Head P2 cộng thêm gì so với E2 ở lát cắt `tiny`/`small`? |
| **E4** | `train_e4_yolo26s_1280.yaml` | `yolo26s` fine-tune | 1280 | Model lớn hơn (`n → s`) | Dung lượng model có cải thiện ball dính người / motion blur? |
| **E5** | `train_e5_aug_1280.yaml` | Best model + `scale=0.25, mosaic=0.5, close_mosaic=20` | 1280 | Giảm co nhỏ bóng khi augment | Augmentation nhẹ hơn có giảm sót bóng nhỏ & dính người? |

**Quy trình lặp & Bảo đảm công bằng (đã kiểm chứng thực tế):**

- **Batch size & Gradient Accumulation (`nbs=64`):** đã xác minh Ultralytics tự tính `accumulate = max(round(nbs / batch), 1)`. Vì vậy mọi run Local (`batch=32` ở `640`, `batch=8` ở `1280` cho `yolo26n`, `batch=4` ở `1280` cho `yolo26n-p2`/`yolo26s`) và Colab đều giữ chung effective batch size `64`; không dùng `batch=-1`.
- **Transfer cho E3 (`yolo26n-p2`):** đã kiểm chứng trực tiếp `YOLO("yolo26n-p2.yaml").load("yolo26n.pt")` khớp chính xác **`360 / 902` tensors = 100% Backbone (`240/240` lớp `0..10`) + nhánh top-down FPN (`11..16`)** (các lớp `17+` dịch chỉ số do chèn P2). Runner tự in và lưu thống kê transfer vào `monitor/run_env.json`.
- **Early stopping & Epochs:** đặt thống nhất `epochs=80`, `patience=20` cho E1–E5 (vừa đủ dư địa hội tụ vượt mốc epoch 56 của paper, nhất là cho `E2 1280` và `E3 P2`, tránh dừng quá sớm do val ball chỉ có `2,205` box dễ dao động theo từng epoch).
- **Chế độ `--preflight` và `--pilot`:** hỗ trợ sẵn trên `modeling/scripts/train.py` (`--preflight` chạy 1 epoch `fraction=0.1` để đo VRAM + ước lượng thời gian tách riêng train/val; `--pilot` chạy 20 epoch `fraction=0.25` để sàng lọc E3/E4/E5 trước khi chạy full).

**Chiến lược Checkpoint ưu tiên Quả Banh (đã kiểm chứng thực tế):**

- **Kiểm chứng mã nguồn `Metric.fitness()` (`ultralytics 8.4.215`):** `w = [0.0, 0.0, 0.0, 1.0]` — chỉ dùng **100% `mAP@0.5:0.95`** trung bình đều hai class `[ball, person]` (trọng số `0` cho `AP@0.5`, `Precision`, `Recall`). Ngay trong smoke test `E1`, ở Epoch 2 `person AP@0.5:0.95` tăng đã kéo `best.pt` mặc định ghi đè lên Epoch 2 dù `ball AP` giảm.
- **Giải pháp 3 lớp đã triển khai và kiểm chứng:**
  1. **Callback `BallCheckpointCallback` (`modeling/src/training/callbacks.py`):** gắn tại `on_fit_epoch_end` (chạy ngay sau `save_model()`), lưu **`weights/best_ball.pt`** theo điểm ưu tiên bóng `0.50*ball_AP50 + 0.30*ball_AP50_95 + 0.20*ball_Recall` kèm ngưỡng bảo vệ `person_AP50 >= 0.80` từ epoch 5, đồng thời ghi log từng epoch ra `monitor/ball_metrics.csv` và tự `strip_optimizer` khi kết thúc run.
  2. **Lưu định kỳ `save_period=5`:** giữ thêm `epoch5.pt, epoch10.pt, ...`, `best.pt`, và `last.pt` (hỗ trợ `--resume`).
  3. **Xếp hạng đa ứng viên (`evaluate.py --compare-run <run_name>`):** chấm tất cả checkpoint của run trên cùng Validation theo thứ tự ưu tiên: `(1) Ball Center Recall r=5px & Ball AP@0.5 (kèm 0-ball FP/img) → (2) Ball AP@0.5:0.95 → (3) Person AP@0.5 không tụt`. Tuyệt đối không dùng Test để chọn checkpoint hay ngưỡng `conf_ball*`.

**Đánh giá trên Validation (`modeling/scripts/evaluate.py`):**

- Báo cáo riêng từng class (`AP@0.5`, `AP11`, `AP@0.5:0.95`, `P`, `R`, `F1`), tách riêng ngưỡng `conf_ball*` (quét trên Validation) và `conf_person=0.25`, Center-Distance `r=5px` & `r=10px`, tỉ lệ báo nhầm trên `524` ảnh `0-ball` (`fp_per_zero_ball_img`), giữ cứng `agnostic_nms=False`.
- Slice Error Analysis tự động ghép `modeling/experiments/eda/image_tags.csv` theo 7 trục (kích thước bóng, chồng lấn người, live/replay, giữa/rìa, độ phân giải, mật độ người, giải đấu), luôn ghi `N` và gắn cờ `reliable_n=False` khi `N < 20`, kèm xuất Error Gallery (top-20 FN và top-20 FP thực thụ kèm ô phóng to 4×).
- **Khóa chống rò rỉ Test:** `evaluate.py` từ chối `--split test` trừ khi truyền tường minh `--confirm-final-test-once`.

---

### 7.2 Training (Hỗ trợ song song Local RTX 4060 8 GB & Google Colab)

> **Phân vai thực thi:** Full fine-tuning (`E1`, `E2`) do **kỹ sư trực tiếp khởi chạy** trên Local Laptop RTX 4060 8 GB ở chế độ thuần Terminal (và tương thích 100% với Google Colab qua `--profile colab`).

- **Kiến trúc chống crash Windows (`WindowsSafeDetectionTrainer`):** `DetectionTrainer.get_dataloader()` gốc nhân đôi `workers * 2` cho validation, dễ gây `WinError 1455` trên Windows 16 GB RAM. `WindowsSafeDetectionTrainer` trong `modeling/src/training/runner.py` giữ đủ **`workers=4`** cho train (nhanh gấp 3×) nhưng ép **`workers=0`** cho validation & `final_eval`, kèm 3-tier Adaptive RAM Guard (tự hạ `4 → 2 → 0` nếu RAM trống `< 6 GB` / `< 3.5 GB`).
- **Kết quả vận hành Training thực tế trên RTX 4060 Laptop 8 GB (`amp=True`, `nbs=64`, `optimizer=MuSGD`, `lr0=0.01`, `seed=42`):**
  - **E1 (`e1_yolo26n_640` — `imgsz=640, batch=32`):** Chạy trọn **`80 / 80` epochs** trong **`3.46 giờ`** (`12,447.3 s`, trung bình `154.7 s/ep`), Peak VRAM Reserved **`5.30 / 8.00 GB`** (dư `2.70 GB`, `0` crash / `0` OOM). Đỉnh `best_ball.pt` tại Epoch 63 (`ball_score = 0.4004`), `best.pt` tại Epoch 68 (`fitness = 0.4691`).
  - **E2 (`e2_yolo26n_1280` — `imgsz=1280, batch=8`):** Chạy sạch **`28 / 80` epochs** trong **`4.37 giờ`** (`15,735.5 s`, trung bình `562.0 s/ep`), Peak VRAM Reserved **`6.03 / 8.00 GB`** (dư `1.97 GB`, `0` crash / `0` OOM). Do giới hạn thời gian báo cáo (52 epoch còn lại ước ~8.1 giờ), kỹ sư dừng sạch sau Epoch 28; `best_ball.pt == best.pt == last.pt` cùng đạt đỉnh mới tại **Epoch 28** (`ball_score = 0.5357`, `fitness = 0.5285`), giữ nguyên `last.pt` chưa strip để tiếp tục `--resume` từ Epoch 29 sau báo cáo.
  - **E3 (`yolo26n-p2`, `1280, batch=4`) & E4 (`yolo26s`, `1280, batch=4`):** Đã qua GPU Smoke Test / VRAM probe (`5.04 GB` & `5.71 GB`, transfer `360/902` = `240/240` backbone cho E3), để sẵn cho vòng cải tiến sau báo cáo.
- **Input:** `modeling/configs/train_e*.yaml` + `modeling/configs/hardware/{local_rtx4060,colab}.yaml` + `modeling/data/processed/SoccerNet_v3_H250/`.
- **Output:** `modeling/experiments/runs/{e1_yolo26n_640, e2_yolo26n_1280}/{monitor/, val_eval/, weights/}`.

---

### 7.3 Training Monitoring

![01. Training Dynamics E1 vs E2](../experiments/comparison/plots/01_training_curves_e1_vs_e2.png)

- **Artifacts theo dõi (`monitor/`):** cả E1 và E2 đều lưu đầy đủ `ball_metrics.csv`, `results.csv`, `results.png`, `args.yaml`, `resolved_config.yaml`, `run_env.json` (với E2 dừng sớm ở Ep 28, bảng điều khiển `monitor/results.png` và `run_env.json` đã được đồng bộ đầy đủ từ log 28 epoch gốc mà không ảnh hưởng `last.pt`).
- **Phân tích xu hướng hội tụ đo thực tế:**
  - **Xác nhận trực tiếp dự báo EDA ở ngay Epoch 1:** E2 (`1280`) ngay ở **Epoch 1** đã đạt `Ball AP@0.5 = 0.4804` (`AP@0.5:0.95 = 0.2085`) — **ngang bằng toàn bộ E1 (`640`) sau khi chạy hết 80 epoch** (`0.4821` / `0.2141`).
  - **Không có dấu hiệu overfitting ở cả hai run:** E1 có `val/box_loss` giảm về `1.021` và đi ngang ổn định từ Ep 60–80 (chạm trần vật lý của độ phân giải 640); E2 có `val/box_loss` giảm đều `1.032 → 0.946` và `val/cls_loss` giảm `0.488 → 0.396` suốt Ep 1–28, đường cong `Ball AP@0.5` vẫn đang đi lên ở Ep 28 (`0.6403`).
  - **Xác minh thực nghiệm lợi ích của `BallCheckpointCallback` (`best_ball.pt`):** Trong giai đoạn Ep 24–27 của E2, `person AP@0.5:0.95` nhích lên làm `best.pt` mặc định bị ghi đè ở Ep 26 dù `ball AP@0.5` tụt (`0.6331 → 0.6255`), trong khi `best_ball.pt` vẫn bảo toàn đỉnh bóng Ep 24 cho tới khi cả hai cùng vượt đỉnh mới tại Ep 28.

---

### 7.4 Training Loop & Experiments Management (Phân tích vòng lặp thí nghiệm `E0 → E1 → E2`)

Toàn bộ quá trình huấn luyện không chạy mù quáng cả loạt cấu hình mà vận hành theo **vòng lặp có kiểm soát (Controlled Iterative Training Loop)**: mỗi vòng chỉ thay đổi **đúng 1 biến**, đo thống nhất trên Validation (`2,726` ảnh), phân tích nút thắt lỗi bằng biểu đồ và lát cắt `image_tags.csv`, rồi mới ra quyết định **Dừng / Tiếp**.

```mermaid
flowchart LR
    E0["Vòng 0: E0 Baseline\nyolo26n COCO @ 640\nBall AP@0.5 = 0.1843\nCenter R@5px = 23.1%"] -->|"Chưa đạt\n(domain gap + motion blur + dính người 3.2%)"| E1["Vòng 1: E1 Fine-Tune\nyolo26n @ 640 (80/80 ep)\nBall AP@0.5 = 0.4816\nCenter R@5px = 57.1%"]
    E1 -->|"Chưa đủ để dừng\n(bão hòa từ Ep 60, trần Recall ~65%,\n1080p 51.4%, dính người 29.2%)"| E2["Vòng 2: E2 High-Res\nyolo26n @ 1280 (Ep 28/80)\nBall AP@0.5 = 0.6381\nCenter R@5px = 74.0%"]
    E2 -->|"Ngoại lệ thời gian (còn ~8.1h)\nNHƯNG đã vượt xa E0, E1 &\nPaper YOLOv8n @ 1200"| STOP["Chốt dừng Fine-Tune đợt báo cáo\n(giữ last.pt để --resume sau)\n→ Chấm Test 1 lần: Ball AP11 = 0.6301\nCenter R@5px = 74.67% → PASS"]
    STOP -.->|"Mở rộng sau báo cáo"| NEXT["Resume E2 (Ep 29→80)\n→ E5 (Aug) / E3 (P2)"]
```

---

#### Vòng 0 — Baseline E0 (`yolo26n.pt` COCO Zero-Shot @ `imgsz=640`)

| Khía cạnh | Nội dung áp dụng cho E0 |
| :--- | :--- |
| **What** | Đánh giá trực tiếp (inference-only, không train) trọng số pretrained COCO `yolo26n.pt` (`2.39M` fused params) ở `imgsz=640` có ánh xạ tường minh `COCO 32 (sports ball) → 0 (ball)` và `COCO 0 (person) → 1 (person)`. |
| **Why** | Cần mốc tham chiếu thấp nhất để định lượng chính xác lợi ích ròng của domain fine-tuning và lộ rõ điểm yếu thực sự của detector tổng quát trên dữ liệu bóng đá long-shot. |
| **When** | Thực thi bắt buộc trước mọi vòng training, ngay sau khi hoàn tất Layer 6.4 (`data/processed/`) và pass Smoke Test. |
| **Which** | `ultralytics 8.4.215`, `modeling/configs/eval_e0_baseline.yaml`, `modeling/scripts/evaluate.py`, `modeling/src/evaluation/{metrics,error_analysis}.py`. |
| **How** | Chạy `python modeling/scripts/evaluate.py --config configs/eval_e0_baseline.yaml --split valid` trên đủ `2,726` ảnh `valid` (`batch=1`, FP16 `quantize=16`, `agnostic_nms=False`). |

- **Kết quả & Quyết định sau Vòng 0:** `Person AP@0.5 = 0.8607` đạt nền tốt, nhưng **`Ball AP@0.5 = 0.1843`**, `AP11 = 0.2159`, `Center r=5px Recall = 23.08%`; riêng lát cắt `heavy_or_inside_person` sập xuống **`3.19%`**, `1920x1080` tụt còn `AP@0.5 = 0.1454`. → **Kết luận: Chưa đạt — chuyển sang Vòng 1 (E1) để đo tác động riêng của Domain Fine-Tuning ở cùng `imgsz=640`.**

---

#### Vòng 1 — E1 (`yolo26n` Fine-Tune @ `imgsz=640`, trọn `80 / 80` epochs)

| Khía cạnh | Nội dung áp dụng cho E1 |
| :--- | :--- |
| **What** | Full fine-tuning toàn mạng `yolo26n.pt` (không freeze backbone, NMS-free `end2end=True`, `reg_max=1`, STAL + `E2EDetectLoss`) trên `14,358` ảnh train sạch ở `imgsz=640`, `epochs=80`, `batch=32`, `nbs=64` (accumulate 2×), `optimizer=MuSGD(lr0=0.01, momentum=0.9)`, `lrf=0.01`, `warmup_epochs=3.0`, `close_mosaic=10`, `patience=20`, `save_period=5`, `seed=42`, `agnostic_nms=False`. |
| **Why** | Cô lập duy nhất **1 biến thay đổi là Domain Fine-Tuning** (giữ nguyên `imgsz=640` như E0) nhằm trả lời rõ: *"Học đặc trưng miền bóng đá (bóng nhòe chuyển động, bóng dưới chân cầu thủ, sân cỏ/biển LED châu Âu) giúp cải thiện bao nhiêu khi chưa tăng độ phân giải?"* Đồng thời đối chiếu 1-1 với mốc `YOLOv8n fine-tune @ 640` của paper gốc. |
| **When** | Thực thi ngay sau khi có mốc E0; là vòng huấn luyện chuẩn chi phí thấp (`~2.58 phút/ep`, tổng `3.46 giờ` trên RTX 4060 Laptop) trước khi chi tài nguyên cao gấp ~3.6× cho độ phân giải `1280`. |
| **Which** | `ultralytics 8.4.215`, `PyTorch 2.15.0+cu132`, `WindowsSafeDetectionTrainer` (`modeling/src/training/runner.py` — train `workers=4`, val `workers=0` chống `WinError 1455`), `BallCheckpointCallback` (`callbacks.py` — lưu song song `best_ball.pt`), `modeling/configs/train_e1_yolo26n_640.yaml` + `hardware/local_rtx4060.yaml`, `train.py` & `evaluate.py`. |
| **How** | Chạy thuần Terminal `python modeling/scripts/train.py --config configs/train_e1_yolo26n_640.yaml --profile local` (`Peak VRAM = 5.30 / 8.00 GB`, `0` crash). Sau khi xong 80 epoch, dùng `evaluate.py` chấm đối chiếu `best.pt` (Ep 68) vs `best_ball.pt` (Ep 63) trên cùng `2,726` ảnh `valid` và phân rã 7 lát cắt `image_tags.csv`. |

![E1 Full 80-Epoch Training & Validation Curves](../experiments/runs/e1_yolo26n_640/monitor/results.png)

![E1 Validation Precision-Recall Curve (Ball vs Person)](../experiments/runs/e1_yolo26n_640/monitor/BoxPR_curve.png)

- **Phân tích kết quả sau 80 epoch của E1 (`valid`, `2,726` ảnh):**
  - **Cải thiện rất mạnh so với E0:** `Ball AP@0.5` tăng **2.6×** (`0.1843 → 0.4816`), `Ball AP11` tăng `0.2159 → 0.4903` (vượt xa mốc `YOLOv8n @ 640` `0.3093` của paper gốc), `Ball COCO mAP` tăng `0.0816 → 0.2094`, `Center r=5px Recall` tăng **`23.08% → 57.14%`**, `0-ball FP/img` giảm còn **`0.1317`**, `Person AP@0.5` đạt **`0.9564`** (`COCO mAP = 0.7110`).
  - **Bằng chứng chạm trần vật lý của `imgsz=640` (từ 2 biểu đồ trên & Slice Error Analysis):**
    1. Trên `results.png`, toàn bộ `val/box_loss` (`~1.021`), `val/cls_loss` (`~0.385`), `mAP50` và `mAP50-95` **bão hòa phẳng từ Epoch 55–80** — ngay cả khi tắt mosaic ở Epoch 70 làm `train/box_loss` tụt mạnh nhưng validation vẫn đứng yên. Như vậy chạy thêm epoch ở `640` không còn tác dụng.
    2. Trên `BoxPR_curve.png`, trong khi đường `person` (`0.976`) áp sát góc phải trên, đường `ball` (`0.478`) **đâm thẳng xuống mốc Recall tối đa `~0.65`** — tức ~35% quả bóng biến mất hoàn toàn ở đầu vào `640` (khớp trực tiếp EDA 6.3: `59.48%` bóng nhỏ hơn stride `8 px` của tầng P3).
    3. Trên lát cắt lỗi `valid`: `heavy_or_inside_person` vẫn còn yếu (`29.17%` Recall, sót `510/720` bóng), ảnh `1920x1080` (`51.41%` Recall) tụt `-8.1 pts` so với `1280x720` (`59.48%`), và vẫn còn dưới mốc mạnh nhất của paper gốc (`YOLOv8n @ 1200`: `Ball AP11 = 0.5361`, `COCO mAP = 0.2362`, `R@5px = 70.7%`).
- **→ Kết luận Vòng 1:** E1 đã chứng minh pipeline học rất tốt và không bị overfit, **nhưng CHƯA PHÙ HỢP để dừng** vì bị nghẽn cổ chai độ phân giải `640`. **Quyết định: TIẾP TỤC sang Vòng 2 (E2 @ `imgsz=1280`)** theo đúng thứ tự ưu tiên số 1 từ EDA.

---

#### Vòng 2 — E2 (`yolo26n` Fine-Tune @ `imgsz=1280`, dừng sạch có kiểm soát tại Epoch `28 / 80`)

| Khía cạnh | Nội dung áp dụng cho E2 |
| :--- | :--- |
| **What** | Fine-tune cùng kiến trúc và trọng số gốc `yolo26n.pt` với **đúng 1 biến đổi duy nhất: nâng `imgsz` từ `640 → 1280`**. Giữ bất biến toàn bộ siêu tham số so với E1 (`seed=42`, `optimizer=MuSGD`, `lr0=0.01`, `momentum=0.9`, `lrf=0.01`, `epochs=80`, `patience=20`, `nbs=64`, `agnostic_nms=False`); micro-batch điều chỉnh `32 → 8` (tự động `accumulate = 8×`) để bảo toàn đúng effective batch size `64` trong giới hạn 8 GB VRAM. |
| **Why** | Phá trực tiếp nút thắt kích thước pixel mà E1 đụng trần: theo mô phỏng letterbox ở EDA 6.3, tăng `640 → 1280` làm tỷ lệ bóng `< 8 px` (dưới stride P3) rơi từ **`59.48%` xuống `2.47%`** (`0.00% < 4 px`), giúp mạng giữ trọn chi tiết quả bóng ở ảnh `1080p`, cảnh `live` góc rộng và bóng dính sát giày/tất cầu thủ. |
| **When** | Kích hoạt ngay sau khi E1 bão hòa ở `640` và Slice Error Analysis xác nhận độ phân giải là nguyên nhân gốc của trần Recall `~0.65`. |
| **Which** | Cùng hệ sinh thái với E1 (`ultralytics 8.4.215`, `WindowsSafeDetectionTrainer`, `BallCheckpointCallback`, `modeling/configs/train_e2_yolo26n_1280.yaml`, `train.py` có `--resume`, `evaluate.py` có khóa `--confirm-final-test-once`, cùng `matplotlib`/`pandas` đồng bộ biểu đồ monitoring từ `results.csv` và `ball_metrics.csv` khi dừng sớm). |
| **How** | Khởi chạy `python modeling/scripts/train.py --config configs/train_e2_yolo26n_1280.yaml --profile local` (`Peak VRAM = 6.03 / 8.00 GB`, dư `1.97 GB`, `~9.37 phút/ep`, `0` crash). Dừng sạch sau khi hoàn tất Epoch 28, đồng bộ `monitor/{results.png, run_env.json}` (giữ nguyên `weights/last.pt`), chấm Validation (`2,726` ảnh) để khóa `conf_ball* = 0.20`, rồi chấm **1 lần duy nhất trên Held-Out Test (`2,692` ảnh)**. |

![E2 Monitoring Dashboard — Epochs 1–28 / 80](../experiments/runs/e2_yolo26n_1280/monitor/results.png)

- **Xử lý ngoại lệ ràng buộc thời gian (Early-Stop Exception & Lý do dừng fine-tune tại đây):**
  - **Ngoại lệ thực tế:** Do độ phân giải `1280` tăng diện tích feature map lên **4×**, mỗi epoch trên RTX 4060 Laptop tốn trung bình `562.0 s` (`~9.37 phút/ep` → trọn 80 epoch cần `~12.45 giờ`). Tại thời điểm cần chốt số liệu cho hạn báo cáo (chỉ còn `< 3 giờ`), E2 đã chạy sạch **`28 / 80` epochs (`4.37 giờ`)** — **không đủ thời gian chạy hết 52 epoch còn lại (~8.1 giờ) cũng như các cấu hình tiếp theo (`E3 P2`, `E4 26s`, `E5 Aug`)**.
  - **Quy trình dừng an toàn & minh bạch:**
    1. Kỹ sư dừng sạch ngay sau khi Epoch 28 ghi xong toàn bộ checkpoint (`best_ball.pt == best.pt == last.pt` cùng đạt đỉnh mới `ball_score = 0.5357`, `fitness = 0.5285`).
    2. **Giữ nguyên 100% file `weights/last.pt` (`15.06 MB`, `epoch=27`, `optimizer=OK`)** không strip để bất cứ lúc nào sau buổi báo cáo cũng có thể chạy tiếp từ Epoch 29 bằng lệnh `--resume`; bản promote sang `modeling/models/final_e2_yolo26n_1280_ep28_best_ball.pt` (`5.31 MB`) chỉ strip trên bản sao.
    3. Ghi rõ trên mọi bảng kết quả rằng mốc Ep 28/80 là **cận dưới (lower bound)** của E2 vì `val/box_loss` vẫn đang đi xuống (`1.032 → 0.946`) và mô hình chưa đi vào giai đoạn LR thấp + 10 epoch `close_mosaic`.
  - **Bằng chứng định lượng chứng minh E2 (Ep 28) ĐÃ VƯỢT MỤC TIÊU để chốt báo cáo:**
    - **Ngay tại Epoch 1**, E2 (`Ball AP@0.5 = 0.4804`) đã bằng trọn 80 epoch của E1 (`0.4821`) — xem biểu đồ `01_training_curves_e1_vs_e2.png` ở mục 7.3.
    - **Trên Validation (`2,726` ảnh):** `Ball AP@0.5 = 0.6381` (**+0.454** vs E0, **+0.157** vs E1), `Ball AP11 = 0.6148`, `Ball COCO mAP = 0.3025`, `Ball Center r=5px Recall = 73.97%` (`Precision = 84.12%`, `F1 = 0.7872`), `Person AP@0.5 = 0.9662` (`COCO mAP = 0.7298`). Nhóm `heavy_or_inside_person` nhảy gấp đôi so với E1 (`29.2% → 59.3%`, **18.6×** E0), `1920x1080` vọt từ `51.4% → 71.3%`, `tiny`/`small` đạt **`75.1%–76.2%`**.
    - **Trên Held-Out Test (`2,692` ảnh, 1 lần duy nhất @ khóa Val `conf_ball* = 0.20`):** **`Ball AP11 = 0.6301`** (**+0.0940** so với Paper `YOLOv8n @ 1200` `0.5361`), **`Ball COCO mAP = 0.2745`** (**+0.0383** so với `0.2362`), **`Ball Center r=5px Recall = 74.67%`** (**+3.97 pts** so với `70.7%`), `0-ball FP = 0.1849/img`, **`Person COCO mAP = 0.7123`** (**+0.0098** so với `0.7025`), độ trễ `17.91 ms` infer (~33.5 FPS) và nhẹ hơn **20.5% số tham số** (`2.39M` vs `3.01M`).
- **→ Kết luận Vòng 2 & Quyết định cuối cho đợt báo cáo:** **CHỐT DỪNG FINE-TUNE TẠI E2 (Epoch 28/80)** để chuyển sang đánh giá cuối (Layer 8) và phân tích lỗi cho lộ trình mở rộng (Layer 9). Quyết định này vừa **thỏa mãn và vượt toàn diện mục tiêu Object Detection đã đặt ra**, vừa **tuân thủ nguyên tắc thực nghiệm có điều kiện của `TASK.md`** (*"lặp đến khi đạt mục tiêu hoặc hết tài nguyên/thời gian"*), đồng thời **bảo toàn trạng thái `--resume`** để tiếp tục tối ưu (`E2 Ep 29→80`, `E5 Aug`, `E3 P2`) sau khi hoàn thành báo cáo.

---

# 8. Evaluation Layer

> Quy trình đánh giá thống nhất bằng 1 mã nguồn duy nhất (`modeling/scripts/evaluate.py`, `batch=1`, FP16 `quantize=16`, `agnostic_nms=False`, `conf_infer=0.01`, RTX 4060 Laptop). Chi tiết đầy đủ xem [`pipelines/evaluation.md`](pipelines/evaluation.md) và [`pipelines/experiment.md`](pipelines/experiment.md).

## 8.1 Evaluation on Validation (`2,726` ảnh, `2,205` GT balls, `36,834` GT persons, `524` ảnh 0-ball)

![02. Object Detection Benchmark E0 → E1 → E2 vs Paper Table I](../experiments/comparison/plots/02_ablation_e0_e1_e2_vs_paper.png)

| Run (Checkpoint) | `imgsz` | Yếu tố đổi (1 biến / run) | Ball AP@0.5 | Ball AP11 | Ball AP@0.5:0.95 | Ball Center R (`r=5px`) | Ball Center P (`r=5px`) | `conf_ball*` | 0-Ball FP/img (`N=524`) | Person AP@0.5 | Person AP@0.5:0.95 | Latency `batch=1` (infer / total) |
| :--- |---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** (`yolo26n.pt` COCO) | 640 | Baseline zero-shot | 0.1843 | 0.2159 | 0.0816 | 0.2308 | 0.4825 | `0.20` | 0.1927 (`83.2%` clean) | 0.8607 | 0.5644 | `13.81 / 22.66 ms` |
| **E1** (`best.pt`, Ep 68/80) | 640 | + Fine-tune trên `SoccerNet_v3_H250` | 0.4816 | 0.4903 | 0.2094 | 0.5714 | 0.8056 | `0.25` | **0.1317** (`88.0%` clean) | 0.9564 | 0.7110 | `14.16 / 22.42 ms` |
| **E2** (`best_ball.pt`, Ep 28/80) ★ | **1280** | **+ Nâng `imgsz` `640 → 1280`** | **0.6381** | **0.6148** | **0.3025** | **0.7397** | **0.8412** | **`0.20`** | 0.2023 (`80.9%` clean)* | **0.9662** | **0.7298** | **`17.91 / 29.89 ms`** (~33.5 FPS) |

*\*Ở `conf_ball = 0.25` trên Validation, E2 giữ `F1 = 0.7871` (ngang `0.7872` tại `0.20`) trong khi hạ báo nhầm ảnh không bóng xuống `0.1641 FP/img` (`84.7%` ảnh sạch). Trên bán kính `r = 10 px`, Recall bóng của E2 đạt `77.42%` (`F1 = 0.8238`).*

- **Quyết định Gate Layer 8.1:** **PASS** — **E2 (`best_ball.pt`, Epoch 28 @ 1280)** vượt xa E0 và E1 trên mọi chỉ số mục tiêu, tách rõ đóng góp của từng yếu tố (Domain Fine-tuning tăng `Ball AP@0.5` thêm `+0.297`, nâng độ phân giải `640 → 1280` tăng tiếp `+0.157`). Chốt **E2 (`best_ball.pt`, `conf_ball* = 0.20`, `conf_person = 0.25`)** đi đánh giá Test 1 lần duy nhất.

#### Minh họa trực quan Trước / Sau trên tập Validation (`E0 Baseline` vs `E2 Final Model`)

![04. Qualitative Demo E0 vs E2](../experiments/comparison/plots/04_demo_e0_vs_e2_qualitative.jpg)

*Ghi chú hình demo:* (1) UCL `RealMadrid3-1Napoli_1` (`1080p` bóng nhỏ): E0 sót bóng, chỉ bắt `8` người → E2 bắt trúng bóng (`0.67`) và đủ `16` người; (2) EPL `Chelsea2-2Swansea_17` (bóng dính chân cầu thủ `IoA>=0.5`): E0 sót → E2 tách sạch cả người lẫn bóng (`0.49`); (3) La Liga `Villarreal2-3RealMadrid_26_3` (bóng motion-blur + thủ môn bay ngang): E0 sót cả bóng lẫn thủ môn (`10` người) → E2 bắt trúng bóng (`0.73`), thủ môn bay ngang và đủ `19` người; (4) EPL `Arsenal2-1Southampton_18` (`0-ball`): E0 báo nhầm chấm phạt đền trắng là bóng (`FP 0.42`) → E2 sạch hoàn toàn (`0 ball`).

---

## 8.2 Evaluation on Held-Out Test (`2,692` ảnh — 1 lần duy nhất, khóa ngưỡng Validation)

Chạy duy nhất 1 lần bằng cờ bảo vệ `--split test --confirm-final-test-once --skip-gallery` trên mô hình chốt **E2 (`best_ball.pt`, Ep 28)**, **giữ nguyên ngưỡng `conf_ball* = 0.20` đã chọn trên Validation** (0% Test Set Leakage):

| Mô hình (Tập Test — `2,692` ảnh, `2,108` GT balls, `38,004` GT persons) | Số tham số | Epochs | Person AP11 | Person COCO mAP | Ball AP11 | Ball COCO mAP | Ball Center R (`r=5px`) | 0-Ball FP/img (`N=584`) |
| :--- |---:|---:|---:|---:|---:|---:|---:|---:|
| FootAndBall train lại *(Moutselos 2023 Table I)* | 0.20M | 200 | 0.3905 | 0.1045 | 0.0165 | 0.0029 | 0.678 | — |
| YOLOv8n fine-tune @ 640 *(Moutselos 2023 Table I)* | 3.01M | ≤100 | 0.9052 | 0.6824 | 0.3093 | 0.1207 | 0.410 | — |
| **YOLOv8n fine-tune @ 1200 *(Moutselos 2023 Table I)*** | **3.01M** | **56** | **0.9058** | **0.7025** | **0.5361** | **0.2362** | **0.707** | — |
| **E2 — YOLO26n @ 1280 (Ours, Test @ khóa Val `conf=0.20`)** | **2.39M** *(fused)* | **28 / 80** | **0.9054** *(AP@0.5: 0.9641)* | **0.7123** | **0.6301** *(+0.094)* | **0.2745** *(+0.038)* | **0.7467** *(+4.0 pts)* | **0.1849** *(82.5% clean)* |

- **Kiểm tra độ tổng quát Validation → Test & Shift Audit:**
  - `Ball AP@0.5`: `0.6381` (Val) → **`0.6305`** (Test, `Δ = -0.0076`); `Ball AP11`: `0.6148` → **`0.6301`** (`+0.0153`); `Ball Center r=5px Recall`: `0.7397` → **`0.7467`** (`+0.0070`); `0-Ball FP/img`: `0.2023` → **`0.1849`** (sạch hơn); `Person AP@0.5`: `0.9662` → **`0.9641`** (`-0.0021`).
  - **Không bị lệch giải đấu:** 5 giải chính trên Test đều đạt `Ball AP@0.5` ổn định trong dải `0.615–0.672` (`EPL 0.672`, `UCL 0.640`, `La Liga 0.621`, `Serie A 0.618`, `Bundesliga 0.615`).
- **Quyết định Gate Layer 8.2:** **PASS** — vượt cả Baseline nội bộ E0 lẫn mốc mạnh nhất `YOLOv8n @ 1200` của paper gốc với **ít hơn 20.5% tham số** và mới chạy **1/2 số epoch** (`28/80`). Bản trọng số đã rút gọn optimizer được promote sang `modeling/models/final_e2_yolo26n_1280_ep28_best_ball.pt` (kèm `modeling/models/model_metadata.json`).

---

# 9. Continuous Improvement Layer (Error Analysis & Hướng cải tiến)

![03. Validation Slice Error Analysis E0 vs E1 vs E2](../experiments/comparison/plots/03_slice_improvement_e0_e1_e2.png)

### Phân rã nguyên nhân lỗi trên Validation của E2 (`2,726` ảnh, kiểm chứng trực quan qua `error_gallery/`)

| Nhóm nguyên nhân | Bằng chứng định lượng & trực quan trên Validation | Loại nguyên nhân | Hành động cải tiến ưu tiên |
| :--- | :--- | :--- | :--- |
| **1. Bóng chồng lấn nặng với cầu thủ (`heavy_or_inside_person`, `N=719`)** | Dù đã cải thiện gấp **18.6×** so với E0 (`3.2% → 29.2% → 59.3%` Recall), nhóm này vẫn đóng góp **`293 / 574` (`51.0%`) tổng số FN** của E2 (`AP@0.5 = 0.4819` vs `0.7668` ở bóng cô lập). | Dữ liệu + Augmentation + Độ hội tụ | (1) Chạy `--resume` E2 từ Ep 29 → 80 (hạ LR sâu + 10 ep `close_mosaic`); (2) Thử **E5** (`scale=0.25, mosaic=0.5, close_mosaic=20`) để không làm biến dạng bóng dưới chân người. |
| **2. E2 dừng sớm ở Epoch 28/80 (cận dưới)** | `val/box_loss` vẫn giảm (`1.032 → 0.946`), `Ball AP@0.5` lập đỉnh ngay ở Ep 28 (`0.6403`), chưa vào giai đoạn LR thấp & tắt mosaic. | Hyperparameter / Compute budget | Chạy nối tiếp bằng `train.py --config configs/train_e2_yolo26n_1280.yaml --profile local --resume` (hoặc trên Colab T4/L4). |
| **3. Báo nhầm vật thể trắng/tròn trên sân (True FP)** | Kiểm tra Error Gallery xác nhận FP thực thụ chủ yếu là **găng tay trắng của thủ môn** (`Dortmund6-0Darmstadt_17.jpg`, `conf=0.60`) và **bàn tay mờ ở replay cận cảnh** (`Elche0-2RealMadrid_12_0.jpg`, `conf=0.67`). | Domain visual confounder (ảnh đơn lẻ) | Khi mở rộng sang video (Task 2 — Tracking), áp dụng **lọc quỹ đạo theo thời gian (Kalman / ByteTrack)** để loại bỏ các FP đơn khung không có chuyển động liên tục; hoặc nâng ngưỡng `conf_ball = 0.25` (giảm `0-ball FP` xuống `0.135/img` trên Test). |
| **4. Giới hạn metric `r=5px` trên bóng lớn & nhiễu nhãn GT** | Các ca replay bóng lớn (`Villarreal2-3RealMadrid_26_3` `117×200 px` `conf=0.73`, `Toulouse2-0ParisSG_31_0` `conf=0.92`, `Lille0-1ParisSG_17` `conf=0.87`) thực tế **đã detect đúng (`IoU > 0.70`)** nhưng trượt `r=5px` vì box GT rộng; ngoài ra có ca bóng thật bị sót nhãn GT (`ParisSG2-0Nantes_3.jpg`, `conf=0.60`) hoặc GT lệch (`Southampton1-2Chelsea_11_0.jpg`). | Metric & Label noise | Báo cáo song song `AP@0.5` + `Center r=5px` + `r=10px` (`78.37%` Recall trên Test); không overfit cố ép mất FP trên nhãn nhiễu. |

### Lộ trình tiếp theo (sau cột mốc báo cáo Task 1)

1. **Ngắn hạn (Task 1 — tiếp tục tối ưu `ball`):** `--resume` E2 tới 80 epoch → chạy pilot **E5 (Ball-friendly Augmentation)** và **E3 (`yolo26n-p2` stride 4)** nếu `heavy_or_inside_person` hoặc `tiny` còn dư địa.
2. **Triển khai & Tối ưu suy luận (Layer 10 — `DEPLOY_MODEL.md`):** Export ONNX / TensorRT FP16 từ `modeling/models/final_e2_yolo26n_1280_ep28_best_ball.pt` (hiện PyTorch FP16 `1280` đã đạt `~17.9 ms` infer trên RTX 4060).
3. **Mở rộng hệ thống (Task 2–5):** Gắn Multi-Object Tracking (ByteTrack + Kalman cho bóng) → Team Assignment (Jersey color/embedding) → Pitch Keypoint Mapping (Homography) → Thống kê chiến thuật (tốc độ, cự ly, kiểm soát bóng).

Tổng hợp chi tiết từng thí nghiệm tại [`docs/pipelines/experiment.md`](pipelines/experiment.md) và báo cáo đánh giá chi tiết tại [`docs/pipelines/evaluation.md`](pipelines/evaluation.md).
