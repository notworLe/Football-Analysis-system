---
title: Football Object Detection - Pipeline Overall
doc_type: Pipeline
version: 0.1.0
status: draft
---

# Tóm tắt context cho agent

- **Trọng tâm duy nhất:** model **object detection** phát hiện `ball` và `person` (cầu thủ) tốt trên frame bóng đá truyền hình.
- **Ngoài phạm vi (mục tương lai):** tracking, re-id, phân đội, pitch mapping, thống kê trận đấu.
- **Dữ liệu:** coi `yolo soccernet v3 h250` là dữ liệu do bên yêu cầu cung cấp.
- **Khởi tạo model:** chưa chốt.
  **Không** dùng weights đã train/fine-tune sẵn trên dữ liệu bóng đá của bên thứ ba.
- **Ràng buộc chung:** không bịa số liệu; mọi con số metric chỉ ghi sau khi chạy thật.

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
- **Họ cung cấp được gì:** Dataset `yolo soccernet v3 h250` (frame truyền hình có nhãn bbox `ball`, `person`).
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
  - _Mức tối thiểu phải hoàn thành:_ Task 1, model detect tốt cả `ball` và `person`. `ball` là class quyết định vì nhỏ, nhanh, hay bị che. Ngưỡng mục tiêu cụ thể chốt sau baseline `[Kỹ sư điền sau E0]`.
  - _Mở rộng:_ chỉ ghi mục tiêu đo lường khi bắt đầu làm từng task; chưa gắn tiêu chí chấp nhận.

- **Dữ liệu:**
  - _Nguồn:_ `yolo soccernet v3 h250` trên Ultralytics Platform (người đăng `chutso`, cập nhật 20/09/2026). Nhãn dẫn xuất từ SoccerNet-v3, bản chuyển đổi bên thứ ba.
  - _Trường dữ liệu:_ `file`, `url`, `width`, `height`, `split`, `boxes` = `[class, x_center, y_center, w, h]` chuẩn hóa. Class `0: ball`, `1: person`.
  - _Quy mô:_ 19,775 ảnh, 289,537 box; train 14,358 / val 2,725 / test 2,692.
  - _Giới hạn:_ ảnh rời, không có ID đối tượng, nên **chỉ đủ cho Task 1**.
  - _Quyền sử dụng:_ chưa tìm hiểu, nhưng ok yên tâm
  - _Phương án thay thế:_ tự chuyển từ SoccerNet-v3 gốc; bộ Roboflow 663 ảnh chỉ dùng để thử nhanh (val/test quá nhỏ).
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
    | Nhãn là bản chuyển đổi bên thứ ba          | Vẽ 30-50 ảnh mẫu kiểm tra; so với SoccerNet-v3 gốc                  |
    | Giấy phép chưa rõ                          | Xác nhận trước khi dùng; ghi vào docs                               |
    | `person` gộp cầu thủ, thủ môn, trọng tài   | Ghi rõ trong Scope; tách là mở rộng                                 |
    | Link ảnh hết hạn / dataset đổi phiên bản   | Tải về `data/raw/` sớm, ghi ngày tải và số lượng                    |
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
- Giữ nguyên split của SoccerNet: 14,368 / 2,726 / 2,692 ảnh. **Đây chính là họ dataset bạn được cung cấp.** Bản trên Ultralytics ít hơn 10 ảnh train và 1 ảnh val so với bài `[Kỹ sư xác nhận]`.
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
- **Output:** Mục 3 của `docs/pipelines/pipeline_overall.md`.

---

# 4. Experiment Reference Layer

tạm thời bỏ layer này
do tính chưa rõ ràng.

## 6.1 Data Collection

### Nội dung báo cáo

- **Nguồn thu thập:**
  - Bản gốc từ tác giả trên Zenodo: https://zenodo.org/records/7808511 (DOI 10.5281/zenodo.7808511, Version 1.0, 07/04/2023).
  - Giấy phép CC BY 4.0, bắt buộc ghi nguồn: Moutselos, K., & Maglogiannis, I. (2023). _SoccerNet_v3_H250_ (Version 1.0) [Dataset]. Zenodo.
  - Mô tả và code của tác giả: https://github.com/kmouts/SoccerNet_v3_H250.
  - Bản re-upload trên Ultralytics Platform (người đăng `chutso`) không dùng, vì lệch nhẹ về số ảnh so với bản gốc.
- **Lưu ở đâu:** **folder**, không dùng database. Dữ liệu là ảnh và file nhãn tĩnh, framework đọc thẳng từ đĩa; database không có lợi gì cho 2.5 GB dữ liệu tĩnh. Đặt tại `data/raw/`, bất biến (không sửa), thêm vào `.gitignore`.
- **Đảm bảo toàn vẹn:** tải file `YOLO.zip` (2.5 GB), kiểm md5 `cdc2401a3275615da894a1b8edfec119`, ghi ngày tải và phiên bản vào `data/raw/SOURCE.md`.

### Nội dung kỹ thuật

- **Input:** Trang Zenodo, file `YOLO.zip`.
- **Output:** `data/raw/` (giải nén nguyên trạng), `data/raw/SOURCE.md` (nguồn, DOI, md5, ngày tải, giấy phép).
- **Cần làm khi giải nén:** xem cấu trúc thư mục thực tế (chưa kiểm được: dạng `images/train` hay `train/images`) rồi chạy `dataset_audit.py` để script tự nhận.

---

## 6.2 Data Cleaning

### Nội dung báo cáo

| Loại xử lý        | Kiểm tra                                                                    | Cách xử lý                                                                                |
| ----------------- | --------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| Corrupted data    | Ảnh không mở được                                                           | Ghi log, loại ảnh và nhãn tương ứng                                                       |
| Missing label     | Ảnh không có file `.txt`                                                    | Ghi log và đếm; không tự coi là "không có đối tượng" khi chưa xác nhận                    |
| Incorrect labels  | Class không thuộc {0, 1}; tọa độ ngoài [0, 1]; width/height không dương     | Ghi log; sửa nếu rõ ràng, nếu không thì loại box lỗi                                      |
| Duplicate samples | Ảnh trùng nhau (md5); ảnh trùng giữa train/val/test; trận nằm ở nhiều split | Trùng trong train: loại bản sao. Trùng khác split: báo cáo, giữ split gốc, quyết định sau |
| Missing values    | Không áp dụng cho ảnh; chỉ kiểm file nhãn rỗng                              | Ghi nhận số lượng                                                                         |

Nguyên tắc:

- **Không loại ảnh không có ball.** Đó là mẫu âm hợp lệ để model học không báo nhầm bóng.
- **Không loại box ball nhỏ.** Đó là đặc trưng khó của bài toán.
- **Hạn chế đổi Val/Test.** Mọi thay đổi trên hai tập này đều ghi log, vì ảnh hưởng khả năng so sánh với bài gốc.
- Số mẫu bị loại và lý do: `[Điền sau khi chạy audit]`.

### Nội dung kỹ thuật

- **Input:** `data/raw/`.
- **Output:** `data/interim/cleaning_log.csv`. Nếu không có lỗi nào cần loại thì ghi rõ "interim = raw" và không sao chép 2.5 GB; nếu có thì lưu danh sách loại trừ (`exclude_list.txt`) thay vì copy dữ liệu.
- **Công cụ:** `dataset_audit.py` (phần `problems.json`).

---

## 6.3 Exploratory Data Analysis (EDA)

### Nội dung báo cáo

| Phân tích                                      | Câu hỏi trả lời                                                      |
| ---------------------------------------------- | -------------------------------------------------------------------- |
| Số ảnh theo split và theo trận/giải/mùa        | Split có thật sự theo trận không? Có lệch giải hay mùa (bias) không? |
| Mất cân bằng class                             | Tỉ lệ ball so với person? Bao nhiêu % ảnh có ball?                   |
| Kích thước box theo class (pixel)              | Ball nhỏ cỡ nào? Dùng để chọn độ phân giải đầu vào ở bước huấn luyện |
| Số box mỗi ảnh                                 | Cảnh đông cỡ nào? Dùng chia nhóm "đông/thưa" khi phân tích lỗi       |
| Vị trí box (x, y)                              | Ball và person tập trung ở vùng nào của ảnh?                         |
| Độ phân giải ảnh                               | Mỗi split gồm những kích thước nào?                                  |
| Outliers                                       | Box quá lớn hoặc quá nhỏ, ảnh có số box bất thường                   |
| Vẽ 30-50 ảnh mẫu kèm box (ưu tiên ảnh có ball) | Box có khít không? Có người bị bỏ sót không?                         |

- **Phát hiện chính:** `[Điền sau khi chạy EDA]`.
- **Nhóm tình huống để phân tích lỗi:** tag tạo ở bước này (`image_tags.csv`: có/không ball, kích thước ball, số người, độ phân giải), dùng ở Error Analysis trên Validation.

### Nội dung kỹ thuật

- **Input:** `data/raw/` (hoặc `data/interim/` nếu có thay đổi).
- **Output:** `reports/eda/` gồm `summary.json`, `image_tags.csv`, `box_stats.csv`, `problems.json`, biểu đồ; phần tóm tắt đưa vào mục EDA của `docs/pipelines/pipeline_overall.md`.
- **Công cụ:** `dataset_audit.py`.

---

## 6.4 Data Preprocessing

### Nội dung báo cáo

- **Chia tập:** dùng nguyên split gốc (14,368 / 2,726 / 2,692, chia theo trận). Chỉ chia lại nếu EDA phát hiện rò rỉ giữa các split; Test giữ nguyên và chỉ chấm một lần cuối.
- **Resize / letterbox:** do framework xử lý khi train và suy luận. Kích thước đầu vào là siêu tham số thí nghiệm ở bước huấn luyện, **chưa chốt ở đây** (bài gốc cho thấy ball nhạy với độ phân giải).
- **Normalize:** do framework xử lý theo model được chọn.
- **Augmentation:** chưa chốt; chỉ áp dụng cho train, không áp cho val/test. Lưu ý với ball nhỏ: kiểm tra các phép crop, scale, ghép ảnh không làm mất hoặc làm hỏng box ball.
- **Class mapping:** không cần, dữ liệu đã có sẵn 2 class.
- **File cấu hình dataset:** `configs/data.yaml` (đường dẫn train/val/test, số class 2, tên class `ball`, `person`).

### Nội dung kỹ thuật

- **Input:** `data/raw/` (hoặc `data/interim/`) và kết quả EDA.
- **Output:** `data/processed/` (cấu trúc ảnh/nhãn theo train, val, test; dùng symlink nếu không đổi gì so với raw) và `configs/data.yaml`.
