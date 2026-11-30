---
title: Football Object Detection - Pipeline Overall
doc_type: Pipeline
version: 0.1.0
status: draft
---

# Tóm tắt context cho agent

- **Trọng tâm duy nhất:** model **object detection** phát hiện `ball` và `person` (cầu thủ) tốt trên frame bóng đá truyền hình.
- **Ngoài phạm vi (mục tương lai):** tracking, re-id, phân đội, pitch mapping, thống kê trận đấu.
- **Dữ liệu:** dùng bản gốc `SoccerNet_v3_H250` của Moutselos & Maglogiannis (2023) trên [GitHub](https://github.com/kmouts/SoccerNet_v3_H250) / [Zenodo](https://zenodo.org/records/7808511) (DOI `10.5281/zenodo.7808511`, CC BY 4.0) đặt tại `modeling/data/raw/SoccerNet_v3_H250/`.
- **Môi trường & Cấu trúc:** toàn bộ cấu trúc ML tính từ thư mục `modeling/`; xử lý dữ liệu (Audit/EDA/Preprocessing) chạy ở local, full training chạy trên Google Colab (clone repo lên Google Drive, giữ nguyên cấu trúc `modeling/`).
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
  - _Mức tối thiểu phải hoàn thành:_ Task 1, model detect tốt cả `ball` và `person`. `ball` là class quyết định vì nhỏ, nhanh, hay bị che. Ngưỡng mục tiêu cụ thể chốt sau baseline `[Kỹ sư điền sau E0]`.
  - _Mở rộng:_ chỉ ghi mục tiêu đo lường khi bắt đầu làm từng task; chưa gắn tiêu chí chấp nhận.

- **Dữ liệu:**
  - _Nguồn:_ Bản gốc `SoccerNet_v3_H250` v1.0 do tác giả Moutselos & Maglogiannis (2023) công bố trên [Zenodo](https://zenodo.org/records/7808511) (DOI `10.5281/zenodo.7808511`) và [GitHub](https://github.com/kmouts/SoccerNet_v3_H250), dẫn xuất từ SoccerNet-v3 bằng bộ lọc long-shot (`max_player_height <= 250 px`). Không dùng bản re-upload `Ultralytics Platform (chutso)` do lệch nhẹ số ảnh.
  - _Định dạng dữ liệu:_ ảnh `.jpg` và nhãn YOLO `.txt` (`<class> <x_center> <y_center> <w> <h>` chuẩn hóa trong `[0, 1]`), chia theo thư mục `<split>/{images, labels}`. Class `0: ball`, `1: person`.
  - _Quy mô:_ `19,786` ảnh (`train`: `14,368` / `valid`: `2,726` / `test`: `2,692`), `399` trận (`290` / `55` / `54`), tổng `289,690` bounding box (`15,502` `ball`, `274,188` `person`) — đã xác minh trực tiếp bằng audit/EDA.
  - _Giới hạn:_ ảnh rời, không có ID đối tượng, nên **chỉ đủ cho Task 1**.
  - _Quyền sử dụng:_ Giấy phép **CC BY 4.0**, bắt buộc ghi nguồn: *Moutselos, K., & Maglogiannis, I. (2023). SoccerNet_v3_H250 (Version 1.0) [Dataset]. Zenodo.*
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

### Nội dung báo cáo

- **Nguồn thu thập:**
  - Bản gốc từ tác giả trên Zenodo: https://zenodo.org/records/7808511 (DOI `10.5281/zenodo.7808511`, Version 1.0, 07/04/2023).
  - Giấy phép **CC BY 4.0**, bắt buộc ghi nguồn: Moutselos, K., & Maglogiannis, I. (2023). _SoccerNet_v3_H250_ (Version 1.0) [Dataset]. Zenodo.
  - Mô tả và code của tác giả: https://github.com/kmouts/SoccerNet_v3_H250.
  - Bản re-upload trên Ultralytics Platform (`chutso`) không dùng (audit mục 6.2 xác nhận đúng 10 ảnh train + 1 ảnh valid chênh lệch chính là 11 cặp ảnh trùng MD5 mà nền tảng này tự loại bỏ).
- **Lưu ở đâu:** **folder**, không dùng database. Dữ liệu là ảnh `.jpg` và nhãn `.txt` tĩnh (~2.5 GB), framework đọc thẳng từ đĩa. Đặt tại `modeling/data/raw/SoccerNet_v3_H250/`, bất biến (chỉ đọc), đã cấu hình trong `.gitignore` (chỉ giữ `SOURCE.md` trên Git).
- **Cấu trúc thực tế sau giải nén:** dạng `<split>/{images, labels}` với `train` (`14,368` ảnh / `14,368` nhãn + `labels.cache`), `valid` (`2,726` ảnh / `2,726` nhãn + `labels.cache`), `test` (`2,692` ảnh / `2,692` nhãn). Hai file `labels.cache` có sẵn trong gói giải nén được giữ nguyên để đảm bảo `raw/` bất biến; toàn bộ script tự đọc trực tiếp `.jpg`/`.txt`.
- **Đảm bảo toàn vẹn:** file `YOLO.zip` (~2.5 GB, Zenodo MD5 `cdc2401a3275615da894a1b8edfec119`), đã ghi nguồn, giấy phép và số liệu kiểm đếm vào `modeling/data/raw/SoccerNet_v3_H250/SOURCE.md`.

### Nội dung kỹ thuật

- **Input:** Gói `YOLO.zip` tải từ Zenodo `7808511`.
- **Output:** `modeling/data/raw/SoccerNet_v3_H250/{train,valid,test}/{images,labels}/` (bất biến, ignore trên Git) và `modeling/data/raw/SoccerNet_v3_H250/SOURCE.md` (tracked trên Git).

---

## 6.2 Data Cleaning

### Nội dung báo cáo

| Loại xử lý        | Kiểm tra                                                                    | Kết quả audit thực tế (`19,786` ảnh / `289,690` box)                                                                                                  | Cách xử lý                                                                                      |
| ----------------- | --------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| Corrupted data    | Mở và verify cấu trúc giải mã toàn bộ 19,786 ảnh                            | **`0`** ảnh hỏng                                                                                                                                      | Không cần loại                                                                                  |
| Missing / Orphan  | Đối chiếu 1-1 giữa `images/*.jpg` và `labels/*.txt`                         | **`0`** thiếu nhãn, **`0`** nhãn thừa (orphan)                                                                                                        | Không cần loại                                                                                  |
| Incorrect labels  | Số cột `!= 5`, NaN/Inf, class `∉ {0, 1}`, tọa độ ngoài `[0, 1]`, `w/h <= 0` | **`0`** lỗi format/giá trị, **`0`** box tràn biên; **`1`** cặp box `person` trùng nhau (`IoU = 0.9514`) trên `train` (`Liverpool2-2WestHam_12`)        | Giữ nguyên `raw/`; ghi nhận cặp box trùng (ảnh hưởng không đáng kể trên 274k box)               |
| Duplicate samples | MD5 toàn bộ ảnh (trong từng split & chéo split); parse tên file theo trận   | **`0`** ảnh trùng chéo split; **`0`** trận rò rỉ chéo split (`290 / 55 / 54` trận, `0` tên file lỗi regex). Trùng MD5 **nội bộ**: **`10`** cặp ở `train`, **`1`** cặp ở `valid`, **`0`** ở `test` | Khuyến nghị loại **`10` bản sao dư trong `train`** qua `exclude_list.txt` ở Layer 6.4; giữ nguyên `valid`/`test` để đối chiếu 1-1 với paper gốc |
| Missing values    | Kiểm tra file nhãn `.txt` rỗng (0 box)                                      | **`0`** file nhãn rỗng (mọi ảnh đều có ít nhất 1 `ball` hoặc `person`)                                                                                | Không cần xử lý                                                                                 |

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

#### 1. Tổng quan split, trận đấu, độ phân giải và giải đấu

| Split | Số ảnh | Số trận (duy nhất) | Tổng box | Box `ball` | Box `person` | Tỉ lệ `person:ball` | % ảnh có `ball` | % frame replay | Độ phân giải ảnh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `train` | `14,368` | `290` | `210,539` | `11,189` | `199,350` | `17.82 : 1` | `77.82%` | `39.76%` | `1280x720` (`9,845`), `1920x1080` (`4,280`), `854x480` (`143`), `1366x768` (`63`), `704x576` (`37`) |
| `valid` | `2,726` | `55` | `39,039` | `2,205` | `36,834` | `16.71 : 1` | `80.78%` | `37.67%` | `1280x720` (`1,876`), `1920x1080` (`850`) |
| `test` | `2,692` | `54` | `40,112` | `2,108` | `38,004` | `18.03 : 1` | `78.31%` | `37.70%` | `1280x720` (`1,714`), `1920x1080` (`978`) |
| **Tổng** | **`19,786`** | **`399`** | **`289,690`** | **`15,502`** | **`274,188`** | **`17.69 : 1`** | **`78.29%`** | **`39.19%`** | 98.77% là `720p` (`67.90%`) & `1080p` (`30.87%`) |

- **Kiểm tra rò rỉ & tính cân bằng split:**
  - `0` trận xuất hiện ở nhiều hơn 1 split (`290 + 55 + 54 = 399` trận; có 1 trận trên tập test của SoccerNet-v3 gốc không còn frame nào sau lọc `H <= 250 px`).
  - Phân bố mật độ `person` mỗi ảnh rất đồng đều giữa 3 split (median đều là **`14`** người/ảnh, p25–p75: `11–17`, p95: `21–22`, max `41` ở `train`).
  - **Bias giải đấu cần lưu ý:** 6 giải (`england_epl`, `europe_uefa-champions-league`, `spain_laliga`, `italy_serie-a`, `france_ligue-1`, `germany_bundesliga`) trải qua 3 mùa (`2014-2015` đến `2016-2017`). Trên `test`, `france_ligue-1` chỉ chiếm `1.71%` (`46` ảnh, so với `10.48%` ở `train` và `11.78%` ở `valid`), trong khi `spain_laliga` chiếm `28.71%` (so với `20.23%` ở `train`).
  - Khoảng **38–40% ảnh là frame replay** (`_<k>.jpg`), bao gồm nhiều góc quay thấp/cầu môn nơi bóng lớn hơn hoặc bị nhòe chuyển động mạnh hơn.

#### 2. Kích thước bounding box theo pixel gốc & theo độ phân giải

| Đối tượng / Nhóm ảnh | Số box | `sqrt(area)` p05 (px) | `sqrt(area)` Median (px) | `sqrt(area)` p95 (px) | `h_px` Median (px) | `h_norm` Median (% chiều cao ảnh) | `h_norm` Max (% H) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ball` — **Tổng thể** | `15,502` | `9.33` | **`16.76`** | `39.17` | `16.67` | `2.00%` | `29.98%` |
| `ball` — `1280x720` | `10,486` | `8.89` | `14.89` | `37.20` | `14.71` | `2.04%` | `29.98%` |
| `ball` — `1920x1080` | `4,836` | `12.72` | `20.96` | `41.82` | `20.99` | `1.94%` | `18.52%` |
| `ball` — `<720p` (`854x480`, `704x576`) | `125` | `7.65` | `12.72` | `40.09` | `12.85` | `2.51%` | `8.91%` |
| `person` — **Tổng thể** | `274,188` | `31.45` | **`58.18`** | `113.21` | `84.45` | `10.49%` | `51.90%` |
| `person` — `1280x720` | `183,834` | `29.99` | `51.63` | `94.67` | `75.32` | `10.46%` | `34.72%` |
| `person` — `1920x1080` | `87,419` | `43.11` | `78.33` | `126.08` | `113.66` | `10.52%` | `23.14%` |
| `person` — `<720p` | `2,040` | `23.71` | `37.84` | `106.86` | `57.43` | `11.36%` | **`51.90%`** |

- Xác nhận ngưỡng lọc H250 hoàn toàn nhất quán: **`0`** box `person` vượt quá `250 px` (`max = 249.98 px`).
- **Xác nhận nhận xét trong Section IV của paper `2311.06892v1.pdf`:** do lọc cố định `h_px <= 250 px` bất kể độ phân giải, ảnh `<720p` vẫn lọt các cảnh trung/cận cảnh (`person` cao tới `51.9%` chiều cao ảnh), ảnh `720p` cao tối đa `34.7%`, còn `1080p` chỉ tối đa `23.1%`. Tuy nhiên vì ảnh `<720p` chỉ chiếm `1.25%` tập train (`0%` ở val/test) nên không làm lệch phân bố đánh giá.

#### 3. Mô phỏng suy giảm kích thước `ball` dưới Letterbox Resize (Trọng tâm cho Model Selection Layer 7.1)

| `imgsz` giả lập (Letterbox giữ tỉ lệ) | `ball` `sqrt(area)` Median (px) | `ball` `sqrt(area)` p10 (px) | `% ball < 4 px` (dưới P2 stride) | **`% ball < 8 px` (dưới P3 stride)** | `% ball < 12 px` | `% ball < 16 px` | `% min_side < 8 px` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`640`** | **`7.31`** | `4.86` | `2.47%` | **`59.48%`** | `86.43%` | `93.89%` | **`66.73%`** |
| **`960`** | **`10.96`** | `7.29` | `0.08%` | **`17.08%`** | `59.48%` | `81.13%` | `23.89%` |
| **`1280`** | **`14.62`** | `9.71` | **`0.00%`** | **`2.47%`** | `28.34%` | `59.48%` | `4.79%` |

- **Phát hiện then chốt:** Ở `imgsz = 640`, gần **60% bóng (`59.48%`, và `66.73%` xét theo cạnh nhỏ nhất)** bị thu nhỏ xuống dưới `8 px` — nhỏ hơn **1 ô lưới duy nhất của feature map `P3` (stride 8)** trên đa số detector chuẩn (P3/P4/P5). Con số này lý giải trực tiếp bước nhảy vọt Ball COCO mAP (`0.1207 → 0.2362`) và Ball Recall (`0.410 → 0.707`) khi paper gốc nâng `imgsz` từ `640` lên `1200`. Khi lên `1280`, `97.53%` bóng đạt `>= 8 px` và `0.00%` rơi dưới `4 px`.

#### 4. Chồng lấn `ball`–`person` (Occlusion), Vị trí không gian & Outliers

- **Chồng lấn `ball`–`person` rất cao:**
  - **`47.32%`** (`7,335 / 15,502`) quả bóng có giao cắt với ít nhất 1 box `person` (`IoA > 0`).
  - **`31.30%`** (`4,852`) bị chồng lấn nặng (`IoA >= 0.5`).
  - **`15.93%`** (`2,470`) nằm gần như trọn vẹn bên trong box `person` (`IoA >= 0.95`, bóng ở chân/thân cầu thủ khi rê hoặc tranh chấp).
- **Vị trí không gian:** Tâm `ball` tập trung ở dải giữa khung hình (`x_c` p05–p95: `0.19–0.80`; `y_c` p05–p95: `0.27–0.78`), chỉ **`0.70%`** bóng nằm trong vùng `5%` sát biên khung hình (`person` sát biên: `6.56%`).
- **Hình dạng & Outliers:**
  - `ball` có aspect ratio median `1.01` (p05–p95: `0.72–1.46`), `28` trường hợp kéo dài cực đoan (`<0.4` hoặc `>2.5`) do motion blur khi sút mạnh. Ghi nhận `4` ball siêu nhỏ `< 5 px`, `241` ball lớn `> 60 px` (chủ yếu frame replay cận cảnh/sau lưới), và **`11` ảnh có `2` box ball** (`8` train, `3` valid, `0` test).
  - `person` có aspect ratio median `0.46`, `653` trường hợp cực đoan (`>2.5` hoặc `<0.12`, chủ yếu thủ môn đổ người/cầu thủ xoạc bóng nằm ngang), `76` box `h_px < 15 px`, và `101` ảnh có `0` person (`73` train / `15` valid / `13` test).
- **Kiểm tra trực quan 40 ảnh mẫu (`modeling/experiments/eda/samples/`, lấy phân tầng từ `train`/`valid`, không nhìn vào `test`):**
  - Box `ball` bám rất khít ngay cả ở ca siêu nhỏ (`4.5×6.4 px` ở góc phạt góc và `6.2×6.0 px` sát biển LED).
  - Bóng siêu nhỏ sát biển quảng cáo LED trắng dễ bị nhầm với chữ/logo trắng nếu thiếu ngữ cảnh sân cỏ; bóng trong frame replay có thể bị mờ mạnh phía sau lưới khung thành.
  - Khán giả và nhân viên an ninh sau biển quảng cáo **không** được gán nhãn `person`, còn cầu thủ/thủ môn/trọng tài và một số HLV đứng trong khu kỹ thuật **có** được gán nhãn `person` (nguồn False Positive biên cần theo dõi ở Error Analysis).

#### 5. Hàm ý kỹ thuật cho Layer 6.4 (Preprocessing) & Layer 7.1 (Model Selection — chưa chốt model)

- **Cho Layer 6.4 (Data Preprocessing):**
  - Giữ nguyên split gốc theo trận (đã kiểm chứng 0 leakage); chỉ áp dụng `exclude_list.txt` loại `10` ảnh trùng MD5 trên `train`, giữ nguyên `valid` (`2,726`) và `test` (`2,692`).
  - Với augmentation cho `train`: tránh các phép thu nhỏ mạnh (`scale_min` quá thấp), Random Erasing/CutOut lớn hoặc Mosaic giảm mạnh độ phân giải bóng mà không lọc diện tích box; đảm bảo giữ quy tắc chỉ xóa box khi quá 50% diện tích ra ngoài khung.
- **Cho Layer 7.1 (Model Selection trên Google Colab — chưa chốt model):**
  - **Độ phân giải & kiến trúc bắt vật nhỏ là nút thắt số 1:** dữ liệu chứng minh `imgsz=640` với head P3 (stride 8) sẽ mất tín hiệu trên ~60% quả bóng. Khi so sánh các ứng viên trên Validation ở Colab, cần đánh giá có hệ thống trục: **(i) `imgsz` cao (`960`–`1280`)**, **(ii) bổ sung head độ phân giải cao `P2` (stride 4)** hoặc **detector phù hợp vật nhỏ / transformer-based (RT-DETR, RF-DETR, họ YOLO hiện đại)**, và **(iii) cân nhắc inference slicing (SAHI) nếu cần**.
  - **Bắt buộc Class-Aware NMS** (đối với kiến trúc dùng NMS) vì `47.32%` bóng chồng lấn với `person` (`15.93%` nằm gọn trong box `person`).
  - **Tập trung đánh giá & Error Analysis theo slice** nhờ `modeling/experiments/eda/image_tags.csv` (tách riêng `ball_size_bin = tiny/small/medium/large`, `ball_overlaps_person`, `person_count_bin`, `is_replay`, `resolution`).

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

- **Chia tập:** dùng nguyên split gốc (`14,368` / `2,726` / `2,692`, đã kiểm chứng 0 rò rỉ theo trận và 0 trùng ảnh chéo split). Trên `train`, áp dụng `modeling/data/interim/exclude_list.txt` để loại `10` bản sao trùng MD5 (còn `14,358` ảnh duy nhất); giữ nguyên `valid` (`2,726`) và `test` (`2,692`), Test chỉ chấm 1 lần cuối.
- **Resize / letterbox:** do framework xử lý khi train và suy luận. Dựa trên EDA mục 6.3, kích thước đầu vào là siêu tham số trọng yếu cần thí nghiệm ở bước huấn luyện (`640` chỉ làm mốc baseline; ưu tiên thử `960`–`1280`), **chưa chốt ở đây**.
- **Normalize:** do framework xử lý theo model được chọn.
- **Augmentation:** chưa chốt; chỉ áp dụng cho train, không áp cho val/test. Từ kết quả EDA (`ball` median `16.8 px`, `47.3%` chồng lấn `person`), cần kiểm soát chặt các phép crop, scale-down, mosaic và cutout để không làm biến mất box `ball`.
- **Class mapping:** không cần, dữ liệu đã có sẵn 2 class (`0: ball`, `1: person`).
- **File cấu hình dataset:** `modeling/configs/data.yaml` (sẽ tạo ở bước triển khai 6.4, dùng đường dẫn relative POSIX qua `paths.py` để chạy đồng nhất trên Local và Google Colab/Drive).

### Nội dung kỹ thuật

- **Input:** `modeling/data/raw/SoccerNet_v3_H250/`, `modeling/data/interim/exclude_list.txt`, `modeling/experiments/eda/summary.json`.
- **Output (kế hoạch bước tiếp theo):** danh sách train đã lọc trùng (dạng file list `.txt` hoặc symlink tại `modeling/data/processed/`, không nhân bản 2.5 GB ảnh) và `modeling/configs/data.yaml`.
