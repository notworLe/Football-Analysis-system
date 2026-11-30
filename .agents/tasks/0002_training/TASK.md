nối tiếp REPORT.md

## 7. Model Engineering Layer

> Quy ước: số metric chỉ ghi sau khi chạy thật. Chỗ chưa kiểm chứng được đánh dấu **[cần kiểm]**.

### 7.1 Model Selection

**Đánh giá mức phù hợp của pretrained với dataset (dựa trên EDA 6.3):**

| Câu hỏi                     | Kết luận                                                                                                                                                                          | Căn cứ            |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------- |
| Pretrained COCO có phù hợp? | Có. COCO có sẵn `person` và `sports ball`, đúng 2 class của dữ liệu                                                                                                               | Class mapping 6.4 |
| Có gap scale không?         | **Có, ở ball.** Ball median 16.8 px; ở imgsz 640 có 59.48% ball dưới 8 px (dưới stride P3). Person lớn hơn nhiều (cao median 10.5% chiều cao ảnh) nên gap nhỏ                     | EDA 6.3 mục 3, 4  |
| Có gap domain không?        | Có. Dữ liệu là bóng đá truyền hình long-shot 2014–2017, thiên về pha hành động, 39.2% là replay. COCO không đặc thù như vậy                                                       | 6.1.2             |
| Có data leakage không?      | Giữa các split thì không (0 trận rò rỉ, 0 ảnh trùng chéo split). Trong train còn frame replay cùng một pha nên mẫu độc lập ít hơn 14,358, nhưng không gây leakage sang valid/test | Audit 6.2         |

**Baseline (E0) và lý do chọn:** `yolo26n.pt` (COCO, chưa train thêm), imgsz 640.

- Là mốc thấp nhất để biết fine-tune đem lại bao nhiêu. Model n nhỏ, chạy nhanh trên Colab, hợp với ràng buộc GPU hạn chế.
- YOLO26 là họ mới nhất của Ultralytics (phát hành 01/2026), có STAL (gán nhãn ưu tiên vật nhỏ) và ProgLoss. Đó là mô tả của tác giả, chưa có số đo trên bóng đá, nên chỉ là cơ sở để thử, chưa phải bằng chứng.
- Khi chấm E0 phải ánh xạ class COCO → dataset (`person` → 1, `sports ball` → 0) và ghi rõ cách ánh xạ.

**Backbone:** dùng backbone có sẵn của yolo26, không tự thay. Mục đích: học đặc trưng tổng quát từ COCO rồi tinh chỉnh toàn mạng. Gap scale xử lý bằng tăng imgsz và head P2, không phải đổi backbone. Việc freeze backbone chưa có căn cứ nên chưa đưa vào kế hoạch.

**Loss**

|       |                                                                                                                                        |
| ----- | -------------------------------------------------------------------------------------------------------------------------------------- |
| What  | Loss tích hợp sẵn của YOLO26: hồi quy box (không còn DFL), phân loại class, kèm ProgLoss và STAL                                       |
| Why   | Không tự viết loss. Loss đi cùng kiến trúc và checkpoint, đổi thì pretrained kém phù hợp. STAL nhắm vào vật nhỏ, trùng vấn đề của ball |
| Which | Thư viện `ultralytics`. Công thức chi tiết **[cần kiểm]** trong source/tài liệu trước khi viết vào báo cáo                             |

**Optimizer**

|       |                                                                                                                                                                                          |
| ----- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| What  | `optimizer=auto` (mặc định): Ultralytics chọn MuSGD cho run dài (trên 10,000 iteration), AdamW cho run ngắn. MuSGD là SGD kết hợp cập nhật kiểu Muon                                     |
| Why   | MuSGD là optimizer YOLO26 được train bằng; fine-tune bằng mặc định là baseline mạnh theo hướng dẫn của Ultralytics                                                                       |
| Which | `ultralytics`. **Đặt `optimizer=MuSGD` tường minh cho mọi run chính** để không lẫn MuSGD và AdamW khi số iteration khác nhau. Smoke test ngắn sẽ tự chọn AdamW, đừng so số với run chính |

**Scheduler**

|       |                                                                                                                                                         |
| ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| What  | Mặc định của Ultralytics: warmup rồi giảm lr tuyến tính từ `lr0` xuống `lr0 × lrf`. Có tùy chọn `cos_lr`                                                |
| Why   | Giữ mặc định, không tune, để mỗi run chỉ khác đúng yếu tố đang thử. Chỉ cân nhắc `cos_lr` sau khi có đường cong train                                   |
| Which | `ultralytics`. **[cần kiểm]** giá trị mặc định `lr0`, `lrf`, `warmup_epochs` theo phiên bản cài: đọc `args.yaml` mà mỗi run tự lưu rồi chép vào báo cáo |

- **Input:** `data/processed/` (train đã loại 10 bản sao), `configs/data.yaml`, ràng buộc ở Layer 2.
- **Output:** `configs/train_<run_name>.yaml`.
- **Description:** Baseline là yolo26n COCO ở 640. Cấu hình ban đầu giữ mặc định Ultralytics; chỉ đổi từng yếu tố theo quy trình 7.1.2.

---

### 7.1.2 Experiments Management

**Nguyên tắc:** chạy lặp có điều kiện, không chạy full cả loạt. Mỗi vòng: chạy → đánh giá trên Validation → error analysis → chọn run tiếp theo theo loại lỗi. Mỗi run chỉ đổi **một** yếu tố; cùng seed, cùng split, cùng cách đánh giá.

**Danh sách cấu hình ứng viên** (thứ tự chạy do kết quả quyết định, không cố định):

| Run | Model                                | imgsz | Yếu tố đổi         | Câu hỏi trả lời                   |
| --- | ------------------------------------ | ----- | ------------------ | --------------------------------- |
| E0  | yolo26n.pt, không train              | 640   | (baseline)         | COCO sẵn làm được bao nhiêu?      |
| E1  | yolo26n fine-tune                    | 640   | train trên dataset | Fine-tune giúp bao nhiêu?         |
| E2  | yolo26n fine-tune                    | 1280  | imgsz              | imgsz có cứu ball không?          |
| E3  | yolo26n-p2 fine-tune                 | 1280  | head P2            | P2 thêm được gì so với E2?        |
| E4  | yolo26s fine-tune                    | 1280  | model lớn hơn      | Model lớn hơn có giúp ball?       |
| E5  | run tốt nhất, chỉnh `scale`/`mosaic` | 1280  | augmentation       | Augmentation có làm mất ball nhỏ? |

**Quy trình lặp:**

| Bước | Việc                                                      | Ghi chú                                                   |
| ---- | --------------------------------------------------------- | --------------------------------------------------------- |
| 0    | Smoke test (agent chạy): vài chục ảnh, 1–2 epoch          | Chắc pipeline, `data.yaml`, đường dẫn, đánh giá không lỗi |
| 1    | E0 chỉ đánh giá; E1 train full ở 640                      | E0 chốt ngưỡng mục tiêu (Layer 2)                         |
| 2    | E2 train full, đánh giá và error analysis trên Validation | Slice theo `image_tags.csv`                               |
| 3    | Chọn run tiếp theo theo loại lỗi (bảng dưới)              | Ghi vào `experiment.md`                                   |
| 4    | Lặp bước 3 đến khi đạt mục tiêu hoặc hết GPU              |                                                           |
| 5    | Chốt model, chấm Test **1 lần**                           | Không tune lại sau khi xem Test                           |

**Chọn run tiếp theo theo lỗi:**

| Lỗi thấy trên Validation                   | Hướng thử                                                           |
| ------------------------------------------ | ------------------------------------------------------------------- |
| Ball nhỏ vẫn bị bỏ sót                     | E3 (P2) hoặc E4 (model lớn hơn)                                     |
| Ball dính người kém                        | Tăng imgsz ít giúp; xem E5 (augmentation) hoặc tiling khi inference |
| Báo nhầm ball nhiều trên ảnh không có ball | Chỉnh ngưỡng conf trên Validation, xem lại mẫu âm                   |
| Replay kém hơn live rõ rệt                 | Báo cáo riêng, thử train chỉ live                                   |
| Ball ở rìa khung kém                       | Đủ mẫu mới kết luận (rìa chỉ 0.70% ball)                            |

**Pilot để tiết kiệm GPU:** với cấu hình chưa chắc có ích (P2, model s, augmentation), chạy bản ngắn trước (`fraction` khoảng 0.2–0.3, ít epoch). Bản ngắn chỉ để loại cấu hình tệ, **không** dùng so số tuyệt đối với run full. Cấu hình có tín hiệu tốt mới chạy full.

**Ghi chú để so sánh công bằng:**

- **Batch size:** imgsz 1280 tốn VRAM nên batch phải giảm. Cố định cùng batch cho E1–E5 (hoặc cùng batch danh nghĩa qua `nbs` **[cần kiểm]**); tránh `batch=-1` vì mỗi run ra một batch khác.
- **E3:** khởi tạo bằng `YOLO("yolo26n-p2.yaml").load("yolo26n.pt")` vì không có weights P2 chính chủ **[cần kiểm cú pháp theo phiên bản]**. Đọc log `Transferred X/Y items`; nếu X thấp thì run không đại diện cho P2.
- **Early stopping:** đặt cùng `patience` cho mọi run (ý kiến: 10–20) và ghi lại. Early stopping dựa trên fitness (xem mục "Chọn checkpoint"), vốn nhiễu vì val ball ít mẫu, nên không đặt `patience` quá chặt.
- **Giữ cố định giữa các run (trừ yếu tố đang thử):** batch, `patience`, seed, `optimizer=MuSGD`, `lr0`/`lrf`/`warmup_epochs` mặc định, `save_period`, `val=True`.
- **Overfit gián tiếp trên Validation:** lặp nhiều vòng chỉnh theo valid sẽ làm valid kém tin cậy dần; vì vậy Test chỉ chấm 1 lần cuối.

**Đánh giá trên Validation (mọi run):**

- AP, Precision, Recall của ball và person riêng; mAP@0.5 và mAP@0.5:0.95.
- Recall ball theo khoảng cách tâm (ghi rõ bán kính r; chọn ngưỡng conf trên Validation).
- Số ball báo nhầm mỗi ảnh trên nhóm 21.7% ảnh không có ball.
- Slice theo `image_tags.csv`: kích thước ball, ball cô lập vs dính người, live vs replay, giữa vs rìa, 720p vs 1080p; ghi N mỗi nhóm, nhóm quá ít mẫu thì không kết luận.
- Không bật `agnostic_nms=True` (47.3% ball chồng lấn person).

**Chọn checkpoint (không chỉ tin `best.pt` mặc định):**

- Ultralytics chọn `best.pt` theo _fitness_, mặc định là tổ hợp mAP@0.5 (trọng số nhỏ) và mAP@0.5:0.95 (trọng số lớn), trung bình trên cả 2 class **[cần kiểm công thức theo phiên bản]**. Recall và precision không nằm trong công thức.
- Hệ quả: person dễ và điểm cao nên chi phối fitness; ball bị trung bình hóa; mAP@0.5:0.95 rất khắt khe với ball nhỏ. `best.pt` mặc định vì vậy chưa chắc là checkpoint tốt nhất cho ball.
- Cách làm: lưu thêm checkpoint theo chu kỳ bằng `save_period` (ví dụ 5) **[cần kiểm tên tham số]**, rồi chạy đánh giá trên Validation cho từng ứng viên (`best.pt`, `last.pt` và các checkpoint theo chu kỳ).
- Thứ tự ưu tiên khi chọn:
  1. Recall ball theo khoảng cách tâm và AP@0.5 của ball ở mức precision chấp nhận được, kèm số ball báo nhầm mỗi ảnh trên nhóm không có ball.
  2. AP@0.5:0.95 của ball (độ khít box).
  3. AP person không tụt đáng kể so với các run khác.
- Chọn checkpoint và ngưỡng conf **chỉ trên Validation**, không dùng Test.
- Nếu vẫn chưa đủ, mới cân nhắc callback hoặc sửa hàm fitness để ưu tiên ball (chưa kiểm cách làm trong phiên bản hiện tại).

**Cấu trúc mỗi run:**

```text
experiments/runs/<run_name>/
├── monitor/      # results.csv, loss, metric, biểu đồ quan sát quá trình train
├── val_eval/     # evaluate best weight trên valid (theo class, theo slice)
└── weights/      # best.pt, last.pt (hỗ trợ resume), checkpoint theo chu kỳ (save_period)
```

**Nhật ký mỗi vòng** (ghi vào `docs/pipelines/experiment.md`): run nào, đổi gì, lỗi thấy được, lý do chọn run tiếp theo, số liệu (chỉ sau khi chạy thật).

---

### 7.2 Training

> **Ràng buộc:** full training do **kỹ sư chạy** trên Colab (có progress bar log, hỗ trợ resume). Agent chỉ chạy smoke test hoặc normal test ngắn theo [`TESTING.md`](TESTING.md).

Theo dõi: loss, task metric (AP/recall từng class), GPU utilization, learning rate.

- **Input:** `configs/train_<run_name>.yaml` + `data/processed/`.
- **Output:** Candidate Model tại `experiments/runs/<run_name>/weights/`.
- **Description:** Ghi lệnh chạy, phần cứng (GPU, VRAM), phiên bản `ultralytics`, seed, `args.yaml`, thời gian mỗi epoch. Đặt `save_period` để có nhiều checkpoint ứng viên và `patience` rộng (10–20). Ước thời gian trước bằng cách train 1 epoch với `fraction=0.1` rồi nhân 10. Trên Colab, chép dữ liệu về SSD tạm `/content/data` thay vì đọc từ Drive.

---

### 7.3 Training Monitoring

Theo dõi train loss, validation loss, learning rate, GPU memory, throughput.

Dấu hiệu cần chú ý:

- Val loss tăng trong khi train loss giảm: overfit.
- Recall ball dao động mạnh giữa các epoch: val ball chỉ 2,205 box, nên nhìn xu hướng thay vì từng epoch.
- NaN hoặc loss nổ: giảm `lr0`.
- GPU utilization thấp: nghẽn đọc dữ liệu (thường do đọc từ Drive).

- **Input:** `experiments/runs/<run_name>/monitor/`.
- **Output:** Monitoring summary / plots.
- **Description:** Xu hướng hội tụ và bất thường của từng run; số liệu chỉ ghi sau khi chạy thật.

---

Tổng hợp so sánh các run tại `docs/pipelines/experiment.md`.
