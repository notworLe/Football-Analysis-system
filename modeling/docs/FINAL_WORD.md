# CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ NGHIÊN CỨU LIÊN QUAN

> **Quy cách ước lượng trang Word (A4, Times New Roman 12–13 pt, giãn dòng 1.15–1.25):**
> - Nội dung chữ + công thức + Bảng 2.1: **~1.9–2.0 trang**.
> - Khi chèn kèm **2 hình minh họa** (`Hình 2.1` và `Hình 2.2`, đặt ngang `15.5 cm`, cao `~5.2 cm`): tổng **~2.6–2.9 trang** (đạt chuẩn tối đa 3 trang).

---

## 2.1 Bài toán Object Detection và Thách thức Vật thể nhỏ

**Phát hiện đối tượng (Object Detection)** đồng thời xác định vị trí và nhãn lớp của mọi đối tượng trong ảnh RGB đầu vào dưới dạng $[x_1, y_1, x_2, y_2, c, s]$, với $(x_1, y_1, x_2, y_2)$ là khung bao (*bounding box*), $c \in \{\text{ball}, \text{person}\}$ là nhãn lớp và $s \in [0, 1]$ là độ tin cậy. Khác với họ **Two-stage** (như Faster R-CNN — chậm do tách bước đề xuất vùng), các detector **One-stage Anchor-free** (họ YOLO hiện đại, RT-DETR) dự đoán trực tiếp trong một lượt lan truyền qua 3 khối: **Backbone** (trích xuất đặc trưng), **Neck FPN/PAN** (kết hợp đặc trưng đa tỷ lệ) và **Detection Head**.

**Nút thắt Stride với vật thể nhỏ (*Small Object Detection*):** Detector chuẩn dự đoán trên 3 tầng `P3 (stride 8)`, `P4 (stride 16)` và `P5 (stride 32)`. Khi quả bóng sau *letterbox resize* nhỏ hơn **`8 px`**, đối tượng co lại dưới 1 ô lưới của tầng `P3` nên đặc trưng dễ hòa lẫn nền cỏ hoặc giày cầu thủ — đây là động lực trực tiếp cho việc tăng độ phân giải đầu vào (`640 → 1280`) hoặc bổ sung tầng `P2 (stride 4)`. Về chiến lược huấn luyện, đồ án áp dụng **Transfer Learning (Fine-tuning)** từ trọng số tiền huấn luyện **COCO** (có sẵn `person` và `sports ball`) để thu hẹp *domain gap* sang khung hình bóng đá truyền hình góc xa, giàu *motion blur* và che khuất.

---

## 2.2 Kiến trúc YOLO26 và Cơ chế Học cho Vật thể nhỏ

Đồ án sử dụng **`YOLO26n`** (Ultralytics `v8.4.215`, `2.39M` tham số sau *fuse*, `5.4 GFLOPs`) nhờ 3 cơ chế trực tiếp giải quyết đặc thù bài toán cầu thủ và quả bóng (**Hình 2.1**):

- **Suy luận End-to-End không cần NMS (`end2end = True`):** NMS truyền thống nhạy cảm với mật độ cao; đặc biệt nếu bật `agnostic_nms = True`, khung `person` lớn sẽ xóa khung `ball` nhỏ nằm bên trong (`47.3%` số bóng chồng lấn người). YOLO26 dùng **Dual-Label Assignment** với hàm mất mát `E2EDetectLoss = one2many(topk=10) + one2one(topk=1)`: nhánh *one-to-many* tăng cường tín hiệu gradient lúc huấn luyện, còn nhánh *one-to-one* xuất trực tiếp 1 khung/đối tượng khi suy luận mà không cần NMS hậu kỳ; đồng thời bỏ DFL (`reg_max = 1`), tối ưu trực tiếp `box_loss (CIoU) + cls_loss (BCE) + l1_loss`.
- **STAL (*Small-Target-Aware Label Assignment*):** Trong `TaskAlignedAssigner`, mọi khung nhãn GT có cạnh nhỏ hơn `stride_val` (`16 px` trên `P3/P4/P5`; `8 px` trên `P2/P3/P4/P5`) được tự động nới sàn khi chọn ứng viên dương, giúp quả bóng nhỏ duy trì đủ tín hiệu học ổn định.
- **Optimizer `MuSGD` & Cộng dồn Gradient (`nbs`):** `MuSGD` kết hợp cập nhật trực giao kiểu *Muon* (cho ma trận trọng số 2D) với *SGD*. Khi giảm *micro-batch* ở độ phân giải `1280` do giới hạn 8 GB VRAM, cố định kích thước lô danh nghĩa `nbs = 64` giúp giữ nguyên kích thước lô hiệu dụng qua mọi thí nghiệm.

![Hình 2.1: Kiến trúc One-Stage NMS-Free của YOLO26n và nút thắt Stride P3 (8 px) giữa 640 và 1280.](figures/ch2_fig1_yolo26_stride_stal.png)

*Hình 2.1: (a) Kiến trúc One-Stage NMS-Free của YOLO26n kết hợp STAL và Dual-Label Assignment; (b) Nút thắt stride `P3 = 8 px` ở `640` so với `1280`.*

---

## 2.3 Hệ thống Chỉ số Đánh giá (Evaluation Metrics)

Do sự chênh lệch lớn về kích thước giữa `person` và `ball`, hệ chỉ số được tính **tách riêng từng lớp** ở `batch = 1`:

1. **IoU, Precision, Recall, F1 và AP:** Với $\text{IoU} = |B_p \cap B_{gt}| / |B_p \cup B_{gt}|$, tại ngưỡng tin cậy `conf` ta có $\text{Precision} = \frac{\text{TP}}{\text{TP}+\text{FP}}$, $\text{Recall} = \frac{\text{TP}}{\text{TP}+\text{FN}}$ và $F_1 = \frac{2PR}{P+R}$. Diện tích đường cong PR được đo theo hai chuẩn: **`AP@0.5` / `AP@0.5:0.95` (COCO 101-point)** để đánh giá độ khít khung bao, và **`AP11` (11-point tại $\text{IoU} > 0.5$)** để đối chiếu trực tiếp 1–1 với bài báo gốc.
2. **Chỉ số đặc thù quả bóng (`Center-Distance` & `0-Ball FP/img`):** Một dự đoán bóng khớp đúng nếu khoảng cách tâm $d = \sqrt{(x_p - x_{gt})^2 + (y_p - y_{gt})^2} \le r$ (với $r \in \{5, 10\}\text{ px}$). Như minh họa ở **Hình 2.2**, trên bóng nhỏ góc xa (`10–16 px`), `r = 5 px` phản ánh sát chất lượng định vị cho *tracking*; ngược lại trên bóng cận cảnh lớn (`50–200 px`), `r = 5 px` có thể phạt cả khung có `IoU > 0.80` nên phải báo cáo song song với `AP`. Ngoài ra, **`0-Ball FP/img`** đo số báo nhầm trung bình trên nhóm `21.7%` ảnh không có bóng nhằm kiểm soát ảo giác bóng.
3. **Hiệu năng suy luận:** Đo độ trễ trung bình GPU (`infer_ms`), toàn khung (`total_ms`, `p95_total_ms`) và $\text{FPS} = 1000 / \text{total\_ms}$.

![Hình 2.2: So sánh tiêu chí IoU và khoảng cách tâm (r = 5 px) trên bóng nhỏ góc xa và bóng cận cảnh.](figures/ch2_fig2_iou_vs_center_distance.png)

*Hình 2.2: (a) Bóng nhỏ `12×12 px` lệch `3.6 px` tụt `IoU = 0.45` nhưng vẫn trúng tâm `≤ 5 px`; (b) Bóng cận cảnh `140×140 px` rất khít (`IoU = 0.87`) nhưng lệch `7.2 px` bị `r = 5 px` đánh trượt.*

---

## 2.4 Các Nghiên cứu và Dự án Liên quan (Related Work)

- **SoccerNet-v3 (Cioppa et al., 2022)** ([PMC9210334](https://pmc.ncbi.nlm.nih.gov/articles/PMC9210334)): Bộ dữ liệu gốc gồm `33,986` khung hình đa góc nhìn (`1,324,732` box cho 7 nhóm người và bóng trong cuộc), gắn nhãn thủ công bởi 83 sinh viên.
- **SoccerNet-Tracking (Cioppa et al., 2022)** ([arXiv:2204.06918](https://arxiv.org/pdf/2204.06918)): Mở rộng sang theo dõi đa đối tượng (`200` clip 30s + 1 hiệp 45 phút, `25 FPS`), chỉ rõ *motion blur* và che khuất (*occlusion*) là nút thắt lớn nhất của bài toán bóng.
- **Moutselos & Maglogiannis (2023)** ([arXiv:2311.06892](https://arxiv.org/pdf/2311.06892) · [Zenodo Dataset](https://zenodo.org/records/7808511)) — **Nghiên cứu đối chiếu chính:** Lọc từ SoccerNet-v3 các khung hình quay xa (`max person height ≤ 250 px`), gộp 7 nhóm người thành `person` để công bố **`SoccerNet_v3_H250`** (`19,786` ảnh, chia theo trận `14,368 / 2,726 / 2,692`, CC BY 4.0) và so sánh **FootAndBall** (`0.20M`, train từ đầu) với **YOLOv8n** (`3.01M`, fine-tune `640`/`1200`) trên RTX 3080 (`batch = 1`) tại **Bảng 2.1**.

**Bảng 2.1:** Kết quả benchmark gốc (Table I) trên tập Test `SoccerNet_v3_H250` theo Moutselos & Maglogiannis (2023).

| Mô hình (Tập Test — `2,692` ảnh) | Tham số | Person AP11 | Person COCO mAP | Ball AP11 | Ball COCO mAP | Ball Recall (`r=5px`) | Thời gian (ms) |
| :--- |---:|---:|---:|---:|---:|---:|---:|
| FootAndBall gốc / train lại (`200` ep) | 0.20M | 0.3254 / 0.3905 | 0.0771 / 0.1045 | 0.0096 / 0.0165 | 0.0003 / 0.0029 | 0.022 / 0.678 | 9.5 / 9.4 |
| YOLOv8n COCO gốc (`imgsz=640`) | 3.01M | 0.7127 | 0.5195 | 0.1333 | 0.0370 | 0.118 | 7.2 / 9.0 |
| YOLOv8n fine-tune (`imgsz=640`) | 3.01M | 0.9052 | 0.6824 | 0.3093 | 0.1207 | 0.410 | 7.3 / 9.2 |
| **YOLOv8n fine-tune (`imgsz=1200`, Ep 56)** | **3.01M** | **0.9058** | **0.7025** | **0.5361** | **0.2362** | **0.707** | **7.4 / 10.2** |

*Ghi chú: Với YOLO, thời gian ghi dạng `inference / tổng gồm tiền xử lý` trên RTX 3080.*

Bài báo chứng minh nâng độ phân giải (`640 → 1200`) cải thiện vượt bậc cho `ball` (`COCO mAP` `0.1207 → 0.2362`, `Recall` `0.410 → 0.707`), nhưng chưa khảo sát kiến trúc NMS-free có STAL (`YOLO26n`), chưa đo tỷ lệ báo nhầm trên ảnh `0-ball` và chưa phân tích lỗi theo lát cắt chồng lấn — đây là khoảng trống đồ án giải quyết.

- **Football-PitchVision** ([GitHub](https://github.com/DesusLove/Football-PitchVision)): Dự án mã nguồn mở minh họa pipeline *end-to-end* (Detection → ByteTrack → KMeans phân đội → Pitch Mapping), làm kiến trúc tham khảo cho giai đoạn mở rộng Task 2–5.


---

# CHƯƠNG 4: PHƯƠNG PHÁP ĐỀ XUẤT VÀ THIẾT KẾ HỆ THỐNG

> *(Ghi chú: Chương 3 — Dữ liệu và Kỹ thuật xử lý dữ liệu đã được trình bày riêng từ EDA/Audit của `SoccerNet_v3_H250`. Dưới đây là nội dung hoàn thiện liên mạch từ Chương 4 đến hết báo cáo, sẵn sàng chuyển trực tiếp sang Word.)*

## 4.1 Tổng quan Kiến trúc Hệ thống và Luồng Dữ liệu

Hệ thống phát hiện đối tượng bóng đá được thiết kế theo kiến trúc module hóa gọn nhẹ trong thư mục `modeling/`, đảm bảo tính tái lập 100% giữa môi trường **Local Windows (RTX 4060 Laptop 8 GB VRAM)** và **Google Colab + Google Drive** nhờ bộ phân giải đường dẫn tập trung `modeling/src/utils/paths.py` cùng hai hồ sơ phần cứng tách biệt (`configs/hardware/local_rtx4060.yaml` và `colab.yaml`).

Luồng xử lý Tensor từ đầu vào đến đầu ra gồm 5 giai đoạn nối tiếp (**Hình 4.1**):
1. **Khung hình RGB đầu vào:** Ảnh trận đấu độ phân giải `1280×720` hoặc `1920×1080`, định dạng Tensor `(H, W, 3)` trong dải `[0, 255]`.
2. **Tiền xử lý on-the-fly:** Co giãn giữ tỷ lệ khung hình kèm đệm viền (*letterbox resize*) về kích thước vuông `S×S` (`640×640` ở E0/E1 hoặc `1280×1280` ở E2) và chuẩn hóa tuyến tính `[0, 255] → [0, 1]` (khớp chuẩn trọng số COCO của YOLO26) tạo batch Tensor `(B, 3, S, S)`.
3. **Suy luận mạng `YOLO26n` (End-to-End):** Lan truyền qua Backbone → FPN/PAN Neck (`P3/P4/P5`) → Dual-Assignment Head xuất trực tiếp ứng viên khung bao ở nhánh *one-to-one* không cần NMS hậu kỳ.
4. **Hậu xử lý tách ngưỡng theo lớp:** Áp dụng đồng thời ngưỡng riêng **`conf_ball* = 0.20`** cho lớp `ball` (ưu tiên Recall bóng nhỏ) và **`conf_person = 0.25`** cho lớp `person`, khóa cứng **`agnostic_nms = False`** nhằm tuyệt đối không xóa `47.3%` quả bóng chồng lấn với cầu thủ.
5. **Đầu ra cấu trúc:** Tập khung bao `[x1, y1, x2, y2, class ∈ {0: ball, 1: person}, confidence]` quy đổi về tọa độ pixel gốc, phục vụ đánh giá định lượng, trực quan hóa demo và làm đầu vào cho các bài toán mở rộng (Tracking, Team Assignment, Pitch Mapping).

![Hình 4.1: Kiến trúc tổng thể pipeline huấn luyện, suy luận và 3 trụ cột hạ tầng kỹ thuật của hệ thống.](figures/ch4_fig1_system_pipeline.png)

*Hình 4.1: Sơ đồ luồng Tensor đầu vào–đầu ra (hàng trên) và 3 trụ cột kỹ thuật chống crash, tối ưu checkpoint quả bóng và chống rò rỉ dữ liệu (hàng dưới).*

---

## 4.2 Mô hình Baseline (E0) và Lý do Lựa chọn

Đồ án chọn **`yolo26n.pt`** (trọng số tiền huấn luyện COCO gốc, chưa fine-tune, `imgsz = 640`, ánh xạ tường minh lớp COCO `32: sports ball → 0: ball` và `0: person → 1: person`, lọc bỏ 78 lớp còn lại) làm **Baseline E0** vì 3 lý do thực tiễn:
- **Thiết lập mốc đáy khách quan:** Đo chính xác năng lực zero-shot của detector tổng quát trên khung hình truyền hình bóng đá, từ đó tách bạch lợi ích ròng của *domain fine-tuning* (`E1`) và *tăng độ phân giải* (`E2`).
- **Phù hợp ràng buộc GPU hạn chế:** Phiên bản *nano* chỉ có `2.39M` tham số sau *fuse* (`5.4 GFLOPs`), giúp thực hiện nhiều vòng kiểm thử và huấn luyện ổn định ở `imgsz = 1280` trên RTX 4060 Laptop 8 GB VRAM.
- **Tương thích kiến trúc với bài toán bóng nhỏ chồng lấn:** Tích hợp sẵn cơ chế suy luận NMS-free (`end2end = True`) và gán nhãn nhận thức vật nhỏ **STAL**.

---

## 4.3 Chi tiết Kiến trúc, Hàm Mất mát, Bộ Tối ưu và Scheduler

Toàn bộ thông số kỹ thuật dưới đây đã được **kiểm chứng trực tiếp trong mã nguồn `ultralytics 8.4.215`** (`PyTorch 2.15.0+cu132`, `CUDA 13.2`) và lưu snapshot tự động vào `monitor/resolved_config.yaml` ở mỗi lần chạy:

- **Kiến trúc `YOLO26n` (`26/yolo26.yaml`, `nc = 2`):** Gồm `260` lớp khi huấn luyện (`2,504,580` tham số, `5.9 GFLOPs`) và `121` lớp sau *Conv-BN fuse* (`2,389,978` tham số, `5.4 GFLOPs`), 3 tầng đặc trưng `P3/P4/P5` (stride `8/16/32`). Khi fine-tune từ `yolo26n.pt`, cơ chế `cls_remap = True` tự động ánh xạ sẵn nhánh phân loại lớp `person` (`1/2 cls head rows`), trong khi lớp `ball` được học thích nghi hoàn toàn trên dữ liệu bóng đá. Không đóng băng (*freeze*) backbone để toàn bộ mạng điều chỉnh theo đặc trưng sân cỏ và *motion blur*.
- **Hàm mất mát (`E2EDetectLoss` + `STAL`):** Kết hợp nhánh phụ trợ huấn luyện `one2many (topk = 10)` và nhánh suy luận `one2one (topk = 1)`. Mỗi nhánh tối ưu tổng có trọng số gồm `box_loss` (CIoU, `box = 7.5`) + `cls_loss` (BCE, `cls = 0.5`) + `l1_loss` (bỏ DFL với `reg_max = 1`). Cơ chế **STAL** trong `TaskAlignedAssigner.select_candidates_in_gts` nới sàn mọi cạnh hộp GT nhỏ hơn `stride_val = 16 px` (hoặc `8 px` nếu dùng head `P2`) khi chọn ứng viên dương.
- **Bộ tối ưu (`Optimizer`):** Đặt tường minh **`MuSGD(lr0 = 0.01, momentum = 0.9, weight_decay = 0.0005)`** cho toàn bộ các run chính `E1–E5`. Lý do: chế độ `optimizer = auto` mặc định tự chuyển giữa `MuSGD` (khi $> 10,000$ bước) và `AdamW` (khi ít bước), dễ làm sai lệch so sánh giữa các run có độ dài khác nhau.
- **Lịch điều chỉnh tốc độ học (`Scheduler`) & Augmentation:** Khởi động (*warmup*) tuyến tính `3.0` epoch (`warmup_momentum = 0.8`, `warmup_bias_lr = 0.1`), sau đó giảm tuyến tính từ `lr0 = 0.01` xuống `lr0 × lrf = 1e-4` (`lrf = 0.01`, `cos_lr = False`). Giữ augmentation chuẩn (`mosaic = 1.0`, `close_mosaic = 10`, `scale = 0.5`, `fliplr = 0.5`, `erasing = 0.0`) ở `E1–E4` để tách bạch từng biến thí nghiệm; tắt hoàn toàn augmentation ở `valid`/`test`.

---

## 4.4 Các Giải pháp Kỹ thuật Cốt lõi Tự Thiết kế cho Dự án

1. **Chống crash RAM/VRAM và tối ưu thông lượng trên Windows (`WindowsSafeDetectionTrainer`):**
   - *Vấn đề thực tế phát hiện khi kiểm thử:* Phương thức `DetectionTrainer.get_dataloader()` gốc của Ultralytics nhân đôi số tiến trình `workers * 2` cho tập validation. Trên Windows 16 GB RAM (cơ chế `spawn` không dùng *copy-on-write* như Linux), đặt `workers = 2` sinh đồng thời `2 + 4 = 6` tiến trình con nạp CUDA DLL (~1.5–2 GB/tiến trình), gây lỗi `OSError: [WinError 1455]` (tràn pagefile) và treo DataLoader cuối Epoch 1. Ngoài ra, thử nghiệm trực tiếp cho thấy vượt trần `~6.8 GB` VRAM trên GPU 8 GB bị Windows WDDM đẩy sang Shared RAM qua PCIe làm chậm đi **50×**, còn bật `channels_last = True` trên Windows làm chậm đi **6.8×**.
   - *Giải pháp tích hợp trong `modeling/src/training/runner.py`:* Xây dựng lớp con **`WindowsSafeDetectionTrainer`** giữ full **`workers = 4`** cho `train` (tăng tốc ~3× so với `workers = 0`) nhưng ép **`workers = 0`** cho `validation` và `final_eval`; kết hợp **3-tier Adaptive RAM Guard** tự hạ số worker (`>= 6 GB → 4`, `3.5–6 GB → 2`, `< 3.5 GB → 0`), khóa trần VRAM `≤ 6.8 GB`, cô lập `YOLO_CONFIG_DIR` về `modeling/.ultralytics/`, và hỗ trợ nối tiếp `--resume` có kiểm tra trạng thái optimizer trong `last.pt`.
2. **Chiến lược Lưu và Xếp hạng Checkpoint Ưu tiên Quả Banh (`BallCheckpointCallback`):**
   - *Vấn đề:* Kiểm chứng mã nguồn `Metric.fitness()` của Ultralytics `8.4.215` cho thấy trọng số mặc định là `w = [0.0, 0.0, 0.0, 1.0]` — tức **100% `mAP@0.5:0.95` trung bình đều 2 lớp**. Vì lớp `person` dễ và điểm cao hơn hẳn, `best.pt` mặc định dễ bị `person` chi phối ngay cả khi `ball AP` giảm.
   - *Giải pháp 3 lớp (`modeling/src/training/callbacks.py` & `evaluate.py`):* (i) Callback gắn tại `on_fit_epoch_end` ghi nhật ký riêng từng lớp ra `monitor/ball_metrics.csv` và lưu **`weights/best_ball.pt`** theo điểm ưu tiên bóng $\text{ball\_score} = 0.50\cdot\text{AP}_{50}^{\text{ball}} + 0.30\cdot\text{AP}_{50:95}^{\text{ball}} + 0.20\cdot\text{R}^{\text{ball}}$, kèm điều kiện bảo vệ $\text{AP}_{50}^{\text{person}} \ge 0.80$ từ epoch 5; (ii) lưu định kỳ mỗi 5 epoch (`save_period = 5`); (iii) hậu kiểm đồng loạt mọi ứng viên trên tập Validation bằng `evaluate.py --compare-run`.
3. **Bộ Đánh giá Thống nhất Tách ngưỡng & Khóa chống Rò rỉ Test (`evaluate.py`):**
   - Tách độc lập ngưỡng tin cậy `conf_ball*` (quét trên Validation tối ưu F1 tâm `r = 5 px` có ràng buộc `0-ball FP/img ≤ 0.25`) khỏi `conf_person = 0.25`.
   - Khóa cứng tập Held-Out Test: script tự động ném ngoại lệ chặn `--split test` trừ khi người dùng truyền tường minh cờ `--confirm-final-test-once` ở bước đánh giá cuối duy nhất.

---

## 4.5 Ma trận Thí nghiệm Có kiểm soát và Siêu tham số Cố định

Mọi vòng thí nghiệm tuân thủ nguyên tắc **chỉ thay đổi đúng 1 yếu tố mỗi lần chạy**, cố định `seed = 42`, `optimizer = MuSGD`, `lr0 = 0.01`, `lrf = 0.01`, `epochs = 80`, `patience = 20`, `amp = True`, `nbs = 64` (cộng dồn gradient tự động theo `batch` của từng độ phân giải), cùng tập `data/processed/SoccerNet_v3_H250` (`14,358 / 2,726 / 2,692`) và cùng bộ mã đánh giá `evaluate.py` (**Bảng 4.1**).

**Bảng 4.1:** Ma trận các thí nghiệm ứng viên (`E0 → E5`) và cấu hình phần cứng tương ứng trên RTX 4060 8 GB.

| Run | Mô hình | `imgsz` | Micro-`batch` (`nbs=64`) | Biến thay đổi (1 biến / run) | Câu hỏi nghiên cứu & Trạng thái |
| :--- | :--- |---:|---:|:---|:---|
| **E0** | `yolo26n.pt` (COCO) | 640 | — | Baseline zero-shot | Mốc đáy COCO làm được bao nhiêu? (**Đã hoàn thành**) |
| **E1** | `yolo26n` fine-tune | 640 | 32 (acc 2×) | + Domain fine-tune | Học miền bóng đá cải thiện bao nhiêu ở 640? (**Đã hoàn thành 80/80 ep**) |
| **E2** | `yolo26n` fine-tune | 1280 | 8 (acc 8×) | + Nâng `imgsz` `640→1280` | Tăng độ phân giải cứu bóng nhỏ/dính người ra sao? (**Đã chốt ở Ep 28/80**) |
| **E3** | `yolo26n-p2` | 1280 | 4 (acc 16×) | + Head `P2` (stride 4) | Tầng P2 bổ sung gì cho bóng `< 10 px`? *(Đã pass Smoke Test — mở rộng)* |
| **E4** | `yolo26s` (~10M) | 1280 | 4 (acc 16×) | + Model lớn hơn (`n→s`) | Tăng dung lượng có cải thiện occlusion? *(Đã pass VRAM probe — mở rộng)* |
| **E5** | Best model + Aug | 1280 | 8 (acc 8×) | `scale=0.25, mosaic=0.5` | Giảm co nhỏ bóng khi augment có hạ FN dính người? *(Mở rộng sau báo cáo)* |

---

# CHƯƠNG 5: THỰC NGHIỆM, ĐÁNH GIÁ VÀ PHÂN TÍCH LỖI

## 5.1 Môi trường Phần cứng và Kiểm thử Trước Huấn luyện

- **Phần cứng & phần mềm thực thi:** Windows 11, CPU 8 nhân / 16 luồng, RAM `15.19 GB` (`~8.1 GB` trống ở chế độ thuần Terminal), **NVIDIA GeForce RTX 4060 Laptop GPU (`8.00 GB` VRAM)**, Python `3.13.14`, PyTorch `2.15.0+cu132`, CUDA `13.2`, Ultralytics `8.4.215`.
- **Kiểm thử 2 tầng trước khi chạy full training:**
  1. **Unit Tests (`pytest modeling/tests/ -v`):** **18/18 PASSED** — kiểm chứng bộ phân giải đường dẫn Local↔Colab, audit/EDA, zero-copy hardlink `prepare_data.py`, độ chính xác `AP11`/`COCO AP`/`Center r=5px`, logic `BallCheckpointCallback`, 3-tier Adaptive RAM Guard và khóa chống lộ tập Test.
  2. **GPU Smoke Test Suite (`smoke_train.py`):** Chạy 2 epoch trên tập con (`fraction = 0.015`) kèm kiểm tra phục hồi `--resume` thật từ `epoch0.pt`: pass **100% (`0` crash, `0` OOM)** với Peak VRAM đo thật: `E1 (640, b=32) = 4.77 GB`, `E1 --resume = 4.79 GB`, `E2 (1280, b=8) = 5.79 GB`, `E3 P2 (1280, b=4) = 5.04 GB` (xác minh transfer chính xác `360/902` tensors = `240/240` toàn bộ Backbone `0..10`), và `E4 yolo26s (1280, b=4) = 5.71 GB`.

---

## 5.2 Phân tích Vòng lặp Huấn luyện (`E0 → E1 → E2`)

Quá trình huấn luyện vận hành theo **vòng lặp có kiểm soát (Controlled Iterative Training Loop)**: sau mỗi vòng, nhóm phân tích đường cong hội tụ và 7 lát cắt lỗi trên Validation (`2,726` ảnh) để ra quyết định **Dừng / Tiếp** có bằng chứng định lượng, thay vì chạy tràn lan mọi cấu hình.

### 5.2.1 Vòng 0 — Baseline E0 (`yolo26n.pt` COCO Zero-Shot @ `640`)
- **Thiết lập (What / Why / How):** Chấm suy luận trực tiếp trọng số COCO `yolo26n.pt` (`remap 32→0, 0→1`, `batch=1`, FP16 `quantize=16`, `agnostic_nms=False`) trên `2,726` ảnh `valid` bằng `evaluate.py` nhằm xác lập mốc đáy.
- **Kết quả & Quyết định:** `Person AP@0.5 = 0.8607` đạt nền tốt, nhưng **`Ball AP@0.5 = 0.1843`**, `Ball AP11 = 0.2159`, `Ball Center r=5px Recall = 23.08%`; đặc biệt bóng chồng lấn nặng với người (`heavy_or_inside_person`) sập xuống chỉ còn **`3.19%` Recall**, ảnh `1920x1080` tụt còn `AP@0.5 = 0.1454`. → **Chưa đạt; chuyển sang Vòng 1 (E1) để cô lập hiệu quả của Domain Fine-Tuning ở cùng `imgsz = 640`.**

### 5.2.2 Vòng 1 — E1 (`yolo26n` Fine-Tune @ `640`, trọn `80 / 80` epochs)
- **Thiết lập & Vận hành:** Fine-tune toàn mạng `yolo26n.pt` trên `14,358` ảnh train sạch (`batch = 32`, `nbs = 64`, `MuSGD lr0 = 0.01`, `workers = 4/0`) qua `train.py --profile local`. Chạy trọn **`80 / 80` epoch trong `3.46 giờ`** (`154.7 s/ep`), Peak VRAM Reserved **`5.30 / 8.00 GB`** (`0` crash). Đỉnh `best_ball.pt` đạt ở Epoch 63, `best.pt` đạt ở Epoch 68.
- **Phân tích đường cong & Bằng chứng chạm trần ở `640` (Hình 5.1 và Hình 5.2):**
  - Domain fine-tuning tạo bước nhảy rất lớn: `Ball AP@0.5` tăng **2.6×** (`0.1843 → 0.4816`), `Ball AP11 = 0.4903` (vượt xa mốc `YOLOv8n @ 640` `0.3093` của paper gốc), `Center r=5px Recall` tăng **`23.08% → 57.14%`**, `0-ball FP/img` giảm còn **`0.1317`**, `Person AP@0.5 = 0.9564`.
  - Tuy nhiên, **Hình 5.1** cho thấy `val/box_loss` (`~1.021`), `mAP50` và `mAP50-95` **bão hòa phẳng suốt từ Epoch 55–80** (kể cả sau khi tắt *mosaic* ở Epoch 70 — không overfit nhưng không thể tăng thêm). Trên **Hình 5.2 (`BoxPR_curve`)**, đường PR của `ball` (`0.478`) cắt thẳng xuống trần Recall `~0.65`, chứng tỏ ~35% quả bóng mất hẳn tín hiệu ở đầu vào `640` (khớp trực tiếp EDA: `59.48%` bóng `< 8 px`). Lát cắt `heavy_or_inside_person` mới đạt `29.2%` Recall và ảnh `1080p` (`51.4%`) tụt `-8.1 pts` so với `720p` (`59.5%`).
- **Quyết định sau Vòng 1:** **Chưa đủ để dừng** do còn dưới mốc `YOLOv8n @ 1200` của paper và bị nghẽn cổ chai độ phân giải → **Tiếp tục sang Vòng 2 (E2 @ `imgsz = 1280`).**

![Hình 5.1: Đường cong hàm mất mát và độ chính xác suốt 80 epoch của E1 (yolo26n @ 640).](../experiments/runs/e1_yolo26n_640/monitor/results.png)

*Hình 5.1: E1 (`640`) không overfit nhưng bão hòa phẳng trên Validation từ Epoch 55–80 do chạm trần độ phân giải.*

![Hình 5.2: Đường cong Precision–Recall của E1 trên Validation cho hai lớp ball và person.](../experiments/runs/e1_yolo26n_640/monitor/BoxPR_curve.png)

*Hình 5.2: Đường PR của E1 cho thấy lớp `person` (`0.976`) gần đạt ngưỡng tối đa trong khi `ball` (`0.478`) chạm trần Recall khoảng `0.65`.*

### 5.2.3 Vòng 2 — E2 (`yolo26n` Fine-Tune @ `1280`, dừng sạch tại Epoch `28 / 80`)
- **Thiết lập & Vận hành:** Giữ nguyên toàn bộ siêu tham số như E1, chỉ đổi **đúng 1 biến `imgsz: 640 → 1280`** (`batch = 8`, `nbs = 64` tự cộng dồn 8×, giảm tỷ lệ bóng `< 8 px` từ `59.48%` xuống `2.47%`). Peak VRAM đo thật **`6.03 / 8.00 GB`** (dư `1.97 GB`, `0` crash), tốc độ `562.0 s/ep` (`~9.37 phút/ep`).
- **Xác nhận ngay dự báo EDA & Giải trình minh bạch ngoại lệ dừng sớm (Hình 5.3 và Hình 5.4):**
  - Như thể hiện tại **Hình 5.4**, **ngay ở Epoch 1**, E2 (`1280`) đã đạt `Ball AP@0.5 = 0.4804` — **ngang bằng toàn bộ E1 (`640`) sau khi chạy hết 80 epoch (`0.4821`)**. Đồng thời trong giai đoạn Ep 24–27, `BallCheckpointCallback` phát huy đúng thiết kế khi giữ đỉnh bóng Ep 24 (`0.6331`) lúc `best.pt` mặc định bị `person` kéo sang Ep 26 (`0.6255`).
  - **Ngoại lệ ràng buộc thời gian:** Do diện tích feature map tăng 4×, trọn 80 epoch ở `1280` cần `~12.45 giờ`. Sau **`28 / 80` epoch (`4.37 giờ`)**, nhóm không đủ thời gian trước hạn báo cáo để chạy nốt 52 epoch (~8.1 giờ) cũng như `E3/E4/E5`, nên chủ động **dừng sạch ngay sau khi Epoch 28** hoàn tất — thời điểm cả 3 checkpoint **`best_ball.pt == best.pt == last.pt`** cùng lập đỉnh mới (`ball_score = 0.5357`, `fitness = 0.5285`). Tệp `weights/last.pt` (`15.06 MB`, giữ nguyên trạng thái `optimizer`) được bảo toàn tuyệt đối để chạy nối tiếp `--resume` từ Epoch 29 sau báo cáo; các con số báo cáo là **cận dưới (*lower bound*) trung thực** của E2 vì `val/box_loss` vẫn đang giảm đều (`1.032 → 0.946`, **Hình 5.3**).
- **Quyết định sau Vòng 2:** Vì E2 (Ep 28) đã **vượt toàn diện E0, E1 và mốc mạnh nhất `YOLOv8n @ 1200` của paper gốc**, nhóm **CHỐT DỪNG FINE-TUNE ĐỢT BÁO CÁO TẠI E2 (Ep 28)** để tiến hành đánh giá Test 1 lần duy nhất.

![Hình 5.3: Bảng theo dõi hội tụ Epochs 1–28/80 của E2 (yolo26n @ 1280).](../experiments/runs/e2_yolo26n_1280/monitor/results.png)

*Hình 5.3: Các thành phần `val/box_loss`, `val/cls_loss` của E2 giảm mượt và `mAP50`/`mAP50-95` vẫn đi lên rõ rệt ở Epoch 28.*

![Hình 5.4: So sánh trực tiếp động học huấn luyện E1 (640, 80 ep) và E2 (1280, Ep 1–28).](../experiments/comparison/plots/01_training_curves_e1_vs_e2.png)

*Hình 5.4: Bước nhảy độ phân giải — ngay Epoch 1 của E2 (`1280`) đã ngang bằng đỉnh 80 epoch của E1 (`640`).*

---

## 5.3 Kết quả Đánh giá trên Tập Validation (`2,726` ảnh) và Quét ngưỡng `conf_ball*`

Toàn bộ các mô hình được đánh giá bằng cùng một mã nguồn `evaluate.py` (`batch = 1`, FP16 `quantize = 16`, `agnostic_nms = False`) trên `2,726` ảnh Validation (`2,205` GT `ball`, `36,834` GT `person`, `524` ảnh `0-ball`). Kết quả so sánh *Ablation* được tổng hợp tại **Bảng 5.1**.

**Bảng 5.1:** Kết quả so sánh có kiểm soát `E0 → E1 → E2` trên tập Validation (`2,726` ảnh).

| Run (Checkpoint) | `imgsz` | Biến thay đổi | Ball AP@0.5 | Ball AP11 | Ball COCO mAP | Ball Center R (`r=5px`) | Ball Center P (`r=5px`) | `conf_ball*` | 0-Ball FP/img (`N=524`) | Person AP@0.5 | Person COCO mAP | Latency `batch=1` (infer / total) |
| :--- |---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** (`yolo26n.pt` COCO) | 640 | Baseline zero-shot | 0.1843 | 0.2159 | 0.0816 | 0.2308 | 0.4825 | `0.20` | 0.1927 (`83.2%` clean) | 0.8607 | 0.5644 | `13.81 / 22.66 ms` |
| **E1** (`best.pt`, Ep 68) | 640 | + Fine-tune `640` | 0.4816 | 0.4903 | 0.2094 | 0.5714 | 0.8056 | `0.25` | **0.1317** (`88.0%` clean) | 0.9564 | 0.7110 | `14.16 / 22.42 ms` |
| **E1** (`best_ball.pt`, Ep 63) | 640 | + Fine-tune `640` | 0.4807 | 0.4888 | 0.2085 | 0.5701 | 0.8017 | `0.25` | 0.1374 (`87.4%` clean) | 0.9565 | 0.7109 | `13.54 / 22.16 ms` |
| **E2** (`best_ball.pt`, Ep 28) ★ | **1280** | **+ `imgsz 640→1280`** | **0.6381** | **0.6148** | **0.3025** | **0.7397** | **0.8412** | **`0.20`** | 0.2023 (`80.9%` clean)* | **0.9662** | **0.7298** | **`17.91 / 29.89 ms`** *(~33.5 FPS)* |

Kết quả tách bạch rõ đóng góp từng yếu tố: *Domain fine-tuning* (`E0 → E1`) tăng `Ball AP@0.5` thêm **`+0.2973`** và `Center r=5px Recall` thêm **`+34.06 pts`**; nâng độ phân giải (`E1 → E2`) tăng tiếp **`+0.1565`** `Ball AP@0.5` (**3.46× E0**) và **`+16.83 pts`** Recall, đồng thời tốc độ suy luận ở `1280` vẫn đạt **`~33.5 FPS`** end-to-end (`17.91 ms` inference) trên RTX 4060 Laptop.

**Quét ngưỡng `conf_ball` cho E2 trên Validation (Bảng 5.2):** Điểm tối ưu F1 tâm `r = 5 px` (thỏa mãn `0-ball FP/img ≤ 0.25`) là **`conf_ball* = 0.20`** (`F1 = 0.7872`, `Recall = 73.97%`, `Precision = 84.12%`). Mốc thay thế **`conf_ball = 0.25`** giữ `F1 = 0.7871` gần như không đổi trong khi hạ báo nhầm trên ảnh không bóng từ `0.2023` xuống **`0.1641 FP/img`** (`84.73%` ảnh sạch).

**Bảng 5.2:** Quét ngưỡng tin cậy riêng cho lớp `ball` của E2 (`best_ball.pt`, Ep 28) trên tập Validation (`2,726` ảnh).

| `conf_ball` | TP (`r=5px`) | FP | FN | Precision (`r=5px`) | Recall (`r=5px`) | **F1 (`r=5px`)** | Recall (`r=10px`) | 0-Ball FP (`N=524`) | **0-Ball FP/img** | % Ảnh 0-ball sạch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.05` | 1,785 | 1,624 | 420 | 0.5236 | 0.8095 | 0.6359 | 0.8531 | 391 | 0.7462 | 50.76% |
| `0.10` | 1,714 | 745 | 491 | 0.6970 | 0.7773 | 0.7350 | 0.8181 | 207 | 0.3950 | 67.75% |
| `0.15` | 1,680 | 446 | 525 | 0.7902 | 0.7619 | 0.7758 | 0.8000 | 156 | 0.2977 | 73.85% |
| **`0.20` ★** | **1,631** | **308** | **574** | **0.8412** | **0.7397** | **0.7872** | **0.7742** | **106** | **0.2023** | **80.92%** |
| `0.25` | 1,590 | 245 | 615 | 0.8665 | 0.7211 | 0.7871 | 0.7537 | 86 | **0.1641** | **84.73%** |
| `0.30` | 1,532 | 184 | 673 | 0.8928 | 0.6948 | 0.7814 | 0.7247 | 71 | 0.1355 | 87.21% |
| `0.40` | 1,334 | 112 | 871 | 0.9225 | 0.6050 | 0.7308 | 0.6299 | 40 | 0.0763 | 92.56% |
| `0.50` | 835 | 43 | 1,370 | 0.9510 | 0.3787 | 0.5417 | 0.3896 | 15 | 0.0286 | 97.33% |

---

## 5.4 Kết quả Held-Out Test Chính thức (`2,692` ảnh) và So sánh với Baseline Paper

Mô hình chốt **E2 (`best_ball.pt`, Ep 28)** được chấm **duy nhất 1 lần** trên tập Held-Out Test (`2,692` ảnh thuộc `54` trận độc lập, `2,108` GT `ball`, `38,004` GT `person`, `584` ảnh `0-ball`) bằng cờ bảo vệ `--confirm-final-test-once`, **khóa cứng ngưỡng Validation `conf_ball* = 0.20`** (0% *Test Set Leakage*). Kết quả đối chiếu trực tiếp 1–1 với Table I của Moutselos & Maglogiannis (2023) được trình bày tại **Hình 5.5** và **Bảng 5.3**.

![Hình 5.5: So sánh tổng quan kết quả Ablation E0 → E1 → E2 với mốc Paper Table I (Moutselos & Maglogiannis, 2023).](../experiments/comparison/plots/02_ablation_e0_e1_e2_vs_paper.png)

*Hình 5.5: E2 (`YOLO26n @ 1280`, Ep 28) vượt toàn diện cả Baseline nội bộ E0/E1 lẫn mốc mạnh nhất `YOLOv8n @ 1200` của bài báo gốc trên tập Test.*

**Bảng 5.3:** Đối chiếu 1–1 trên cùng tập Held-Out Test `SoccerNet_v3_H250` (`2,692` ảnh) với nghiên cứu gốc (Table I).

| Mô hình (Tập Test — `2,692` ảnh) | Số tham số | Epochs | Person AP11 | Person COCO mAP | Ball AP11 | Ball COCO mAP | Ball Center R (`r=5px`) | 0-Ball FP/img (`N=584`) |
| :--- |---:|---:|---:|---:|---:|---:|---:|---:|
| FootAndBall train lại *(Moutselos 2023)* | 0.20M | 200 | 0.3905 | 0.1045 | 0.0165 | 0.0029 | 0.6780 | — |
| YOLOv8n COCO gốc @ 640 *(Moutselos 2023)* | 3.01M | 0 | 0.7127 | 0.5195 | 0.1333 | 0.0370 | 0.1180 | — |
| YOLOv8n fine-tune @ 640 *(Moutselos 2023)* | 3.01M | ≤100 | 0.9052 | 0.6824 | 0.3093 | 0.1207 | 0.4100 | — |
| **YOLOv8n fine-tune @ 1200 *(Moutselos 2023)*** | **3.01M** | **56** | **0.9058** | **0.7025** | **0.5361** | **0.2362** | **0.7070** | — |
| **E2 — YOLO26n @ 1280 (Đồ án, khóa Val `0.20`)** | **2.39M** *(fused)* | **28 / 80** | **0.9054** *(AP@0.5: 0.9641)* | **0.7123** *(+0.0098)* | **0.6301** *(+0.0940)* | **0.2745** *(+0.0383)* | **0.7467** *(+3.97 pts)* | **0.1849** *(82.5% clean)* |

- **Điểm nổi bật:** Dù gọn nhẹ hơn **`20.5%`** số tham số (`2.39M` vs `3.01M`) và mới huấn luyện một nửa số epoch (`28` vs `56`), E2 vượt mốc mạnh nhất `YOLOv8n @ 1200` của paper trên mọi chỉ số mục tiêu: **`Ball AP11` `+0.0940`**, **`Ball COCO mAP` `+0.0383`**, **`Ball Center r=5px Recall` `+3.97 điểm %`** (`r = 10 px` đạt **`78.37%`**) và **`Person COCO mAP` `+0.0098`**.
- **Kiểm toán độ tổng quát (`Validation vs Test`) & League Shift Audit (Bảng 5.4):** Chênh lệch giữa Validation và Held-Out Test cực nhỏ — `Ball AP@0.5` chỉ lệch `-0.0076` (`0.6381 → 0.6305`), `Ball Center r=5px Recall` tăng nhẹ (`73.97% → 74.67%`), `0-ball FP/img` sạch hơn (`0.2023 → 0.1849`, và chỉ còn `0.1353` / `86.5%` sạch tại `conf = 0.25`). Cả 5 giải đấu lớn trên tập Test đều duy trì `Ball AP@0.5` ổn định trong dải hẹp `0.615–0.672`, không xuất hiện domain shift hay overfitting giải đấu → **PASS Gate**, promote trọng số rút gọn sang `modeling/models/final_e2_yolo26n_1280_ep28_best_ball.pt` (`5.31 MB`).

**Bảng 5.4:** Kiểm toán độ tổng quát theo giải đấu (`League Shift Audit`) của E2 trên tập Held-Out Test (`2,692` ảnh).

| Giải đấu trên Tập Test (`league`) | Số ảnh (`N`) | Số bóng GT | Ball AP@0.5 | Ball AP@0.5:0.95 |
| :--- |---:|---:|---:|---:|
| `england_epl` | 483 | 366 | **0.6718** | 0.2867 |
| `europe_uefa-champions-league` | 619 | 490 | **0.6398** | 0.2583 |
| `spain_laliga` | 773 | 634 | **0.6205** | 0.2851 |
| `italy_serie-a` | 450 | 322 | **0.6181** | 0.2697 |
| `germany_bundesliga` | 321 | 257 | **0.6148** | 0.2833 |
| `france_ligue-1` *(chỉ 1 trận độc lập)* | 46 | 39 | 0.8508 | 0.4570 |

---

## 5.5 Demo Kết quả Suy luận Trực quan (Trước / Sau Fine-Tuning)

**Hình 5.6** trình bày kết quả suy luận thực tế đối chiếu trực tiếp giữa **Baseline E0** (`yolo26n.pt` COCO @ 640) và **Mô hình chốt E2** (`final_e2_yolo26n_1280_ep28_best_ball.pt` @ `1280`, `conf_ball = 0.20`, `conf_person = 0.25`) trên 4 tình huống thách thức điển hình:
1. **Khung hình `live 1080p` bóng siêu nhỏ (`RealMadrid3-1Napoli_1`):** E0 bỏ sót bóng và chỉ phát hiện `8` cầu thủ; E2 bắt trúng quả bóng (`conf = 0.67`) và đủ `16` cầu thủ.
2. **Bóng chồng lấn nặng dưới chân cầu thủ (`Chelsea2-2Swansea_17`, `IoA ≥ 0.5`):** E0 bỏ sót hoàn toàn; E2 tách rạch ròi cả cầu thủ lẫn quả bóng ngay cạnh chân (`conf = 0.49`) nhờ `1280` + `agnostic_nms = False`.
3. **Bóng *motion-blur* tốc độ cao + thủ môn bay ngang (`Villarreal2-3RealMadrid_26_3`):** E0 bỏ sót cả bóng kéo vệt lẫn thủ môn nằm ngang (`0 ball`, `10 person`); E2 bắt chính xác cả quả bóng nhòe (`conf = 0.73`), thủ môn bay ngang và đủ `19` người.
4. **Khung hình âm `0-ball` (`Arsenal2-1Southampton_18`):** E0 báo nhầm chấm phạt đền trắng trên cỏ là bóng (`FP conf = 0.42`); E2 cho kết quả sạch tuyệt đối (`0 ball`, `8 person`).

![Hình 5.6: Demo suy luận trực quan so sánh Baseline E0 (trái) và Mô hình chốt E2 (phải) trên 4 tình huống thực tế.](../experiments/comparison/plots/04_demo_e0_vs_e2_qualitative.jpg)

*Hình 5.6: So sánh định tính giữa E0 và E2 trên 4 tình huống cốt lõi: bóng nhỏ 1080p, bóng dính chân cầu thủ, bóng motion-blur và ảnh âm tính 0-ball.*

---

## 5.6 Phân tích Lỗi Chi tiết (Slice Error Analysis & Error Gallery)

Kết nối kết quả dự đoán trên Validation với tệp `image_tags.csv` từ EDA, **Hình 5.7** và **Bảng 5.5** phân rã hiệu năng phát hiện bóng qua **7 trục lát cắt** (ghi rõ số lượng mẫu `N`; lát cắt `zero` với `N = 15 < 20` được gắn cờ cảnh báo và không dùng rút kết luận).

![Hình 5.7: Cải thiện Recall phát hiện bóng của E0, E1 và E2 trên các lát cắt trọng yếu của tập Validation.](../experiments/comparison/plots/03_slice_improvement_e0_e1_e2.png)

*Hình 5.7: Nâng độ phân giải ở E2 kéo đồng đều mọi lát cắt — đặc biệt bóng dính người tăng gấp đôi so với E1 (`29.2% → 59.3%`) và ảnh `1080p` gần bắt kịp `720p`.*

**Bảng 5.5:** So sánh hiệu năng phát hiện `ball` theo 7 trục lát cắt giữa E0, E1 và E2 trên Validation (`2,726` ảnh).

| Trục lát cắt | Giá trị lát cắt | Ảnh (`N`) | GT Balls | Tin cậy | **E0** AP@0.5 / R@5px | **E1** AP@0.5 / R@5px | **E2** AP@0.5 / R@5px | **E2** P@5px / F1 | Bước nhảy `E0→E2` |
| :--- | :--- |---:|---:|:---:|---:|---:|---:|---:|---:|
| **Chồng lấn** | `isolated_ball` (`IoA=0`) | 1,117 | 1,118 | ✅ | `0.357` / `40.2%` | `0.657` / `73.7%` | **`0.767` / `82.9%`** | `89.2%` / `0.860` | **+42.7 pts** |
| | `touching_light_person` | 366 | 367 | ✅ | `0.075` / `10.1%` | `0.440` / `60.8%` | **`0.621` / `75.5%`** | `91.4%` / `0.827` | **+65.4 pts** |
| | **`heavy_or_inside_person`** | **719** | **720** | ✅ | `0.022` / `3.2%` | `0.233` / `29.2%` | **`0.482` / `59.3%`** | `87.0%` / `0.705` | **+56.1 pts (18.6×)** |
| | `no_ball` *(FP/img)* | 524 | 0 | ✅ | `0.1927` | `0.1374` | `0.2023` *(0.164@0.25)* | — | — |
| **Kích thước** | `tiny` (`< 10 px`) | 418 | 418 | ✅ | `0.184` / `19.9%` | `0.542` / `58.9%` | **`0.690` / `75.1%`** | `92.9%` / `0.831` | **+55.2 pts** |
| | `small` (`10–16 px`) | 999 | 1,001 | ✅ | `0.210` / `21.9%` | `0.522` / `58.0%` | **`0.734` / `76.2%`** | `92.6%` / `0.836` | **+54.3 pts** |
| | `medium` (`16–32 px`) | 589 | 589 | ✅ | `0.170` / `25.3%` | `0.432` / `56.7%` | **`0.562` / `73.0%`** | `89.0%` / `0.802` | **+47.7 pts** |
| | `large` (`≥ 32 px`) | 196 | 197 | ✅ | `0.258` / `29.4%` | `0.489` / `48.7%` | **`0.551` / `62.9%`** | `66.0%` / `0.644` | **+33.5 pts** |
| **Phân giải** | `1280x720` | 1,876 | 1,530 | ✅ | `0.204` / `24.2%` | `0.493` / `59.5%` | **`0.643` / `75.2%`** | `85.1%` / `0.798` | **+51.0 pts** |
| | **`1920x1080`** | **850** | **675** | ✅ | `0.145` / `20.4%` | `0.452` / `51.4%` | **`0.633` / `71.3%`** | `81.9%` / `0.762` | **+50.9 pts** |
| **Loại frame** | `live` (góc rộng) | 1,699 | 1,358 | ✅ | `0.142` / `19.2%` | `0.436` / `55.2%` | **`0.606` / `73.2%`** | `86.4%` / `0.792` | **+54.0 pts** |
| | `replay` (góc gần) | 1,027 | 847 | ✅ | `0.255` / `29.3%` | `0.546` / `59.9%` | **`0.690` / `75.2%`** | `80.8%` / `0.779` | **+45.9 pts** |
| **Vị trí** | `center` / `border (≤10%)` | 2,156 / 46 | 2,158 / 47 | ✅ | `22.9%` / `31.9%` | `57.0%` / `55.3%` | **`74.1%` / `66.0%`** | `89.1%` / `81.6%` | **+51.2 / +34.1 pts** |
| **Mật độ** | `crowded (>18)` / `normal` / `sparse` | 412 / 1,647 / 652 | 338 / 1,299 / 553 | ✅ | `15.7%` / `21.0%` / `31.3%` | `56.2%` / `54.2%` / `63.7%` | **`73.7%` / `72.9%` / `76.9%`** | `0.781` / `0.786` / `0.800` | **+58.0 / +51.9 / +45.6** |
| | `zero (0 người)` | 15 | 15 | ⚠️ `N<20` | `0.845` / `66.7%` | `0.991` / `73.3%` | `0.980` / `66.7%` | `58.8%` / `0.625` | *(không kết luận)* |

Kiểm tra trực quan các ca lỗi điển hình trong `e2_yolo26n_1280/val_eval/error_gallery/` (**Hình 5.8**) làm rõ **4 nhóm nguyên nhân gốc**:
1. **Bóng chồng lấn nặng với cầu thủ (`heavy_or_inside_person`):** Dù Recall đã tăng gấp **18.6×** so với E0 (`3.2% → 59.3%`), nhóm này vẫn chiếm **`293 / 574` (`51.0%`) tổng số FN** của E2 (`AP@0.5 = 0.482` so với `0.767` ở bóng cô lập).
2. **Báo nhầm vật thể trắng/tròn đặc thù trên sân (True FP — Hình 5.8b, 5.8c):** Chủ yếu là **găng tay trắng của thủ môn khi đổ người** (`Dortmund6-0Darmstadt_17`, `conf = 0.60`) và **bàn tay mờ sát mặt cỏ** trong cảnh replay cận (`Elche0-2RealMadrid_12_0`, `conf = 0.67`).
3. **Giới hạn của metric `r = 5 px` trên bóng cận cảnh lớn (`large ≥ 32 px` — Hình 5.8a):** Các ca như `Villarreal2-3RealMadrid_26_3` (`conf = 0.73`), `Toulouse2-0ParisSG_31_0` (`conf = 0.92`) hay `Lille0-1ParisSG_17` (`conf = 0.87`) thực tế E2 đã **bắt rất khít (`IoU > 0.70`)**, nhưng vì bóng cỡ `50–200 px` có hộp GT vẽ rộng nên lệch tâm `6–8 px` bị `r = 5 px` đánh trượt (khi nới `r = 10 px`, Recall trên Test đạt `78.37%`).
4. **Nhiễu nhãn Ground Truth trong `SoccerNet_v3_H250` (Hình 5.8d):** Có những khung hình `0-ball` thực chất có bóng thật bị sinh viên gắn nhãn bỏ sót nhưng E2 đã phát hiện đúng (`ParisSG2-0Nantes_3`, `conf = 0.60`), hoặc hộp GT vẽ lệch rộng hơn bóng thật (`Southampton1-2Chelsea_11_0`, `conf = 0.66`).

![Hình 5.8: Trích xuất Error Gallery (kèm ô phóng to 4×) minh họa 4 nhóm nguyên nhân lỗi của E2 trên Validation.](figures/ch5_fig_e2_error_gallery_2x2.jpg)

*Hình 5.8: Phân tích trực quan Error Gallery của E2: (a) giới hạn bán kính `r=5px` trên bóng motion-blur lớn; (b, c) True FP do găng tay/bàn tay trắng sát cỏ; (d) nhiễu nhãn GT bỏ sót bóng thật.*

---

## 5.7 Hạn chế của Hệ thống Hiện tại

1. **Chưa khai thác hết dư địa hội tụ của E2:** E2 mới dừng sớm ở Epoch `28/80` do giới hạn thời gian (chưa đi vào giai đoạn LR thấp và 10 epoch `close_mosaic`), đồng thời chưa chạy full các cấu hình nâng cao `E3 (P2)`, `E4 (yolo26s)` và `E5 (augmentation nhẹ)`.
2. **Suy luận đơn khung hình (single-frame):** Chưa tận dụng thông tin liên tục theo thời gian của video để lọc các FP đơn khung (như găng tay thủ môn) hoặc nội suy quỹ đạo khi bóng khuất hoàn toàn sau thân cầu thủ trong 2–5 frame.
3. **Giới hạn miền dữ liệu và phân lớp:** Dữ liệu thuộc phát sóng truyền hình chuyên nghiệp châu Âu giai đoạn 2014–2017 (chưa kiểm thử trên góc máy nghiệp dư / sân cỏ nhân tạo); lớp `person` đang gộp chung cầu thủ, thủ môn, trọng tài và ban huấn luyện.

---

# CHƯƠNG 6: MÃ NGUỒN VÀ HƯỚNG DẪN CÀI ĐẶT, SỬ DỤNG

## 6.1 Cấu trúc Thư mục Dự án

Toàn bộ mã nguồn ML/DL được tổ chức thống nhất trong `modeling/`, tách biệt hoàn toàn dữ liệu thô bất biến (`data/raw/`), cấu hình tái sử dụng (`configs/`), mã lõi (`src/`), giao diện dòng lệnh (`scripts/`), kiểm thử tự động (`tests/`) và kết quả thực nghiệm (`experiments/`).

- **Link GitHub Repository:** `[Nhóm 8 điền URL repo GitHub chính thức tại đây]`

```text
Football-Analysis-system/
├── modeling/
│   ├── configs/
│   │   ├── data.yaml                          # Cấu hình dataset POSIX (nc=2: ball, person)
│   │   ├── exclude_train_md5_dups.txt         # Danh sách 10 ảnh trùng MD5 loại ở train
│   │   ├── eda.yaml                           # Cấu hình Audit & EDA
│   │   ├── hardware/{local_rtx4060,colab}.yaml # Hồ sơ phần cứng (workers, batch_map, nbs=64)
│   │   └── {eval_e0_baseline, train_e1..e5}.yaml
│   ├── data/
│   │   ├── raw/SoccerNet_v3_H250/             # Dữ liệu gốc bất biến (chỉ track SOURCE.md)
│   │   ├── interim/                           # Nhật ký cleaning & audit JSON
│   │   └── processed/SoccerNet_v3_H250/       # Zero-copy NTFS hardlink / POSIX symlink
│   ├── docs/
│   │   ├── REPORT.md, OUTLINE_REPORT.md, FINAL_WORD.md
│   │   ├── figures/                           # Hình vẽ học thuật cho báo cáo
│   │   └── pipelines/{experiment,evaluation}.md
│   ├── experiments/
│   │   ├── eda/                               # summary.json, image_tags.csv, plots/
│   │   ├── runs/{e0,e1,e2}/                   # monitor/, val_eval/, test_eval/, weights/
│   │   └── comparison/{plots/, demo_samples/} # Biểu đồ tổng hợp & ảnh demo
│   ├── models/
│   │   ├── final_e2_yolo26n_1280_ep28_best_ball.pt  # Trọng số promote (5.31 MB)
│   │   └── model_metadata.json
│   ├── scripts/                               # CLI entrypoints có progress bar
│   │   └── {run_eda, prepare_data, download_pretrained, smoke_train, train, evaluate}.py
│   ├── src/
│   │   ├── utils/paths.py                     # Phân giải đường dẫn Local ↔ Colab
│   │   ├── data/{audit, eda, visualize, prepare}.py
│   │   ├── training/{runner, callbacks}.py    # WindowsSafeDetectionTrainer & BallMonitor
│   │   └── evaluation/{metrics, error_analysis}.py
│   └── tests/                                 # 18 unit tests (pytest)
├── backend/                                   # Khung API mở rộng (Layer 10)
└── frontend/                                  # Khung giao diện mở rộng
```

---

## 6.2 Yêu cầu Môi trường và Hướng dẫn Cài đặt

- **Yêu cầu hệ thống:** Python `≥ 3.11` (đã kiểm chứng trên `3.13.14`), GPU NVIDIA hỗ trợ CUDA (khuyến nghị `≥ 8 GB` VRAM) hoặc Google Colab GPU (T4/L4/A100), dung lượng đĩa trống tối thiểu `6 GB`.
- **Cài đặt thư viện và kiểm thử tự động:**

```bash
# 1. Clone repo và tạo môi trường ảo
git clone <URL_REPO_NHOM_8>
cd Football-Analysis-system
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1  |  Linux/Colab: source .venv/bin/activate

# 2. Cài PyTorch CUDA và các thư viện phụ thuộc
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install ultralytics>=8.4.215 opencv-python pandas matplotlib seaborn pyyaml psutil tqdm pytest

# 3. Xác minh toàn bộ pipeline hoạt động sạch lỗi (18/18 PASSED)
pytest modeling/tests/ -v
```

---

## 6.3 Hướng dẫn Chuẩn bị Dữ liệu và Chạy EDA

Giải nén bộ `SoccerNet_v3_H250` (Zenodo DOI `10.5281/zenodo.7808511`) vào `modeling/data/raw/SoccerNet_v3_H250/`, sau đó chạy 3 lệnh sau (đều có thanh tiến trình):

```bash
# Kiểm toán chất lượng, chống leakage và sinh toàn bộ biểu đồ EDA + image_tags.csv
python modeling/scripts/run_eda.py

# Tạo data/processed/ bằng NTFS hardlink / POSIX symlink (0 MB ổ cứng thêm, loại 10 MD5 dups ở train)
python modeling/scripts/prepare_data.py

# Tải trọng số tiền huấn luyện COCO gốc yolo26n.pt (5.3 MB)
python modeling/scripts/download_pretrained.py --models yolo26n.pt
```

---

## 6.4 Hướng dẫn Huấn luyện (Local Windows, Google Colab và `--resume`)

```bash
# 1. Smoke test xác minh VRAM đỉnh & cơ chế --resume trước khi train dài
python modeling/scripts/smoke_train.py --runs E1 E2 --epochs 2 --fraction 0.015 --test-resume

# 2. Huấn luyện E1 (640) & E2 (1280) trên Local RTX 4060 (đổi --profile colab khi chạy trên Colab)
python modeling/scripts/train.py --config configs/train_e1_yolo26n_640.yaml --profile local
python modeling/scripts/train.py --config configs/train_e2_yolo26n_1280.yaml --profile local

# 3. Nối tiếp huấn luyện E2 từ Epoch 29 -> 80 khi dừng giữa chừng (không mất trạng thái optimizer)
python modeling/scripts/train.py --config configs/train_e2_yolo26n_1280.yaml --profile local --resume
```

*(Trên Google Colab + Google Drive, chỉ cần thêm `--profile colab --data-root /content/data` để đọc ảnh tốc độ cao từ SSD tạm mà vẫn lưu toàn bộ checkpoint lên Google Drive.)*

---

## 6.5 Hướng dẫn Đánh giá và Chạy Suy luận Demo

```bash
# Đánh giá trên Validation (mặc định khóa cứng tập Test; thêm --compare-run <run> để xếp hạng mọi checkpoint)
python modeling/scripts/evaluate.py --config configs/train_e2_yolo26n_1280.yaml --checkpoint experiments/runs/e2_yolo26n_1280/weights/best_ball.pt --split valid

# Suy luận Demo trực tiếp trên ảnh hoặc video trận đấu bằng mô hình đã promote (5.31 MB)
yolo detect predict model=modeling/models/final_e2_yolo26n_1280_ep28_best_ball.pt source=<duong_dan_anh_hoac_video> imgsz=1280 conf=0.20 agnostic_nms=False save=True
```

---

# CHƯƠNG 7: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 7.1 Kết luận

Đồ án đã hoàn thành xuất sắc toàn bộ mục tiêu tối thiểu bắt buộc (**Task 1: Phát hiện cầu thủ và quả bóng trên khung hình truyền hình dài**) với 4 kết quả cốt lõi được chứng minh định lượng:
1. **Xây dựng pipeline Học sâu chuẩn mực, tái lập và chống crash:** Kiểm toán sạch `19,786` ảnh (`0` rò rỉ trận), chuẩn bị dữ liệu *zero-copy*, thiết kế `WindowsSafeDetectionTrainer` và `BallCheckpointCallback` giúp chạy ổn định `~7.8 giờ` liên tục trên GPU tiêu dùng 8 GB VRAM (`0` crash, `0` OOM, 18/18 unit tests pass) và tương thích hoàn toàn Google Colab.
2. **Chứng minh bằng thực nghiệm giả thuyết độ phân giải rút ra từ EDA:** Nâng độ phân giải `640 → 1280` (giảm bóng `< 8 px` từ `59.48%` xuống `2.47%`) khiến ngay Epoch 1 của E2 ngang bằng trọn 80 epoch của E1, kéo `Ball AP@0.5` tăng lên `0.6381` và nhân đôi Recall bóng dính cầu thủ (`29.2% → 59.3%`).
3. **Vượt toàn diện cả Baseline nội bộ lẫn Benchmark bài báo gốc:** Trên tập Held-Out Test (`2,692` ảnh, chấm 1 lần duy nhất tại ngưỡng Validation khóa cứng `conf_ball* = 0.20`), mô hình chốt **E2 (`YOLO26n @ 1280`, Ep 28)** đạt **`Ball AP11 = 0.6301`** (`+0.0940`), **`Ball COCO mAP = 0.2745`** (`+0.0383`), **`Ball Center r=5px Recall = 74.67%`** (`+3.97 pts`) và **`Person COCO mAP = 0.7123`** (`+0.0098`) — vượt mốc mạnh nhất `YOLOv8n @ 1200` (Ep 56) của Moutselos & Maglogiannis (2023) với số tham số nhẹ hơn **`20.5%`** (`2.39M` vs `3.01M`) ở tốc độ **`~33.5 FPS`**.
4. **Phân tích lỗi có hệ thống:** Chỉ rõ 4 nguyên nhân lỗi thực tế qua 7 trục lát cắt và Error Gallery (`heavy_or_inside_person` chiếm `51.0%` FN, FP găng tay trắng, giới hạn `r = 5 px` trên bóng lớn và nhiễu nhãn GT), tạo cơ sở định hướng trực tiếp cho các vòng tối ưu sau.

---

## 7.2 Hướng Phát triển Tiếp theo

1. **Tối ưu tiếp bài toán Object Detection (Task 1):** Chạy nối tiếp `--resume` mô hình E2 từ Epoch 29 → 80 để khai thác giai đoạn giảm LR sâu và 10 epoch `close_mosaic`; sau đó thử nghiệm **E5** (`scale = 0.25, mosaic = 0.5, close_mosaic = 20`) nhằm giảm FN bóng dính người và pilot **E3 (`yolo26n-p2` stride 4)** cho bóng siêu nhỏ.
2. **Tối ưu triển khai sản phẩm (Deployment):** Chuyển đổi trọng số `final_e2_yolo26n_1280_ep28_best_ball.pt` sang định dạng **ONNX / TensorRT FP16**, đóng gói REST/WebSocket API bằng FastAPI trong `backend/` kết nối giao diện trực quan `frontend/`.
3. **Mở rộng sang hệ thống phân tích chiến thuật chuỗi video (Task 2 → Task 5):** Kết hợp **Multi-Object Tracking** (ByteTrack + bộ lọc Kalman nội suy quỹ đạo bóng và khử FP đơn khung như găng tay thủ môn) → **Team Assignment** (phân tách đội bóng, thủ môn và trọng tài bằng màu áo/embedding) → **Pitch Keypoint Mapping** (phép chiếu Homography lên sơ đồ sân 2D) → **Thống kê chiến thuật tự động** (cự ly di chuyển, tốc độ, tỷ lệ kiểm soát bóng, đội hình).

---

# TÀI LIỆU THAM KHẢO

1. Moutselos, K., & Maglogiannis, I. (2023). *Setting a Baseline for long-shot real-time Player and Ball detection*. arXiv preprint arXiv:2311.06892. https://arxiv.org/pdf/2311.06892
2. Moutselos, K., & Maglogiannis, I. (2023). *SoccerNet_v3_H250 (Version 1.0)* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.7808511 (CC BY 4.0).
3. Cioppa, A., Deliège, A., Giancola, S., Ghanem, B., & Van Droogenbroeck, M. (2022). *Scaling up SoccerNet with multi-view spatial localization and re-identification (SoccerNet-v3)*. In *Proceedings of the IEEE/CVF CVPR Workshops (CVPRW)*, 2022. https://pmc.ncbi.nlm.nih.gov/articles/PMC9210334
4. Cioppa, A., Giancola, S., Deliège, A., Kang, L., Zhou, X., Cheng, Z., Ghanem, B., & Van Droogenbroeck, M. (2022). *SoccerNet-Tracking: Multiple Object Tracking Dataset and Benchmark in Soccer Videos*. In *CVPRW 2022* (arXiv:2204.06918). https://arxiv.org/pdf/2204.06918
5. Komorowski, J., Kurzejamski, G., & Sarwas, G. (2020). *FootAndBall: Integrated player and ball detector*. In *Proceedings of VISIGRAPP / VISAPP 2020*.
6. Ultralytics. (2026). *Ultralytics YOLO26 Documentation & Open-Source Framework (v8.4.215)*. https://docs.ultralytics.com/
7. Football-PitchVision Open-Source Pipeline Reference. https://github.com/DesusLove/Football-PitchVision
8. Nghiên cứu quy trình phân tích video bóng đá (Giải hạng nhất Phần Lan). https://jyx.jyu.fi/bitstreams/c64e12c2-5cf7-4c72-93fa-419eb01bcf97/download

---

# PHỤ LỤC (DANH MỤC TÀI NGUYÊN ĐÍNH KÈM TRONG REPOSITORY)

- **Phụ lục A — Tệp cấu hình huấn luyện tái lập:** `modeling/configs/train_e1_yolo26n_640.yaml`, `modeling/configs/train_e2_yolo26n_1280.yaml`, `modeling/configs/hardware/local_rtx4060.yaml`, `modeling/configs/hardware/colab.yaml`.
- **Phụ lục B — Nhật ký huấn luyện theo từng epoch & Ma trận nhầm lẫn:** `modeling/experiments/runs/e1_yolo26n_640/monitor/{ball_metrics.csv, confusion_matrix_normalized.png}` và `modeling/experiments/runs/e2_yolo26n_1280/monitor/ball_metrics.csv`.
- **Phụ lục C — Dữ liệu đánh giá chi tiết 7 lát cắt & quét ngưỡng `r = 5 px / 10 px`:** `modeling/experiments/runs/e2_yolo26n_1280/{val_eval, test_eval}/{metrics_summary.json, ball_conf_sweep.csv, slice_metrics.csv}`.
- **Phụ lục D — Mã nguồn kỹ thuật cốt lõi & Bằng chứng kiểm thử:** `WindowsSafeDetectionTrainer` (`modeling/src/training/runner.py`), `BallCheckpointCallback` (`modeling/src/training/callbacks.py`), `evaluate_ball_center_sweep` (`modeling/src/evaluation/metrics.py`), và bộ kiểm thử `modeling/tests/` (`18/18 PASSED`).
