---
title: 0001 Local Training & Ball-Priority Evaluation Plan (YOLO26 on SoccerNet_v3_H250)
doc_type: Plan
author: Antigravity
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-01
updated: 2026-12-01
version: 0.1.2
status: done
---

# Plan — 0001 Local Training, Crash-Proof Pipeline & Ball-Priority Evaluation

## Objective

Xây dựng hoàn chỉnh hệ thống **Layer 6.4 (Data Preprocessing)** và **Layer 7.1–7.3 / 8.1 (Training, Monitoring & Ball-Priority Validation Evaluation)** hỗ trợ **fine-tune trực tiếp tại Local (Windows + RTX 4060 Laptop 8 GB VRAM)** đồng thời giữ tương thích 100% với **Google Colab + Google Drive** qua `modeling/src/utils/paths.py`, đạt 3 mục tiêu cốt lõi:

1. **Train không lỗi crash trên Local:** chống CUDA OOM (8 GB VRAM), chống tràn RAM/pagefile Windows (`15.2 GB` RAM), chống lỗi quyền `AppData`, giữ `data/raw/` bất biến tuyệt đối, có `--preflight` đo VRAM/thời gian trước khi chạy dài và `--resume` phục hồi từ `last.pt`.
2. **Chiến lược checkpoint & đánh giá ưu tiên quả banh (`ball`):** khắc phục việc `best.pt` mặc định của `ultralytics 8.4.215` chấm `100% mAP@0.5:0.95` trung bình 2 class bằng callback lưu thêm `best_ball.pt`, lưu chu kỳ `save_period=5`, và bộ `evaluate.py` đo riêng `ball` (AP@0.5, AP@0.5:0.95, AP11, Center-Distance Recall `r=5px`, FP/ảnh trên nhóm 0-ball, 5 lát cắt Slice Error Analysis theo `image_tags.csv` + Error Gallery).
3. **Định hướng kỹ thuật tối ưu detection quả banh:** xác minh toàn bộ `[cần kiểm]` trực tiếp trong source code `ultralytics 8.4.215`, chạy xong **Baseline E0** (`yolo26n.pt` COCO trên Validation) để Kỹ sư chốt ngưỡng mục tiêu Layer 2 và sẵn sàng lệnh chạy full fine-tune **E1 → E2 → E3/E4/E5**.

Tham chiếu: [`.agents/tasks/0002_training/TASK.md`](../TASK.md) · [`modeling/docs/REPORT.md`](../../../../modeling/docs/REPORT.md) · [`.agents/knowledge_extraction/0001_soccernet_h250_data_characteristics.md`](../../../knowledge_extraction/0001_soccernet_h250_data_characteristics.md).

---

## Understanding

### 1. Thông số thực tế đã kiểm chứng trực tiếp trên máy Local & source `ultralytics 8.4.215`

*(Đã kiểm tra trực tiếp bằng code — giải tỏa toàn bộ các mục `[cần kiểm]` trong `TASK.md`)*

| Hạng mục | Kết quả kiểm chứng thực tế | Hệ quả thiết kế |
| :--- | :--- | :--- |
| **Phần cứng Local** | `NVIDIA GeForce RTX 4060 Laptop GPU (8.00 GB VRAM)`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`, **`System RAM 15.2 GB` (hiện trống `2.5 GB`)**, Disk `D:` trống `96.1 GB` | **Điểm nguy cơ crash số 1 là RAM Windows (15.2 GB) + VRAM 8 GB ở `imgsz=1280`**. Bắt buộc `workers: 2`, `cache: false`, `amp: true`, không dùng `batch=-1`, và phải kiểm tra VRAM trước khi train full |
| **Ultralytics & YOLO26** | `ultralytics 8.4.215`, có sẵn chính chủ `26/yolo26.yaml` (`2.57M` params, `6.1 GFLOPs`) và `26/yolo26-p2.yaml` (`2.66M` params, `9.5 GFLOPs`) | Không cần tự viết YAML P2; hỗ trợ cả E0–E5 chuẩn chính chủ |
| **Kiến trúc & Loss YOLO26** | `end2end: True` (NMS-free one-to-one inference), `reg_max: 1` (không còn DFL, dùng `box_loss + cls_loss + l1_loss`), `E2EDetectLoss = one2many(topk=10) + one2one(topk=1)`, **STAL** trong `TaskAlignedAssigner` đặt sàn kích thước box dương `stride_val = self.stride[1]` (`16 px` cho P3/P4/P5, `8 px` cho P2/P3/P4/P5) | `end2end` tránh NMS truyền thống xóa bóng chồng lấn `person` (`47.3%`); `STAL` giúp bóng nhỏ vẫn có anchor dương; `P2` hạ `stride_val` xuống `8 px` và tăng độ phân giải feature map gấp 4 lần |
| **Transfer E3 (`n → n-p2`)** | Đã test offline `YOLO("yolo26n-p2.yaml")` vs `YOLO("yolo26n.yaml")`: khớp chính xác **`360 / 902`** tensors | Chèn P2 ở layer `17..19` làm dịch chỉ số layer `17+`, nhưng **100% Backbone (`0..10`) + Top-down FPN (`11..16`) được transfer nguyên vẹn**. Không coi `360/902` là lỗi |
| **Công thức `fitness` chọn `best.pt`** | `Metric.fitness()` dùng `w = [0.0, 0.0, 0.0, 1.0]` → **100% `mAP@0.5:0.95`** trung bình đều 2 class (0% trọng số cho `AP@0.5`, `P`, `R`) | `best.pt` mặc định dễ bị `person` chi phối và quá khắt khe IoU 0.75–0.95 với bóng nhỏ → **bắt buộc lưu thêm `best_ball.pt` (qua `Metric.class_result(0)`) + `save_period: 5`** |
| **Optimizer `MuSGD` & `nbs`** | `optimizer=auto` chọn `MuSGD(lr0=0.01, momentum=0.9)` khi `iterations > 10,000`, ngược lại `AdamW(lr=0.001667)`. `DEFAULT_CFG` có `momentum=0.937`, `lrf=0.01`, `warmup_epochs=3.0`, `weight_decay=0.0005`, `nbs=64`, `save_period=-1` | Đặt tường minh `optimizer: MuSGD`, `lr0: 0.01`, `momentum: 0.9` cho mọi run chính để không lẫn AdamW/MuSGD. Dùng **`nbs: 64`** để Ultralytics tự tính `accumulate = max(round(nbs / batch), 1)`, giữ **cùng effective batch = 64** dù micro-batch giảm ở `1280` |
| **Đường dẫn `.cache` & `AppData`** | `YOLODataset.get_labels()` ghi `.cache` tại `Path(label_files[0]).parent.with_suffix(".cache")`; `ultralytics` mặc định ghi settings tại `AppData\Roaming\Ultralytics` (có thể lỗi `WinError 5` ở môi trường hạn chế) | Dùng **NTFS hardlink** (Windows) / **symlink** (Linux-Colab) tạo `modeling/data/processed/SoccerNet_v3_H250/` (0 MB ổ cứng thêm, loại 10 ảnh trùng MD5 trong `train`) để `.cache` ghi gọn trong `data/processed/`, giữ `data/raw/` bất biến 100%; đặt `YOLO_CONFIG_DIR` về `modeling/.ultralytics` |
| **Augmentation mặc định** | `erasing: 0.4` **không** chạy trong detection (`v8_transforms`), chỉ chạy ở classification; `mosaic: 1.0`, `scale: 0.5`, `close_mosaic: 10`, `agnostic_nms: False` | Giữ mặc định cho E1/E2 để so sánh công bằng với paper/yếu tố đơn lẻ (vẫn ghi tường minh `erasing: 0.0`, `agnostic_nms: False`); E5 sẽ tinh chỉnh riêng `scale`/`mosaic`/`close_mosaic` cho bóng nhỏ |

### 2. Ràng buộc cứng tuân thủ tuyệt đối

- **NGHIÊM CẤM sửa `.agents/rules/*`** và **KHÔNG tự ý sửa `.agents/tasks/0002_training/TASK.md`**.
- **Training ownership:** Agent chỉ chạy Unit Test, Smoke Test ngắn (mini-subset 1–2 epoch), đo VRAM `--preflight`, và đánh giá **Baseline E0** (inference-only trên Validation, không train). **Full training (E1, E2, E3, E4, E5)** do Kỹ sư chạy trực tiếp qua CLI đã chuẩn bị sẵn.
- **No Test Set Leakage:** Mọi bước chọn checkpoint (`best.pt` vs `best_ball.pt` vs `epoch*.pt`), quét ngưỡng `conf_ball`/`conf_person`, và Slice Error Analysis chỉ thực hiện trên **`valid` (`2,726` ảnh)**. Tập `test` (`2,692` ảnh) khóa tuyệt đối, chỉ chấm **1 lần duy nhất** khi chốt model cuối.
- **No fabricated numbers:** Không ghi bất kỳ con số metric/VRAM/thời gian ước đoán nào vào báo cáo trước khi chạy đo thật.

### 3. Ý kiến kỹ thuật bổ sung giúp detection quả banh tốt hơn

1. **Tách riêng ngưỡng `conf_ball` và `conf_person` khi đánh giá & suy luận:** Bóng nhỏ (`16.8 px`) thường có confidence thấp hơn cầu thủ (`84 px`). Chấm và tối ưu ngưỡng `conf_ball` riêng trên Validation (đối chiếu đồng thời Center-Distance Recall `r = 5 px` và FP/ảnh trên 524 ảnh `0-ball`) giúp tăng Recall bóng đáng kể mà không làm tăng báo nhầm `person` và không tốn thêm compute.
2. **Callback `BallCheckpointCallback` lưu `weights/best_ball.pt` mỗi epoch:** Song song với `best.pt` (mặc định Ultralytics) và `save_period: 5`, tự động chấm điểm ưu tiên bóng trên Validation mỗi epoch và lưu `best_ball.pt` để không bao giờ bỏ lỡ epoch tốt nhất cho bóng nằm giữa chu kỳ `save_period`.
3. **E5 (Ball-friendly Augmentation) dựa trên bằng chứng EDA:** Mặc định `mosaic=1.0` + `scale=0.5` có thể thu nhỏ bóng `15 px` xuống còn `< 4 px`. Khi sang E5, ưu tiên thử giảm `scale` (`0.5 → 0.25`), tăng `close_mosaic` (`10 → 20`) hoặc giảm `mosaic` (`1.0 → 0.5`), giữ `fliplr: 0.5` và `hsv` nhẹ (hỗ trợ chống domain shift giữa 6 giải đấu).
4. **Phương án dự phòng cho bóng `tiny` (< 12 px) nếu E2–E4 chưa đủ (hệ thống offline):** Hỗ trợ tách kiến trúc đánh giá để về sau có thể bật **2×2 overlapping tile inference (SAHI)** cho lớp `ball` mà không cần huấn luyện lại mạng.

### 4. Assumptions cần Kỹ sư xác nhận trước khi thực thi

- **Assumption 1 (Tải pretrained weights `yolo26n.pt`):** File `yolo26n.pt` (~5–6 MB) cần được đặt tại `modeling/models/pretrained/yolo26n.pt` (đã nằm trong `.gitignore`). Khi duyệt Plan, bạn cho phép mình chạy lệnh tải `yolo26n.pt` từ Ultralytics release (cần kết nối mạng khi thực thi) hay bạn tự tải đặt vào đường dẫn đó?
- **Assumption 2 (Công thức `best_ball.pt` trong callback):** Đề xuất lưu `weights/best_ball.pt` khi điểm ưu tiên bóng tăng:
  $$\text{ball\_score} = 0.50 \times \text{ball\_AP@0.5} + 0.30 \times \text{ball\_AP@0.5:0.95} + 0.20 \times \text{ball\_Recall}$$
  kèm điều kiện bảo vệ `person_AP@0.5 >= 0.80` (sau giai đoạn warmup) để tránh lưu epoch hỏng `person`. Sau khi train xong, `evaluate.py` vẫn chấm đầy đủ tất cả ứng viên (`best.pt`, `best_ball.pt`, `last.pt`, `epoch*.pt`) theo đúng thứ tự ưu tiên trong `TASK.md` (Center-Distance Recall `r=5px`, Ball AP@0.5, FP/ảnh trên ảnh 0-ball, Ball AP@0.5:0.95, Person AP). Bạn đồng ý công thức này chứ?
- **Assumption 3 (An toàn RAM/VRAM Local & cố định `nbs: 64`):** Profile `local_rtx4060.yaml` đặt `workers: 2`, `cache: false`, `amp: true`, `nbs: 64`, `save_period: 5`, `patience: 15`, và chọn micro-batch an toàn dựa trên đo VRAM thật ở Smoke Test (dự kiến `batch=16` ở `640`, `batch=4` ở `1280` cho `yolo26n`, `batch=2` hoặc `4` cho `yolo26n-p2`/`yolo26s`, tất cả đều accumulate về effective batch `64`). *(Lưu ý đánh đổi minh bạch: thống kê BatchNorm tính trên micro-batch thực tế; và khi bạn chạy full training trên laptop nên đóng bớt trình duyệt/app nặng để trống `>= 5 GB` RAM hệ thống).*
- **Assumption 4 (Phạm vi Plan `0001_LOCAL_TRAINING_PLAN.md`):** Plan này thực thi trọn bộ Layer 6.4 + xây dựng & kiểm thử pipeline Local/Colab + chạy đo thật VRAM/thời gian (`--preflight`) + chạy đánh giá đầy đủ **Baseline E0** (`yolo26n.pt` COCO trên `valid` `2,726` ảnh) để bạn có số đo E0 chốt mục tiêu Layer 2 và sẵn lệnh bấm chạy full **E1** trên local. Không chạy full training E1–E5 trong lượt của agent.

---

## Scope

### In Scope

- **Layer 6.4 (`prepare_data.py` + `configs/data.yaml`):**
  - Tạo dataset sạch tại `modeling/data/processed/SoccerNet_v3_H250/` bằng hardlink (Windows) / symlink (Linux-Colab), áp dụng `modeling/data/interim/exclude_list.txt` loại đúng `10` ảnh trùng MD5 trên `train` (`14,358` train / `2,726` valid / `2,692` test), giữ nguyên `data/raw/` bất biến.
  - Tạo `modeling/configs/data.yaml` (portable theo `MODELING_ROOT`/`DATA_ROOT`).
- **Hệ thống Config phân lớp (Base + Hardware Profile Local/Colab + Run Configs E0–E5):**
  - `modeling/configs/hardware/local_rtx4060.yaml` (an toàn 8 GB VRAM / 15.2 GB RAM Windows)
  - `modeling/configs/hardware/colab.yaml` (sẵn sàng cho Colab + Drive + SSD `/content/data`)
  - `modeling/configs/train_e1_yolo26n_640.yaml`, `train_e2_yolo26n_1280.yaml`, `train_e3_yolo26n_p2_1280.yaml`, `train_e4_yolo26s_1280.yaml`, `train_e5_aug_1280.yaml`
  - `modeling/configs/eval_e0_baseline.yaml`
- **Module Training chống crash & ưu tiên quả banh (`modeling/src/training/` + `modeling/scripts/train.py`):**
  - `modeling/src/training/callbacks.py`: `BallCheckpointCallback` (ghi `monitor/ball_metrics.csv` mỗi epoch, lưu `weights/best_ball.pt`, theo dõi peak VRAM & thời gian epoch).
  - `modeling/src/training/runner.py`: cấu trúc output chuẩn `modeling/experiments/runs/<run_name>/{monitor/, val_eval/, weights/}`, hỗ trợ `--profile local|colab`, `--preflight` (đo VRAM & ước lượng thời gian trên `fraction=0.1`, 1 epoch), `--resume`, xử lý `YOLO_CONFIG_DIR`, `CUDA OOM` guard & dọn cache.
  - `modeling/scripts/train.py`: CLI gọn nhẹ cho Kỹ sư chạy full training ở local hoặc Colab.
- **Module Evaluation ưu tiên quả banh & Error Analysis (`modeling/src/evaluation/` + `modeling/scripts/evaluate.py`):**
  - `modeling/src/evaluation/metrics.py`: tính AP@0.5, AP@0.5:0.95, **AP11** (khớp paper gốc), Precision/Recall/F1 riêng cho `ball` và `person`, **Ball Center-Distance Precision/Recall (`r = 5 px`, `10 px`)**, **Ball FP/ảnh trên ảnh 0-ball**, quét ngưỡng `conf_ball` trên Validation, và hỗ trợ ánh xạ class COCO (`32 → 0`, `0 → 1`) cho **E0**.
  - `modeling/src/evaluation/error_analysis.py`: chấm Slice Error Analysis theo `modeling/experiments/eda/image_tags.csv` (5 lát cắt + in rõ `N` mỗi nhóm) và xuất **Error Gallery** (top FN/FP `ball` kèm ô phóng to 4× vào `val_eval/error_gallery/`).
  - `modeling/scripts/evaluate.py`: hỗ trợ chấm 1 checkpoint hoặc quét so sánh toàn bộ ứng viên (`best.pt`, `best_ball.pt`, `last.pt`, `epoch*.pt`) trong 1 run, xuất bảng xếp hạng chọn checkpoint theo đúng thứ tự ưu tiên `ball`.
- **Kiểm thử & Chạy Baseline E0:**
  - Unit tests: `modeling/tests/test_prepare_data.py`, `modeling/tests/test_eval_metrics.py`, `modeling/tests/test_training_config.py`.
  - Smoke Test: chạy `train.py` mini-subset (`limit/fraction` nhỏ, 2 epoch) cho `imgsz=640` và `imgsz=1280` (cả `yolo26n` và `yolo26n-p2`) trên RTX 4060 để đo **peak VRAM thật**, xác nhận không OOM, không tràn RAM, callback lưu `best_ball.pt` & `--resume` hoạt động đúng.
  - Chạy đánh giá đầy đủ **E0 (`yolo26n.pt` COCO trên toàn bộ `valid` `2,726` ảnh)** và lập `modeling/docs/pipelines/experiment.md` + `modeling/docs/pipelines/evaluation.md` ghi số đo E0 thật.
- **Cập nhật `.gitignore`, `modeling/docs/REPORT.md` (mục 6.4 & 7.1 đã xác minh các `[cần kiểm]`), log `.agents/logs/0002_training_setup.md` & knowledge extraction.**

### Out of Scope

- **Mọi chỉnh sửa trong `.agents/rules/*` (Cấm tuyệt đối)** và `.agents/tasks/0002_training/TASK.md`.
- Agent tự chạy **full training** E1, E2, E3, E4, E5 (chỉ chuẩn bị sẵn script/config đã test sạch và hướng dẫn 1 lệnh chạy cho Kỹ sư).
- Đánh giá trên tập **`test` (`2,692` ảnh)** — tuyệt đối không đụng tập `test` trong toàn bộ Plan này.
- Thay đổi dữ liệu gốc trong `modeling/data/raw/` hoặc đụng tới `backend/`, `frontend/`.
- Deployment / export ONNX / TensorRT (Layer 10).

---

## Work Breakdown

Thực thi tuần tự 7 bước độc lập, mỗi bước qua Self Audit theo `EXECUTION.md`:

### Step 1: Layer 6.4 — Chuẩn bị dữ liệu sạch không nhân bản (`prepare_data.py` & `configs/data.yaml`)
- Bổ sung `.gitignore` cho `modeling/.ultralytics/`, `modeling/experiments/runs/*/val_eval/error_gallery/`, và `modeling/models/pretrained/`.
- Viết `modeling/src/data/prepare.py` & CLI `modeling/scripts/prepare_data.py`:
  - Đọc `modeling/data/interim/exclude_list.txt` (`10` ảnh trùng MD5 trên `train`).
  - Tạo `modeling/data/processed/SoccerNet_v3_H250/{train,valid,test}/{images,labels}/` dùng **NTFS hardlink (`os.link`) trên Windows** và **symlink (`os.symlink`) trên Linux/Colab** → `0 MB` dung lượng đĩa thêm, loại đúng 10 ảnh trùng trên `train` (`14,358 / 2,726 / 2,692`), và đảm bảo Ultralytics ghi `labels.cache` hoàn toàn trong `data/processed/`, giữ `data/raw/` bất biến 100%.
  - Tạo `modeling/configs/data.yaml` (relative POSIX paths) + hàm sinh `runtime_data.yaml` tạm với đường dẫn tuyệt đối đã resolve qua `paths.py` (do Ultralytics cần path tuyệt đối hoặc `path:` rõ ràng khi chạy từ mọi `cwd` ở Local/Colab).
- Ghi xác nhận số lượng file đã link vào `modeling/data/processed/manifest_summary.json`.

### Step 2: Thiết kế hệ thống Config phân lớp Local / Colab & Run Configs (E0–E5)
- Tạo cấu hình phần cứng tách biệt (không hardcode trong code):
  - `modeling/configs/hardware/local_rtx4060.yaml`: `device: 0`, `amp: true`, `workers: 2`, `cache: false`, `nbs: 64`, `batch_by_imgsz` (khởi tạo bảo thủ và cập nhật sau khi đo VRAM thật ở Step 5).
  - `modeling/configs/hardware/colab.yaml`: `device: 0`, `amp: true`, `workers: 4`, `cache: false`, `nbs: 64`, hướng dẫn copy data về `/content/data` bằng `DATA_ROOT=/content/data`.
- Tạo cấu hình từng thí nghiệm (mỗi run chỉ đổi đúng **1** yếu tố; cố định `seed: 42`, `optimizer: MuSGD`, `lr0: 0.01`, `momentum: 0.9`, `lrf: 0.01`, `warmup_epochs: 3.0`, `weight_decay: 0.0005`, `patience: 15`, `save_period: 5`, `erasing: 0.0`, `agnostic_nms: false`, `val: true`):
  - `modeling/configs/eval_e0_baseline.yaml` (`yolo26n.pt` COCO, `imgsz: 640`, `coco_remap: {32: 0, 0: 1}`)
  - `modeling/configs/train_e1_yolo26n_640.yaml` (`yolo26n.pt`, `imgsz: 640`, `epochs: 60`)
  - `modeling/configs/train_e2_yolo26n_1280.yaml` (`yolo26n.pt`, `imgsz: 1280`, `epochs: 60`)
  - `modeling/configs/train_e3_yolo26n_p2_1280.yaml` (`yolo26n-p2.yaml` + load `yolo26n.pt`, `imgsz: 1280`, `epochs: 60`, hỗ trợ `--pilot` `fraction: 0.25`)
  - `modeling/configs/train_e4_yolo26s_1280.yaml` (`yolo26s.pt`, `imgsz: 1280`, `epochs: 60`, hỗ trợ `--pilot`)
  - `modeling/configs/train_e5_aug_1280.yaml` (từ cấu hình tốt nhất, điều chỉnh `scale: 0.25`, `mosaic: 0.5`, `close_mosaic: 20`, `hsv_h/s/v` nhẹ — tinh chỉnh theo Error Analysis thực tế sau E2/E3).

### Step 3: Cài đặt Training Engine chống crash & Ball-Priority Checkpoint (`modeling/src/training/` & `scripts/train.py`)
- **`modeling/src/training/callbacks.py`:**
  - `BallCheckpointCallback` gắn vào `on_fit_epoch_end`:
    - Đọc `validator.metrics.box.class_result(0)` (`ball`) và `class_result(1)` (`person`).
    - Ghi nối mỗi epoch vào `experiments/runs/<run_name>/monitor/ball_metrics.csv` (epoch, train/val losses, lr, `ball_P/R/AP50/AP50_95`, `person_P/R/AP50/AP50_95`, `ball_score`, `peak_vram_gb`, `epoch_time_sec`).
    - Lưu nguyên checkpoint Ultralytics sang `weights/best_ball.pt` mỗi khi `ball_score` đạt đỉnh mới (với điều kiện bảo vệ `person_AP50 >= person_guard`).
- **`modeling/src/training/runner.py` & `modeling/scripts/train.py`:**
  - Merge config `run_yaml` + `hardware_yaml` + CLI overrides (`--profile local|colab`, `--run-name`, `--resume`, `--preflight`, `--pilot`, `--fraction`, `--epochs`, `--batch`, `--workers`, `--root`, `--data-root`).
  - Tự thiết lập `YOLO_CONFIG_DIR` về `modeling/.ultralytics`, cố định seed, kiểm tra RAM trống & VRAM trước khi start (in cảnh báo rõ nếu RAM trống `< 4 GB` trên Windows).
  - Tổ chức artifact chuẩn quy ước `PROJECT_RULE.md`:
    - `experiments/runs/<run_name>/weights/` (`best.pt`, `best_ball.pt`, `last.pt`, `epoch*.pt`)
    - `experiments/runs/<run_name>/monitor/` (`args.yaml`, `results.csv`, `ball_metrics.csv`, training curves, `run_env.json` ghi GPU, VRAM, phiên bản `torch`/`ultralytics`, peak VRAM, thời gian/epoch)
    - `experiments/runs/<run_name>/val_eval/` (dành cho Step 4)
  - Chế độ **`--preflight`**: chạy 1 epoch trên `fraction=0.1`, đo & in `peak_vram_gb`, `margin_vram_gb`, và thời gian dự kiến cho 1 epoch full + toàn bộ run; fail sớm nếu VRAM sát trần (`> 7.2 GB / 8.0 GB`).
  - Chế độ **`--resume`**: khôi phục mượt từ `experiments/runs/<run_name>/weights/last.pt` sau sự cố mất điện/restart máy.
  - Ghi log rõ số tensor transfer `Transferred X/Y items` (và riêng tỷ lệ transfer backbone `0..10`) khi chạy E3 P2.

### Step 4: Cài đặt Bộ Evaluation ưu tiên quả banh & Slice Error Analysis (`modeling/src/evaluation/` & `scripts/evaluate.py`)
- **`modeling/src/evaluation/metrics.py`:**
  - Chạy inference batch=1 (hoặc batch cấu hình, ghi rõ vào report để so công bằng với paper `2311.06892v1.pdf`), đo thời gian trung bình (ms/ảnh: inference vs tổng tiền xử lý).
  - Hỗ trợ `coco_remap` cho E0 (`COCO 32 sports ball → 0 ball`, `COCO 0 person → 1 person`, bỏ qua 78 class COCO còn lại).
  - Tính đầy đủ và nhất quán bằng 1 code đánh giá chung cho mọi run:
    - Per-class **`AP@0.5`**, **`AP@0.5:0.95`** (COCO 101-point), **`AP11`** (11-point IoU > 0.5 khớp `FootAndBall` / `2311.06892v1.pdf`), `Precision`, `Recall`, `F1`.
    - **Ball Center-Distance Precision / Recall** ở bán kính `r = 5 px` (khớp Table I paper gốc) và `r = 10 px`, có quét bảng ngưỡng `conf_ball ∈ [0.05, 0.10, ..., 0.60]` trên Validation.
    - **Ball False Positives / ảnh trên 524 ảnh `valid` không có bóng (`0 ball`)** theo từng ngưỡng `conf_ball`!
    - So sánh trực tiếp hiệu quả khi tách ngưỡng `(conf_ball*, conf_person*)`.
- **`modeling/src/evaluation/error_analysis.py`:**
  - Join kết quả dự đoán trên `valid` với `modeling/experiments/eda/image_tags.csv` để báo cáo per-slice (`ball` Recall@5px, `ball` Precision@5px, `ball` AP@0.5, kèm số lượng mẫu `N` từng nhóm):
    1. `ball_size_bin` (`tiny`, `small`, `medium`, `large`)
    2. Chồng lấn `ball`–`person` (`isolated IoA=0`, `touching IoA>0`, `heavy IoA>=0.5`, `inside IoA>=0.95`)
    3. `is_replay` (`Live` vs `Replay`)
    4. Vị trí khung hình (`center` vs `border` — theo insight EDA!)
    5. `resolution` (`1280x720` vs `1920x1080`) và `league`
  - Xuất **Error Gallery** tại `val_eval/error_gallery/`: top 20 ảnh `ball` False Negative (bỏ sót) và top 20 ảnh `ball` False Positive (báo nhầm trên ảnh `0-ball` hoặc báo lệch tâm) kèm ô phóng to 4× vùng GT/dự đoán.
- **`modeling/scripts/evaluate.py`:**
  - Chế độ `--checkpoint <path>` (chấm 1 weight) và chế độ `--compare-run <run_name>` (tự quét `best.pt`, `best_ball.pt`, `last.pt`, `epoch*.pt`, xuất bảng so sánh `val_eval/checkpoint_comparison.csv` và đề xuất checkpoint tốt nhất theo thứ tự ưu tiên quả banh!).
  - **Khóa bảo vệ chống Test Leakage:** mặc định `--split valid`; muốn chạy `--split test` phải truyền thêm cờ tường minh `--confirm-final-test-once` và ghi cảnh báo đậm trong log.

### Step 5: Viết Unit Tests & Chạy Kiểm thử 2 Tầng (Smoke Test → Normal Test + Đo VRAM thật)
- Tạo unit tests:
  - `modeling/tests/test_prepare_data.py`: kiểm tra hardlink/symlink loại đúng `exclude_list.txt`, không sửa `data/raw/`, tạo `data.yaml` hợp lệ.
  - `modeling/tests/test_eval_metrics.py`: kiểm tra tính `AP11`, `AP@0.5`, `AP@0.5:0.95`, Center-Distance `r=5px`, FP/ảnh trên ảnh `0-ball`, `coco_remap`, và join slice `image_tags.csv`.
  - `modeling/tests/test_training_config.py`: kiểm tra merge config `base + local/colab`, `BallCheckpointCallback` chọn đúng epoch `best_ball.pt` ngay cả khi `person` kéo `fitness` lệch sang epoch khác, và khóa chống chạy nhầm `--split test`.
- **Smoke Test (trên GPU RTX 4060 local thật):**
  1. `pytest modeling/tests/ -v` pass 100%.
  2. `python modeling/scripts/prepare_data.py` → xác minh `14,358 / 2,726 / 2,692`, `0 MB` thêm, `data/raw/` không đổi.
  3. Tải `yolo26n.pt` vào `modeling/models/pretrained/yolo26n.pt` (theo Assumption 1).
  4. Chạy **Smoke Train 2 epoch trên `fraction=0.02`** (~287 ảnh) cho cả 3 cấu hình trọng yếu để **đo Peak VRAM & xác nhận 0 crash + test `--resume`**:
     - `E1` (`yolo26n`, `imgsz=640`, `batch=16`)
     - `E2` (`yolo26n`, `imgsz=1280`, đo `batch=8` vs `batch=4`)
     - `E3` (`yolo26n-p2`, `imgsz=1280`, đo `batch=4` vs `batch=2` + xác minh log `Transferred X/Y items`)
     - Test `--resume` từ `last.pt` chạy thêm 1 epoch không lỗi, kiểm tra `best.pt`, `best_ball.pt`, `last.pt`, `monitor/ball_metrics.csv` tồn tại đầy đủ.
  5. Cập nhật `batch` an toàn đã đo thật vào `modeling/configs/hardware/local_rtx4060.yaml` (bảo đảm dư `>= 1.2 GB` VRAM).
- **Normal Test (Chấm Baseline E0 đầy đủ trên Validation):**
  - Chạy `python modeling/scripts/evaluate.py --config configs/eval_e0_baseline.yaml --split valid` trên đủ **`2,726` ảnh `valid`** để lấy mốc số đo thật đầu tiên của `yolo26n.pt` COCO (có ánh xạ `32→0`, `0→1`, đo đủ AP, Center-Recall `r=5px`, FP/ảnh `0-ball`, 5 slice + Error Gallery).

### Step 6: Cập nhật Tài liệu Pipeline & Lệnh chạy Full Training cho Kỹ sư
- Tạo:
  - `modeling/docs/pipelines/experiment.md`: bảng so sánh các run (ghi số đo thật của **E0**, các cột E1–E5 để chờ sau khi Kỹ sư chạy full) + bảng VRAM/ước lượng thời gian đo thật trên RTX 4060 8 GB.
  - `modeling/docs/pipelines/evaluation.md`: báo cáo chi tiết đánh giá **E0** trên `valid` (per-class, Center-Recall `r=5px`, FP/ảnh trên 524 ảnh 0-ball, 5 lát cắt slice) để Kỹ sư chốt ngưỡng mục tiêu Layer 2.
- Cập nhật `modeling/docs/REPORT.md`: điền mục `6.4` thực tế + mục `7.1` với toàn bộ thông tin đã kiểm chứng trong source `ultralytics 8.4.215` (xóa các tag `[cần kiểm]` đã verify), cập nhật `modeling/README.md` với lệnh chạy Local (`--preflight`, full `E1`, `--resume`, `evaluate.py --compare-run`) và Colab.

### Step 7: Logging & Knowledge Extraction
- Ghi log thực thi & bằng chứng Smoke/Normal Test vào `.agents/logs/0002_training_setup.md`.
- Trích xuất tri thức kiểm chứng (VRAM thật của YOLO26/P2 ở 640 & 1280 trên RTX 4060 8 GB, hành vi `fitness`, `labels.cache`, `STAL`) vào `.agents/knowledge_extraction/0002_yolo26_local_training_and_ball_eval.md`.

---

## Risks

| Rủi ro | Tác động | Cách xử lý |
| :--- | :--- | :--- |
| **RAM hệ thống thấp (`15.2 GB`, hiện trống `2.5 GB`) khi mở nhiều worker Windows** | Crash `WinError 1455` (paging file too small) hoặc treo máy giữa chừng | Khóa mặc định `workers: 2`, `cache: false`, pre-check RAM trống trước khi start và in cảnh báo rõ; cho phép hạ `--workers 0` nếu cần |
| **CUDA OOM trên RTX 4060 8 GB VRAM ở `imgsz=1280` (đặc biệt `yolo26n-p2` / `yolo26s`)** | Crash ở epoch 1 hoặc lúc chuyển sang Validation | Không dùng `batch=-1`; đo trực tiếp peak VRAM cho từng `(model, imgsz)` ngay ở Step 5 Smoke Test, chọn micro-batch an toàn dư `>= 1.2 GB` VRAM + dùng `nbs: 64` (gradient accumulation) + `amp: true` |
| **Laptop quá nhiệt / tắt máy / sleep khi train dài nhiều giờ** | Mất tiến độ training | `save_period: 5` + `last.pt` mỗi epoch + lệnh `--resume` đã kiểm chứng ở Smoke Test; cung cấp `--preflight` đo trước tổng thời gian dự kiến |
| **`Ultralytics` ghi `labels.cache` đè vào `data/raw/` hoặc lỗi `AppData\Roaming\Ultralytics`** | Vi phạm bất biến `raw/` hoặc crash `WinError 5` | Dùng NTFS hardlink tại `data/processed/` để `.cache` tạo trong `data/processed/`; cấu hình `YOLO_CONFIG_DIR` về `modeling/.ultralytics` |
| **`best.pt` mặc định tối ưu `mAP@0.5:0.95` trung bình 2 class làm tụt Recall `ball`** | Chọn nhầm checkpoint kém cho quả banh | Callback lưu song song `best_ball.pt` theo điểm ưu tiên bóng + `save_period: 5` + `evaluate.py --compare-run` chấm toàn bộ ứng viên theo Center-Recall `r=5px`, Ball AP@0.5 và FP/ảnh 0-ball |
| **Chưa tải sẵn `yolo26n.pt` (cần mạng 1 lần)** | Chưa chạy được Smoke Test với weights pretrained | Xác nhận ở Assumption 1 để tải 1 lần vào `modeling/models/pretrained/yolo26n.pt` (đã ignore Git) |

---

## Validation

Tuân thủ 2 tầng kiểm thử theo `TESTING.md`:

1. **Smoke Test (chạy trước):**
   - `pytest modeling/tests/ -v` pass 100% (`test_paths`, `test_data_audit`, `test_prepare_data`, `test_eval_metrics`, `test_training_config`).
   - `prepare_data.py` tạo đúng `14,358 / 2,726 / 2,692` hardlink trong `data/processed/`, `data/raw/` không thay đổi byte nào.
   - Smoke train 2 epoch (`fraction=0.02`) trên RTX 4060 pass **0 crash / 0 OOM** cho `E1 (640)`, `E2 (1280)`, `E3 (P2 1280)`, ghi đủ `monitor/ball_metrics.csv`, `weights/{best,best_ball,last}.pt`, và `--resume` chạy nối tiếp thêm 1 epoch thành công.
2. **Normal Test (sau khi Smoke Test pass):**
   - Đánh giá đầy đủ **Baseline E0** (`yolo26n.pt` COCO) trên toàn bộ **`2,726` ảnh `valid`** thành công, sinh đủ báo cáo per-class, AP11, Center-Recall `r=5px`, bảng quét `conf_ball`, FP/ảnh trên 524 ảnh `0-ball`, 5 lát cắt slice theo `image_tags.csv` và Error Gallery.
   - Chạy `evaluate.py --compare-run` trên run smoke để xác nhận bảng so sánh `best.pt` vs `best_ball.pt` vs `last.pt` hoạt động chính xác end-to-end.
3. **Acceptance Criteria:**
   - Không có bất kỳ file nào trong `.agents/rules/*` hay `.agents/tasks/0002_training/TASK.md` bị sửa.
   - Đã đo thật và chốt cấu hình `batch`/`workers` không crash trên RTX 4060 8 GB cho `640` và `1280` (`yolo26n`, `yolo26n-p2`).
   - Có đầy đủ số đo thật của **E0** trên Validation để Kỹ sư chốt ngưỡng mục tiêu và có sẵn 1 dòng lệnh chạy full **E1** tại local (và sẵn profile `--profile colab`).

---

## Deliverables

- **Data Prep (Layer 6.4):** `modeling/src/data/prepare.py`, `modeling/scripts/prepare_data.py`, `modeling/configs/data.yaml`, `modeling/data/processed/SoccerNet_v3_H250/` (hardlinks, ignored Git).
- **Configs:** `modeling/configs/hardware/{local_rtx4060.yaml, colab.yaml}`, `modeling/configs/{eval_e0_baseline.yaml, train_e1_yolo26n_640.yaml, train_e2_yolo26n_1280.yaml, train_e3_yolo26n_p2_1280.yaml, train_e4_yolo26s_1280.yaml, train_e5_aug_1280.yaml}`.
- **Training & Evaluation Code:**
  - `modeling/src/training/{__init__.py, callbacks.py, runner.py}`, `modeling/scripts/train.py`
  - `modeling/src/evaluation/{__init__.py, metrics.py, error_analysis.py}`, `modeling/scripts/evaluate.py`
- **Tests:** `modeling/tests/{test_prepare_data.py, test_eval_metrics.py, test_training_config.py}`.
- **Baseline E0 Artifacts & Docs:**
  - `modeling/experiments/runs/e0_yolo26n_coco_640/val_eval/` (metrics JSON/CSV, conf sweep, slice report, error gallery)
  - `modeling/docs/pipelines/{experiment.md, evaluation.md}`
  - Cập nhật `modeling/docs/REPORT.md` & `modeling/README.md`
  - `.agents/logs/0002_training_setup.md` & `.agents/knowledge_extraction/0002_yolo26_local_training_and_ball_eval.md`

---

## Estimated Impact

- **File/thư mục tạo mới hoặc cập nhật:**
  - `.gitignore` (thêm ignore cho `modeling/.ultralytics/`, `modeling/experiments/runs/*/val_eval/error_gallery/`, `modeling/models/pretrained/`)
  - `modeling/src/data/prepare.py`, `modeling/scripts/prepare_data.py`
  - `modeling/src/training/*`, `modeling/scripts/train.py`
  - `modeling/src/evaluation/*`, `modeling/scripts/evaluate.py`
  - `modeling/configs/data.yaml`, `modeling/configs/hardware/*`, `modeling/configs/{eval_e0_*, train_e1..e5_*}.yaml`
  - `modeling/tests/test_{prepare_data, eval_metrics, training_config}.py`
  - `modeling/docs/pipelines/{experiment.md, evaluation.md}`, `modeling/docs/REPORT.md`, `modeling/README.md`
  - `.agents/logs/0002_training_setup.md`, `.agents/knowledge_extraction/0002_yolo26_local_training_and_ball_eval.md`
- **File/thư mục KHÔNG đụng tới (Tuyệt đối):**
  - **Toàn bộ `.agents/rules/*` (nghiêm cấm chỉnh sửa)**
  - `.agents/tasks/0002_training/TASK.md` và `.agents/tasks/0001_modeling/*`
  - Toàn bộ `modeling/data/raw/SoccerNet_v3_H250/{train,valid,test}/` (chỉ đọc)
  - `backend/`, `frontend/`, `README.md` ở root
  - Tập `test` (`2,692` ảnh — tuyệt đối không chấm trong Plan này)

---

## Approval Gate (Bắt buộc)

- **Approved** bởi Kỹ sư (`2026-12-01`) với yêu cầu bổ sung: giao đủ script chạy smoke test & fine-tune có progress bar; Kỹ sư sẽ reset máy trước khi chạy full fine-tuning để giải phóng ~8 GB RAM.

---

## Execution Progress & Final Verification (`v0.1.2` — DONE)

- [x] **Step 1:** Layer 6.4 (`prepare.py`, `prepare_data.py`, `configs/data.yaml`, `configs/exclude_train_md5_dups.txt`, NTFS hardlink `14,358 / 2,726 / 2,692`, `data/raw/` bất biến 100%).
- [x] **Step 2:** Hardware profiles (`local_rtx4060.yaml` cập nhật `workers: 0` sau khi phát hiện bẫy `WinError 1455` từ `workers*2` validation spawning trên Windows; `colab.yaml`) & configs `E0`–`E5`.
- [x] **Step 3:** Crash-safe trainer (`runner.py`, `callbacks.py`, `train.py`, `smoke_train.py`, `download_pretrained.py`) với Windows low-RAM guard, `best_ball.pt` callback, `strip_optimizer`, `--preflight` tách train/val ETA, `--pilot`, `--resume` guard.
- [x] **Step 4:** Ball-priority evaluation (`metrics.py`, `error_analysis.py`, `evaluate.py`) với COCO remap, AP11/COCO AP, Center-Distance `r=5px`/`10px`, `0-ball` FP/img, 7 lát cắt `image_tags.csv`, Error Gallery 4× zoom, `--compare-run`, và khóa cứng `--split test`.
- [x] **Step 5:** `pytest modeling/tests/ -v` (**17/17 PASSED**); GPU Smoke Test Suite pass 100% (`E1 640`: `2.57 GB`, `E1 --resume`: `2.60 GB`, `E2 1280`: `3.08 GB`, `E3 P2 1280`: `5.05 GB`, transfer `360/902` = `240/240` backbone); Baseline **E0** full `valid` (`2,726` ảnh): `Ball AP@0.5 = 0.1843`, `AP11 = 0.2159`, `Center r=5px R = 0.2308`, `0-ball FP = 0.1927/img`, `Person AP@0.5 = 0.8607`.
- [x] **Step 6:** Hoàn thiện `modeling/docs/pipelines/{experiment.md, evaluation.md}`, cập nhật `modeling/docs/REPORT.md` (Section 6.4 & 7.1–7.3, sạch `[cần kiểm]`) và `modeling/README.md`.
- [x] **Step 7:** Ghi `.agents/logs/0002_training_setup.md`, `.agents/knowledge_extraction/0002_yolo26_local_training_and_ball_eval.md`, và kiểm tra sạch `git status`.
