# Experiment Log & Model Comparison — SoccerNet_v3_H250 (YOLO26)

> **Quy tắc bất biến:**
> - Toàn bộ bảng so sánh, chọn checkpoint và chọn ngưỡng `conf_ball*` chỉ thực hiện trên tập **Validation (`2,726` ảnh, `2,205` GT balls, `36,834` GT persons, `524` ảnh 0-ball)**.
> - Tập **Test (`2,692` ảnh, `2,108` GT balls, `38,004` GT persons, `584` ảnh 0-ball)** bị khóa cứng (`--confirm-final-test-once`) và chỉ chấm **1 lần duy nhất** trên mô hình chốt cuối (**E2 `best_ball.pt`**, giữ nguyên ngưỡng `conf_ball* = 0.20` đã chọn trên Validation — **0% Test Set Leakage**).
> - Mọi số liệu đều đo trực tiếp trên phần cứng thật (RTX 4060 Laptop 8 GB VRAM) bằng cùng bộ mã `modeling/scripts/evaluate.py`.

---

## 1. Môi trường thực thi đã kiểm chứng (Local Windows & Colab Portable)

| Thông số | Local Laptop (đã chạy E0, E1, E2) | Google Colab (profile `colab.yaml`) |
| :--- | :--- | :--- |
| **OS / Python** | Windows 11 / Python `3.13.14` (8C/16T CPU) | Linux / Colab Runtime |
| **Framework** | PyTorch `2.15.0+cu132` (CUDA `13.2`), Ultralytics `8.4.215` | PyTorch + Ultralytics 8.4.x |
| **GPU / VRAM** | **NVIDIA GeForce RTX 4060 Laptop GPU (`8.00 GB` VRAM)** | T4 (`16 GB`) / L4 (`24 GB`) / A100 (`40 GB`) |
| **System RAM** | `15.19 GB` tổng (`~8.1 GB` trống khi chạy thuần Terminal) | `12.7–51 GB` |
| **Dataset (`data/processed/`)** | `14,358` train / `2,726` valid / `2,692` test (**NTFS hardlink**, `0` byte đĩa thừa) | **POSIX symlink** (`0` byte đĩa thừa, SSD `/content/data`) |
| **DataLoader `workers`** | **`4` cho Train / `0` cho Val (`WindowsSafeDetectionTrainer`)** — 0 lỗi `WinError 1455` | `4` (Linux `fork`) |
| **Nominal Batch Size (`nbs`)** | `64` (tự cộng dồn gradient, giữ effective batch cố định giữa E1 và E2) | `64` |

### Giải pháp High-Throughput Terminal Mode chống `WinError 1455` (đã xác minh suốt ~7.8 giờ train thật)

- `DetectionTrainer.get_dataloader` mặc định của Ultralytics nhân đôi `workers * 2` cho validation, làm Windows `spawn` tạo đồng thời `3 × workers` tiến trình CUDA gây crash `WinError 1455` (paging file).
- `WindowsSafeDetectionTrainer` trong `modeling/src/training/runner.py` giữ đủ **`workers=4`** cho train và ép **`workers=0`** cho validation + `final_eval`, kết hợp 3-tier Adaptive RAM Guard (`>=6 GB → 4`, `3.5–6 GB → 2`, `<3.5 GB → 0`).
- **Kết quả vận hành thực tế:** Cả **E1 (80 epoch, 3.46 giờ)** và **E2 (28 epoch, 4.37 giờ)** đều chạy liên tục **0 crash, 0 OOM, 0 tụt tốc WDDM**.

---

## 2. Hiệu năng Training & Peak VRAM đo thực tế trên RTX 4060 8 GB

| Run | Kiến trúc | `imgsz` | Micro-`batch` | Accumulate (`nbs=64`) | Epochs thực chạy | Peak VRAM Reserved | Dư VRAM (trên 8 GB) | Tốc độ trung bình | Tổng thời gian | Trạng thái |
| :--- | :--- |---:|---:|---:|:---|---:|---:|:---|:---|:---|
| **E0** | `yolo26n.pt` (COCO) | 640 | — | — | 0 (Zero-Shot) | — | — | Eval `22.66 ms/img` | ~1.0 phút | ✅ Done |
| **E1** | `yolo26n` (`2.50M` train / `2.39M` fused) | 640 | **32** | 2× | **80 / 80** | **5.30 GB** | **2.70 GB** | **`154.7 s/ep`** (~2.58 phút/ep) | **`3.46 giờ`** (`12,447 s`) | ✅ Done (Full) |
| **E2** | `yolo26n` (`2.50M` train / `2.39M` fused) | 1280 | **8** | 8× | **28 / 80** *(dừng sạch, còn `--resume`)* | **6.03 GB** | **1.97 GB** | **`562.0 s/ep`** (~9.37 phút/ep) | **`4.37 giờ`** (`15,736 s`) | ✅ Stopped Early Cleanly (Lower Bound, Resumable) |
| *E3 (Smoke)* | `yolo26n-p2` (`2.66M`, `9.5 GFLOPs`) | 1280 | 4 | 16× | Smoke 2 ep | 5.04 GB | 2.96 GB | Transfer `360/902` (`240/240` backbone) | Smoke pass | Pending (Next step) |
| *E4 (Probe)* | `yolo26s` (~10M) | 1280 | 4 | 16× | VRAM probe | 5.71 GB | 2.29 GB | 0 OOM | Probe pass | Pending (Optional) |

![01. Training Dynamics E1 vs E2](../../experiments/comparison/plots/01_training_curves_e1_vs_e2.png)

**Nhận xét đường cong hội tụ (`monitor/results.csv` & `monitor/ball_metrics.csv`):**
1. **Xác nhận ngay giả thuyết độ phân giải của EDA:** Ngay ở **Epoch 1**, **E2 (`1280`)** đạt `Ball AP@0.5 = 0.4804` và `Ball AP@0.5:0.95 = 0.2085` (Ultralytics val) — **ngang bằng toàn bộ E1 (`640`) sau khi đã hội tụ 80 epoch** (`0.4821` / `0.2141`).
2. **E1 (`640`) đã bão hòa hoàn toàn:** `Ball AP@0.5` tăng nhanh từ `0.2116` (Ep 1) → `0.4829` (Ep 62) → đi ngang quanh `0.478–0.483` suốt Ep 60–80 (kể cả sau `close_mosaic` ở Ep 70), `val/box_loss` giữ ổn định tại `1.021` (không overfit). Điều này chứng minh trần hiệu năng của `imgsz=640` đã chạm ngưỡng vật lý do `59.48%` bóng bị nén `< 8 px`.
3. **E2 (`1280`) vẫn đang tăng đều tại Epoch 28 (cận dưới trung thực):** `val/box_loss` giảm liên tục `1.032 → 0.946`, `val/cls_loss` giảm `0.488 → 0.396`, và `Ball AP@0.5` vừa lập đỉnh mới ngay ở **Epoch 28 (`0.6403`, `AP@0.5:0.95 = 0.3103`, `ball_score = 0.5357`)**. Do giới hạn thời gian báo cáo (còn 52 epoch ≈ 8.1 giờ), E2 được dừng sạch sau Ep 28 (`last.pt` giữ nguyên vẹn để `--resume` sau báo cáo).

---

## 3. Chiến lược Checkpoint ưu tiên Quả Banh (Bằng chứng thực nghiệm trên E1 & E2)

`Metric.fitness()` mặc định của Ultralytics `8.4.215` chấm `w = [0, 0, 0, 1]` (**100% `mAP@0.5:0.95` trung bình 2 class**), khiến `person` dễ chi phối `best.pt`.

| Run | Ứng viên Checkpoint | Epoch | Ball Rank Score | Ball Center R (`r=5px`) | Ball Center P (`r=5px`) | `conf_ball*` | 0-Ball FP/img | Ball AP@0.5 | Ball AP11 | Ball AP@0.5:0.95 | Person AP@0.5 | Person AP@0.5:0.95 |
| :--- | :--- |---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E1** (`640`) | `best.pt` *(default fitness)* | 68 | **0.48935** | **0.57143** | **0.80563** | `0.25` | **0.1317** | **0.48161** | **0.49026** | **0.20941** | 0.95639 | **0.71097** |
| **E1** (`640`) | `best_ball.pt` *(BallMonitor)* | 63 | 0.48710 | 0.57007 | 0.80166 | `0.25` | 0.1374 | 0.48067 | 0.48884 | 0.20853 | **0.95647** | 0.71087 |
| **E2** (`1280`) | **`best_ball.pt` (`== best.pt`)** | **28** | **0.61837** | **0.73968** | **0.84116** | **`0.20`** | **0.2023** | **0.63815** | **0.61480** | **0.30247** | **0.96623** | **0.72982** |

- Ở **E1**, `best.pt` (Ep 68) và `best_ball.pt` (Ep 63) sát nhau trong sai số `~0.001` (`best.pt` nhỉnh hơn `+0.0009` AP@0.5 và giảm `-0.0057` FP/ảnh không bóng).
- Ở **E2**, trong suốt Ep 24–27, `best_ball.pt` giữ đúng đỉnh bóng tại Ep 24 (`Ball AP@0.5 = 0.6331`) khi `best.pt` bị `person` kéo ghi đè sang Ep 26 (`Ball AP@0.5 = 0.6255`); đến **Epoch 28**, cả `ball_score` (`0.5357`) lẫn `fitness` (`0.5285`) cùng đạt đỉnh mới nên `best_ball.pt`, `best.pt` và `last.pt` cùng hội tụ tại **Epoch 28**.

---

## 4. Bảng tổng hợp các thí nghiệm (Unified `evaluate.py` & Đối chiếu Paper Table I)

![02. Ablation E0 → E1 → E2 vs Paper Table I](../../experiments/comparison/plots/02_ablation_e0_e1_e2_vs_paper.png)

### 4.1 So sánh Ablation có kiểm soát trên Validation (`2,726` ảnh, cùng mã đánh giá)

| Run | Mô hình | `imgsz` | Yếu tố đổi (1 biến / run) | Trạng thái | Ball AP@0.5 | Ball AP11 | Ball AP@0.5:0.95 | Ball Center R (`r=5px`) | Ball Center P (`r=5px`) | `conf_ball*` | 0-Ball FP/img (`N=524`) | Person AP@0.5 | Person AP@0.5:0.95 | Latency Batch=1 (infer / total) |
| :--- | :--- |---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | `yolo26n.pt` (COCO, remap `32→0, 0→1`) | 640 | Baseline zero-shot | ✅ Done | 0.1843 | 0.2159 | 0.0816 | 0.2308 | 0.4825 | `0.20` | 0.1927 (`83.2%` clean) | 0.8607 | 0.5644 | `13.81 / 22.66 ms` |
| **E1** | `yolo26n` fine-tune (`best.pt`, Ep 68/80) | 640 | + Domain fine-tune | ✅ Done | 0.4816 | 0.4903 | 0.2094 | 0.5714 | 0.8056 | `0.25` | **0.1317** (`88.0%` clean) | 0.9564 | 0.7110 | `14.16 / 22.42 ms` |
| **E2** | **`yolo26n` fine-tune (`best_ball.pt`, Ep 28/80)** | **1280** | **+ Nâng `imgsz` `640 → 1280`** | **✅ Selected** | **0.6381** | **0.6148** | **0.3025** | **0.7397** | **0.8412** | **`0.20`** | 0.2023 (`80.9%` clean)* | **0.9662** | **0.7298** | `17.91 / 29.89 ms` |
| **E3** | `yolo26n-p2` fine-tune | 1280 | + Head `P2` (stride 4) | Pending (Next) | — | — | — | — | — | — | — | — | — | — |
| **E4** | `yolo26s` fine-tune | 1280 | + Model lớn hơn (`n → s`) | Pending (Optional) | — | — | — | — | — | — | — | — | — | — |
| **E5** | Best model + `scale=0.25, mosaic=0.5` | 1280 | + Augmentation thân thiện bóng nhỏ | Pending (Next) | — | — | — | — | — | — | — | — | — | — |

*\*Ghi chú vận hành E2 trên Validation: tại `conf_ball = 0.25`, E2 giữ F1 gần như y hệt (`0.78713` vs `0.78716` ở `0.20`), `Recall r=5px = 0.7211`, `Precision = 0.8665`, và giảm báo nhầm `0-ball FP/img` xuống còn **`0.1641`** (`84.73%` ảnh 0-ball sạch).*

### 4.2 Kết quả Held-Out Test chính thức (1 lần duy nhất) vs Moutselos & Maglogiannis (2023) Table I

Cùng tập **Test `SoccerNet_v3_H250` (`2,692` ảnh, `2,108` GT balls, `38,004` GT persons)**. Với E2, ngưỡng `conf_ball* = 0.20` được **khóa cứng từ Validation** (không tune theo Test):

| Mô hình (Tập Test — `2,692` ảnh) | Số tham số | Epochs | Person AP11 | Person COCO mAP | Ball AP11 | Ball COCO mAP | Ball Center R (`r=5px`) | Ghi chú |
| :--- |---:|---:|---:|---:|---:|---:|---:|:---|
| FootAndBall gốc *(Paper Table I)* | 0.20M | — | 0.3254 | 0.0771 | 0.0096 | 0.0003 | 0.022 | Pretrained cũ |
| FootAndBall train lại *(Paper Table I)* | 0.20M | 200 | 0.3905 | 0.1045 | 0.0165 | 0.0029 | 0.678 | Box không khít, person yếu |
| YOLOv8n gốc @ 640 *(Paper Table I)* | 3.01M | 0 | 0.7127 | 0.5195 | 0.1333 | 0.0370 | 0.118 | Zero-shot COCO |
| YOLOv8n fine-tune @ 640 *(Paper Table I)* | 3.01M | ≤100 | 0.9052 | 0.6824 | 0.3093 | 0.1207 | 0.410 | Paper baseline 640 |
| **YOLOv8n fine-tune @ 1200 *(Paper Table I)*** | **3.01M** | **56** | **0.9058** | **0.7025** | **0.5361** | **0.2362** | **0.707** | **Mốc mạnh nhất của Paper** |
| **E2 — YOLO26n @ 1280 (Ours, `best_ball.pt`)** | **2.39M** *(fused)* | **28 / 80** | **0.9054** *(AP@0.5: 0.9641)* | **0.7123** | **0.6301** *(+0.094)* | **0.2745** *(+0.038)* | **0.7467** *(+4.0 pts @ Val `conf=0.20`)* | **Nhẹ hơn 20.5%, chạy 1/2 epoch, vượt toàn diện về `ball` & `person COCO mAP`** |

---

## 5. Nhật ký vòng thí nghiệm

- **Vòng 0 (Setup + Smoke Test + Baseline E0 — Hoàn thành):**
  - Chuẩn bị `data/processed/SoccerNet_v3_H250` bằng NTFS hardlink (`14,358 / 2,726 / 2,692`), pass 17/17 unit tests & GPU Smoke Test Suite (`E1`, `E1 --resume`, `E2`, `E3 P2`).
  - Baseline **E0** trên `valid` (`2,726` ảnh): `Ball AP@0.5 = 0.1843`, `AP11 = 0.2159`, `Center r=5px R = 0.2308`, `Person AP@0.5 = 0.8607`. Ba nút thắt chính: bóng dính người (`3.19%` Recall), ảnh 1080p/live bị nén ở 640 (`0.1454` AP@0.5), và bóng motion blur.
- **Vòng 1 (Full Fine-Tune E1 `yolo26n @ 640`, 80/80 epochs — Hoàn thành):**
  - Chạy trọn 80 epoch (`3.46 giờ`, Peak VRAM `5.30 GB`, 0 crash).
  - Kết quả Validation (`best.pt`): `Ball AP@0.5 = 0.4816` (**+0.297** vs E0), `AP11 = 0.4903`, `Ball AP@0.5:0.95 = 0.2094`, `Center r=5px R = 0.5714` (**+34.1 pts**), `0-ball FP = 0.1317/img`, `Person AP@0.5 = 0.9564`.
  - Lỗi còn lại sau E1: `heavy_or_inside_person` vẫn thấp (`29.17%` Recall), và `1920x1080` (`51.41%`) tụt `-8.1 pts` so với `1280x720` (`59.48%`) → khẳng định phải nâng độ phân giải ở **E2 (`1280`)**.
- **Vòng 2 (Fine-Tune E2 `yolo26n @ 1280`, dừng sạch tại Epoch 28/80 — Hoàn thành & Chốt báo cáo):**
  - Chạy đến Ep 28/80 (`4.37 giờ`, Peak VRAM `6.03 GB`, 0 crash; dừng sạch do ràng buộc thời gian báo cáo, giữ nguyên `last.pt` cho `--resume`).
  - Kết quả Validation (`best_ball.pt`, Ep 28): **`Ball AP@0.5 = 0.6381`** (**+0.157** vs E1, **3.46×** E0), **`AP11 = 0.6148`**, **`Ball AP@0.5:0.95 = 0.3025`**, **`Center r=5px R = 0.7397`** (**+16.8 pts** vs E1), `Person AP@0.5 = 0.9662` (`AP@0.5:0.95 = 0.7298`).
  - Đặc biệt: nâng `640 → 1280` kéo `heavy_or_inside_person` Recall tăng gấp đôi (**`29.17% → 59.31%`**), `1920x1080` nhảy từ `51.41% → 71.26%`, `tiny (< 10 px)` đạt **`75.12%`**, `small (10–16 px)` đạt **`76.22%`**.
  - **Chấm Test 1 lần duy nhất (`2,692` ảnh, khóa ngưỡng Val `conf_ball* = 0.20`):** **`Ball AP11 = 0.6301`**, **`Ball AP@0.5 = 0.6305`**, **`Ball COCO mAP = 0.2745`**, **`Ball Center r=5px R = 0.7467`**, `0-ball FP/img = 0.1849`, **`Person AP11 = 0.9054`**, **`Person COCO mAP = 0.7123`** — **vượt mốc YOLOv8n @ 1200 (Ep 56) của paper gốc** với số tham số nhẹ hơn 20.5% và mới chạy 28/80 epoch!
- **Hướng đi tiếp theo sau báo cáo (Layer 9):**
  1. Chạy `--resume` nốt E2 từ Epoch 29 → 80 (hạ LR sâu + 10 epoch `close_mosaic`) để thu hồi trọn phần dư địa hội tụ.
  2. Dựa trên Slice Error Analysis thực tế của E2 (`heavy_or_inside_person` vẫn chiếm **51.0%** tổng FN = `293 / 574`), ưu tiên tiếp **E5** (`scale=0.25, mosaic=0.5, close_mosaic=20`) + **E3 (`yolo26n-p2`)** pilot; với bài toán video thực tế (Task 2), kết hợp **temporal tracking / Kalman filter** sẽ lọc trực tiếp các FP đơn khung như găng tay thủ môn.
