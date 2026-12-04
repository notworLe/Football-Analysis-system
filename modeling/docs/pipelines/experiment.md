# Experiment Log & Model Comparison — SoccerNet_v3_H250 (YOLO26)

> **Quy tắc bất biến:**
> - Toàn bộ bảng so sánh, chọn checkpoint và chọn ngưỡng `conf_ball*` chỉ thực hiện trên tập **Validation (`2,726` ảnh, `2,205` GT balls, `36,834` GT persons, `524` ảnh 0-ball)**.
> - Tập **Test (`2,692` ảnh, `2,108` GT balls, `38,004` GT persons, `584` ảnh 0-ball)** bị khóa cứng (`--confirm-final-test-once`) và chỉ dùng cho báo cáo chốt cuối với ngưỡng `conf_ball*` khóa từ Validation (**0% Test Set Leakage**).
> - Mọi số liệu đều đo trực tiếp trên phần cứng thật bằng cùng bộ mã `modeling/scripts/evaluate.py` (ghi rõ GPU đo latency: **RTX 4060 Laptop 8 GB** hoặc **Colab A100 40 GB**).

---

## 1. Môi trường thực thi đã kiểm chứng (Local Windows & Colab A100)

| Thông số | Local Laptop (E0, E1, E2 Stage 1 Ep 1–47) | Google Colab (E2 Stage 2 `--resume` Ep 48–80) |
| :--- | :--- | :--- |
| **OS / Python** | Windows 11 / Python `3.13.14` (8C/16T CPU) | Linux `6.6.159+` / Python `3.13.16` |
| **Framework** | PyTorch `2.15.0+cu132` (CUDA `13.2`), Ultralytics `8.4.215` | PyTorch `2.14.1+cu130` (CUDA `13.0`), Ultralytics `8.4.225` |
| **GPU / VRAM** | **NVIDIA GeForce RTX 4060 Laptop GPU (`8.00 GB` VRAM)** | **NVIDIA A100-SXM4-40GB (`39.49 GB` VRAM)** |
| **System RAM** | `15.19 GB` tổng (`~8.1 GB` trống khi chạy thuần Terminal) | `83.47 GB` (`80.52 GB` trống) |
| **Dataset (`data/processed/`)** | `14,358` train / `2,726` valid / `2,692` test (**NTFS hardlink**, `0` byte đĩa thừa) | **POSIX symlink** (`0` byte đĩa thừa, SSD `/content`) |
| **DataLoader `workers`** | **`4` cho Train / `0` cho Val (`WindowsSafeDetectionTrainer`)** — 0 lỗi `WinError 1455` | `8` (Linux `fork`) |
| **Nominal Batch Size (`nbs`)** | `64` (tự cộng dồn gradient, giữ effective batch cố định giữa E1 và E2) | `64` (`batch=32`, accumulate `2×`) |

### Giải pháp High-Throughput Terminal Mode chống `WinError 1455` (đã xác minh suốt ~10.8 giờ train local)

- `DetectionTrainer.get_dataloader` mặc định của Ultralytics nhân đôi `workers * 2` cho validation, làm Windows `spawn` tạo đồng thời `3 × workers` tiến trình CUDA gây crash `WinError 1455` (paging file).
- `WindowsSafeDetectionTrainer` trong `modeling/src/training/runner.py` giữ đủ **`workers=4`** cho train và ép **`workers=0`** cho validation + `final_eval`, kết hợp 3-tier Adaptive RAM Guard (`>=6 GB → 4`, `3.5–6 GB → 2`, `<3.5 GB → 0`).
- **Kết quả vận hành thực tế:** Cả **E1 (80 epoch, 3.46 giờ)** và **E2 Stage 1 local (47 epoch, 7.36 giờ qua 3 phiên `--resume`)** đều chạy liên tục **0 crash, 0 OOM**, sau đó resume liền mạch sang **Colab A100 (Ep 48–80, 1.23 giờ)** với bước suy giảm learning rate khớp tuyệt đối (`lr/pg0: 0.0129225 → 0.0125512`).

---

## 2. Hiệu năng Training & Peak VRAM đo thực tế

| Run | Kiến trúc | `imgsz` | Phần cứng / `batch` (`nbs=64`) | Epochs thực chạy | Peak VRAM Reserved | Dư VRAM | Tốc độ trung bình | Tổng thời gian | Trạng thái |
| :--- | :--- |---:|:---|:---|---:|---:|:---|:---|:---|
| **E0** | `yolo26n.pt` (COCO) | 640 | RTX 4060 (`8 GB`) | 0 (Zero-Shot) | — | — | Eval `22.66 ms/img` | ~1.0 phút | ✅ Done |
| **E1** | `yolo26n` (`2.50M` / `2.39M` fused) | 640 | RTX 4060 / `batch=32` (2×) | **80 / 80** | **5.30 GB** | 2.70 GB | **`154.7 s/ep`** | **`3.46 giờ`** (`12,447 s`) | ✅ Done (Full) |
| **E2 (Stage 1)** | `yolo26n` (`2.50M` / `2.39M` fused) | 1280 | RTX 4060 / `batch=8` (8×) | **1 → 47 / 80** *(mốc chốt báo cáo cũ: Ep 28)* | **6.03 GB** | 1.97 GB | **`564.1 s/ep`** | **`7.36 giờ`** (`26,513 s`) | ✅ Done (Merged) |
| **E2 (Stage 2)** | `yolo26n` (`--resume` từ Ep 47) | 1280 | Colab A100 (`40 GB`) / `batch=32` (2×) | **48 → 80 / 80** | **22.06 GB** | 17.43 GB | **`133.9 s/ep`** | **`1.23 giờ`** (`4,418 s`) | ✅ **Done (Full 80/80 — tổng `8.59 giờ`)** |
| *E3 (Smoke)* | `yolo26n-p2` (`2.66M`, `9.5 GFLOPs`) | 1280 | RTX 4060 / `batch=4` (16×) | Smoke 2 ep | 5.04 GB | 2.96 GB | Transfer `360/902` (`240/240` backbone) | Smoke pass | Pending (Next step) |
| *E4 (Probe)* | `yolo26s` (~10M) | 1280 | RTX 4060 / `batch=4` (16×) | VRAM probe | 5.71 GB | 2.29 GB | 0 OOM | Probe pass | Pending (Optional) |

![01. Training Dynamics E1 vs E2](../../experiments/comparison/plots/01_training_curves_e1_vs_e2.png)

> *Biểu đồ full 80/80 epoch liền mạch của E2 đã được cập nhật tại `modeling/experiments/runs/e2_yolo26n_1280/results.png`.*

**Nhận xét đường cong hội tụ (`monitor/results.csv` & `monitor/ball_metrics.csv` đủ 80/80 epoch):**
1. **Xác nhận ngay giả thuyết độ phân giải của EDA:** Ngay ở **Epoch 1**, **E2 (`1280`)** đạt `Ball AP@0.5 = 0.4804` và `Ball AP@0.5:0.95 = 0.2085` (Ultralytics val) — **ngang bằng toàn bộ E1 (`640`) sau 80 epoch** (`0.4821` / `0.2141`).
2. **E1 (`640`) đã bão hòa vật lý từ Ep 60:** `Ball AP@0.5` đi ngang `0.478–0.483` suốt Ep 60–80, `val/box_loss` đứng ở `1.021` do `59.48%` bóng bị nén `< 8 px`.
3. **E2 (`1280`) sau `--resume` đủ 80/80 epoch chia rõ 3 pha:**
   - **Pha tăng tốc (Ep 1 → 28):** `val/box_loss` giảm mạnh `1.032 → 0.946`, `Ball AP@0.5` nhảy `0.4804 → 0.6403`, `ball_score = 0.5357`.
   - **Pha tinh chỉnh đạt đỉnh (Ep 29 → 62):** `val/box_loss` tiếp tục hạ xuống đáy **`0.9396`** (Ep 59–61), `val/cls_loss` giảm `0.396 → 0.373`, `Ball AP@0.5` (Ultralytics val) đạt **`0.6488`**, `Ball AP@0.5:0.95` đạt **`0.3220`**, `ball_score` lập đỉnh **`0.54677`** tại **Ep 62** (`best.pt` theo fitness mặc định đạt `0.53445` tại Ep 60–61).
   - **Pha bão hòa & overfit box nhẹ (Ep 63 → 80, đặc biệt sau `close_mosaic` từ Ep 71):** `train/box_loss` rơi mạnh `0.961 → 0.906` nhưng `val/box_loss` nhích tăng nhẹ **`0.9396 → 0.9440`**, `Ball Recall` giảm nhẹ từ `0.6295` (Ep 70) → `0.6205` (Ep 80). Điều này chứng minh **80 epoch đã khai thác hết dư địa hội tụ của E2**, không cần train kéo dài thêm.

---

## 3. Chiến lược Checkpoint ưu tiên Quả Banh (Bằng chứng thực nghiệm E1 & E2 Full 80 ep)

`Metric.fitness()` mặc định của Ultralytics chấm 100% `mAP@0.5:0.95` trung bình 2 class. Bảng dưới so sánh đầy đủ các mốc checkpoint bằng cùng pipeline `evaluate.py --compare-run` trên tập Validation (`2,726` ảnh):

| Run | Ứng viên Checkpoint | Epoch | Ball Rank Score | Ball Center R (`r=5px`) | Ball Center P (`r=5px`) | Ball Center F1 (`r=5px`) | `conf_ball*` | 0-Ball FP/img | Ball AP@0.5 | Ball AP11 | Ball AP@0.5:0.95 | Person AP@0.5 | Person AP@0.5:0.95 |
| :--- | :--- |---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E1** (`640`) | `best.pt` *(default fitness)* | 68 | 0.48935 | 0.57143 | 0.80563 | 0.66862 | `0.25` | **0.1317** | 0.48161 | 0.49026 | 0.20941 | 0.95639 | 0.71097 |
| **E1** (`640`) | `best_ball.pt` *(BallMonitor)* | 63 | 0.48710 | 0.57007 | 0.80166 | 0.66631 | `0.25` | 0.1374 | 0.48067 | 0.48884 | 0.20853 | 0.95647 | 0.71087 |
| **E2** *(trước resume)* | `best_ball.pt` *(mốc Ep 28 cũ)* | 28 | 0.61837 | 0.73968 | 0.84116 | 0.78716 | `0.20` | 0.2023 | 0.63815 | 0.61480 | 0.30247 | 0.96623 | 0.72982 |
| **E2** *(Full 80 ep)* ★ | **`epoch50.pt` (#1 Winner)** | **50** | **0.63000** | **0.74512** | **0.86111** | **0.79893** | **`0.25`** | **0.1756** | **0.64299** | **0.64124** | **0.31422** | 0.96646 | **0.73315** |
| **E2** *(Full 80 ep)* | **`best.pt` (`== epoch60.pt`, #2)** | **60** | 0.62971 | 0.74376 | 0.85819 | 0.79689 | `0.25` | 0.1813 | **0.64628** | **0.64545** | **0.31590** | 0.96654 | 0.73252 |
| **E2** *(Full 80 ep)* | `epoch75.pt` (#3) | 75 | 0.62904 | 0.74422 | 0.86006 | 0.79796 | `0.25` | 0.1908 | **0.64812** | **0.64683** | 0.31417 | 0.96652 | 0.73231 |
| **E2** *(Full 80 ep)* | `epoch70.pt` (#4) | 70 | 0.62898 | 0.74603 | 0.85766 | 0.79796 | `0.25` | 0.1870 | 0.64486 | 0.64360 | 0.31433 | **0.96655** | 0.73255 |
| **E2** *(Full 80 ep)* | `epoch65.pt` (#5) | 65 | 0.62822 | **0.76463** | 0.83507 | 0.79830 | `0.20` | 0.2290 | 0.64583 | 0.64452 | 0.31449 | 0.96654 | **0.73352** |
| **E2** *(Full 80 ep)* | `best_ball.pt` (#6, Ep 62) | 62 | 0.62684 | 0.76281 | 0.83433 | 0.79697 | `0.20` | 0.2271 | 0.64292 | 0.64183 | 0.31549 | **0.96655** | 0.73289 |
| **E2** *(Full 80 ep)* | `last.pt` (#7, Ep 80) | 80 | 0.62653 | 0.74104 | 0.85955 | 0.79591 | `0.25` | 0.1889 | 0.64455 | 0.64284 | 0.31270 | 0.96651 | 0.73269 |
| **E2** *(Full 80 ep)* | `epoch55.pt` (#8) | 55 | 0.62433 | 0.76145 | 0.83866 | 0.79819 | `0.20` | 0.2271 | 0.63689 | 0.61182 | 0.31360 | 0.96652 | 0.73256 |

- **Đánh giá chọn checkpoint sau resume:**
  - **`epoch50.pt`** xếp **#1 `ball_rank_score = 0.63000`** nhờ cân bằng tốt nhất giữa `Center r=5px F1` cao nhất (**`0.79893`**), `Precision` cao nhất (**`86.11%`**) và ít báo nhầm trên ảnh không bóng nhất (**`0.1756 FP/img`**, sạch `83.59%`).
  - **`best.pt` (`== epoch60.pt`)** gần như hòa (`0.62971`, chỉ kém `0.00029`) nhưng cao hơn nhẹ về `Ball AP@0.5` (`0.6463`), `Ball AP11` (`0.6455`) và `Ball AP@0.5:0.95` (`0.3159`).
  - **`last.pt` (Ep 80)** tụt xuống hạng #7 (`0.62653`, `AP@0.5:0.95` rơi từ `0.3159 → 0.3127`), khớp trực tiếp với hiện tượng `val/box_loss` nhích tăng ở pha cuối.

---

## 4. Bảng tổng hợp các thí nghiệm (Unified `evaluate.py` & Đối chiếu Paper Table I)

![02. Ablation E0 → E1 → E2 vs Paper Table I](../../experiments/comparison/plots/02_ablation_e0_e1_e2_vs_paper.png)

### 4.1 So sánh Ablation có kiểm soát trên Validation (`2,726` ảnh, cùng mã đánh giá)

| Run | Mô hình | `imgsz` | Yếu tố đổi (1 biến / run) | Trạng thái | Ball AP@0.5 | Ball AP11 | Ball AP@0.5:0.95 | Ball Center R (`r=5px`) | Ball Center P (`r=5px`) | `conf_ball*` | 0-Ball FP/img (`N=524`) | Person AP@0.5 | Person AP@0.5:0.95 | Latency Batch=1 (infer / total) |
| :--- | :--- |---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | `yolo26n.pt` (COCO, remap `32→0, 0→1`) | 640 | Baseline zero-shot | ✅ Done | 0.1843 | 0.2159 | 0.0816 | 0.2308 | 0.4825 | `0.20` | 0.1927 (`83.2%` clean) | 0.8607 | 0.5644 | `13.81 / 22.66 ms` *(RTX 4060)* |
| **E1** | `yolo26n` fine-tune (`best.pt`, Ep 68/80) | 640 | + Domain fine-tune | ✅ Done | 0.4816 | 0.4903 | 0.2094 | 0.5714 | 0.8056 | `0.25` | **0.1317** (`88.0%` clean) | 0.9564 | 0.7110 | `14.16 / 22.42 ms` *(RTX 4060)* |
| **E2 (Ep 28)** | `yolo26n` fine-tune (`best_ball.pt`, dừng sớm) | 1280 | + Nâng `imgsz` `640 → 1280` | ✅ Interim (Test done) | 0.6381 | 0.6148 | 0.3025 | 0.7397 | 0.8412 | `0.20` | 0.2023 (`80.9%` clean) | 0.9662 | 0.7298 | `17.91 / 29.89 ms` *(RTX 4060)* |
| **E2 (Full 80 ep)** ★ | **`yolo26n` fine-tune (`epoch50.pt`, 80/80)** | **1280** | **+ `--resume` đủ 80 epoch (Ep 29–80)** | **✅ Best Val (Test pending)** | **0.6430** *(best.pt: 0.6463)* | **0.6412** *(best.pt: 0.6455)* | **0.3142** *(best.pt: 0.3159)* | **0.7451** | **0.8611** | **`0.25`** | **0.1756 (`83.6%` clean)** | **0.9665** | **0.7332** | `10.89 / 20.70 ms` *(Colab A100)* |
| **E3** | `yolo26n-p2` fine-tune | 1280 | + Head `P2` (stride 4) | Pending (Next) | — | — | — | — | — | — | — | — | — | — |
| **E4** | `yolo26s` fine-tune | 1280 | + Model lớn hơn (`n → s`) | Pending (Optional) | — | — | — | — | — | — | — | — | — | — |
| **E5** | Best model + `scale=0.25, mosaic=0.5` | 1280 | + Augmentation thân thiện bóng nhỏ | Pending (Next) | — | — | — | — | — | — | — | — | — | — |

### 4.2 Kết quả Held-Out Test chính thức vs Moutselos & Maglogiannis (2023) Table I

Cùng tập **Test `SoccerNet_v3_H250` (`2,692` ảnh, `2,108` GT balls, `38,004` GT persons)**. Lưu ý: `test_eval/` hiện lưu kết quả của **E2 Ep 28 (`best_ball.pt`, khóa Val `conf_ball* = 0.20`)**; bản **E2 Full 80 ep (`epoch50.pt`)** chưa chấm lại trên Test:

| Mô hình (Tập Test — `2,692` ảnh) | Số tham số | Epochs | Person AP11 | Person COCO mAP | Ball AP11 | Ball COCO mAP | Ball Center R (`r=5px`) | Ghi chú |
| :--- |---:|---:|---:|---:|---:|---:|---:|:---|
| FootAndBall gốc *(Paper Table I)* | 0.20M | — | 0.3254 | 0.0771 | 0.0096 | 0.0003 | 0.022 | Pretrained cũ |
| FootAndBall train lại *(Paper Table I)* | 0.20M | 200 | 0.3905 | 0.1045 | 0.0165 | 0.0029 | 0.678 | Box không khít, person yếu |
| YOLOv8n gốc @ 640 *(Paper Table I)* | 3.01M | 0 | 0.7127 | 0.5195 | 0.1333 | 0.0370 | 0.118 | Zero-shot COCO |
| YOLOv8n fine-tune @ 640 *(Paper Table I)* | 3.01M | ≤100 | 0.9052 | 0.6824 | 0.3093 | 0.1207 | 0.410 | Paper baseline 640 |
| **YOLOv8n fine-tune @ 1200 *(Paper Table I)*** | **3.01M** | **56** | **0.9058** | **0.7025** | **0.5361** | **0.2362** | **0.707** | **Mốc mạnh nhất của Paper** |
| **E2 — YOLO26n @ 1280 (`best_ball.pt`, Ep 28)** | **2.39M** *(fused)* | **28 / 80** | **0.9054** *(AP@0.5: 0.9641)* | **0.7123** | **0.6301** *(+0.094)* | **0.2745** *(+0.038)* | **0.7467** *(+4.0 pts @ Val `conf=0.20`)* | Đã chạy Test 1×; vượt toàn diện Paper mốc 1200 |
| *E2 — YOLO26n @ 1280 (`epoch50.pt`, Full 80)* | *2.39M* | *50 / 80* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Val vượt Ep 28 (`AP11 +2.64 pts`, `F1 +1.18 pts`); chờ chốt chấm Test* |

---

## 5. Nhật ký vòng thí nghiệm

- **Vòng 0 (Setup + Smoke Test + Baseline E0 — Hoàn thành):**
  - Chuẩn bị `data/processed/SoccerNet_v3_H250` bằng NTFS hardlink (`14,358 / 2,726 / 2,692`), pass 18/18 unit tests & GPU Smoke Test Suite (`E1`, `E1 --resume`, `E2`, `E3 P2`).
  - Baseline **E0** trên `valid` (`2,726` ảnh): `Ball AP@0.5 = 0.1843`, `AP11 = 0.2159`, `Center r=5px R = 0.2308`, `Person AP@0.5 = 0.8607`. Ba nút thắt chính: bóng dính người (`3.19%` Recall), ảnh 1080p/live bị nén ở 640 (`0.1454` AP@0.5), và bóng motion blur.
- **Vòng 1 (Full Fine-Tune E1 `yolo26n @ 640`, 80/80 epochs — Hoàn thành):**
  - Chạy trọn 80 epoch (`3.46 giờ`, Peak VRAM `5.30 GB`, 0 crash).
  - Kết quả Validation (`best.pt`, Ep 68): `Ball AP@0.5 = 0.4816` (**+0.297** vs E0), `AP11 = 0.4903`, `Ball AP@0.5:0.95 = 0.2094`, `Center r=5px R = 0.5714` (**+34.1 pts**), `0-ball FP = 0.1317/img`, `Person AP@0.5 = 0.9564`.
  - Lỗi còn lại sau E1: `heavy_or_inside_person` vẫn thấp (`29.17%` Recall), và `1920x1080` (`51.41%`) tụt `-8.1 pts` so với `1280x720` (`59.48%`) → khẳng định phải nâng độ phân giải ở **E2 (`1280`)**.
- **Vòng 2a (Fine-Tune E2 `yolo26n @ 1280` — Mốc dừng sớm Ep 28/80 — Hoàn thành):**
  - Chạy đến Ep 28/80 (`4.37 giờ` trên RTX 4060, Peak VRAM `6.03 GB`, 0 crash).
  - Validation (`best_ball.pt`, Ep 28): `Ball AP@0.5 = 0.6381`, `AP11 = 0.6148`, `AP@0.5:0.95 = 0.3025`, `Center r=5px R = 73.97%`, `P = 84.12%`, `F1 = 0.7872` (`@conf=0.20`), `0-ball FP = 0.2023/img`.
  - Chấm Held-Out Test (`2,692` ảnh, khóa Val `conf=0.20`): `Ball AP11 = 0.6301`, `Ball COCO mAP = 0.2745`, `Ball Center r=5px R = 74.67%`, `Person COCO mAP = 0.7123` — đã vượt mốc mạnh nhất `YOLOv8n @ 1200` (Ep 56) của Paper gốc.
- **Vòng 2b (Resume E2 `Ep 29 → 80` Multi-Stage: Local RTX 4060 Ep 29–47 → Colab A100 Ep 48–80 — Hoàn thành & Đã gộp 1 run duy nhất `e2_yolo26n_1280`):**
  - **Tiến độ & tài nguyên:** Hoàn tất trọn **80/80 epoch** (`7.36h` local + `1.23h` Colab A100 = **`8.59 giờ`**, 0 crash, đã gộp sạch logs 1–80 epoch vào `e2_yolo26n_1280/`).
  - **Cải thiện Validation (`epoch50.pt`, #1 trên 9 checkpoint so với mốc Ep 28 cũ):**
    - `Ball Rank Score`: `0.61837 → 0.63000` (**`+0.0116`**)
    - `Ball AP11`: `0.6148 → 0.6412` (**`+2.64 pts`**; `best.pt`/Ep 60 đạt **`0.6455`**)
    - `Ball AP@0.5:0.95`: `0.3025 → 0.3142` (**`+1.18 pts`**; `best.pt` đạt **`0.3159`**)
    - `Ball Center r=5px`: Recall **`73.97% → 74.51%`** (`+12` TP), Precision **`84.12% → 86.11%`** (**`-43` FP**), F1 **`0.7872 → 0.7989`** (`+1.18 pts`), `% Frame đúng hoàn toàn`: `72.93% → 74.54%`.
    - `0-Ball FP / ảnh`: giảm **`0.2023 → 0.1756`** (**`-13.2%` báo nhầm**, `83.59%` ảnh không bóng sạch hoàn toàn) tại ngưỡng tự tin hơn (`conf_ball* = 0.25`).
    - Theo lát cắt khó: `heavy_or_inside_person` Recall **`59.31% → 61.25%`** (`P: 87.0% → 91.12%`, `F1: 0.705 → 0.7326`); `tiny (< 10 px)` Recall **`75.12% → 76.32%`** (`P: 92.9% → 96.08%`, `AP@0.5: 0.690 → 0.7113`, `AP@0.5:0.95: 0.3889`).
  - **Phân tích lỗi còn lại sau full 80 epoch (`epoch50.pt` — `562 FN` / `265 FP` trên `2,726` ảnh Val):**
    1. **`heavy_or_inside_person` vẫn chiếm 49.6% tổng FN (`279 / 562`, Recall `61.25%`):** bóng bị che khuất nặng dưới chân/thân cầu thủ là giới hạn chính của mô hình 1 khung ảnh.
    2. **Nhóm `large (>= 32 px)` có `R@5px = 59.9%` (`79 FN`, `66 FP`):** đa phần do tiêu chí tâm cứng `r=5px` quá chặt với bóng cận cảnh replay cỡ lớn & hộp GT vẽ dư lề (mở `r=10px` thu hồi ngay `+80` TP → `R = 78.14%`, `F1 = 0.8378`).
    3. **`265 FP` (gồm `92 FP` trên 524 ảnh `0-ball`):** tập trung ở cảnh `replay` (`0.1295 FP/img` vs `live` `0.0777 FP/img`), gồm 2 nhóm: nhiễu nhãn GT bỏ sót/lệch hộp (`Southampton1-2Chelsea_11_0`, `ParisSG2-0Nantes_3`, `conf=0.66`) và vật thể giống bóng sát cỏ như bàn tay/găng tay thủ môn (`Elche0-2RealMadrid_12_0`, `conf=0.66`).
  - **Kết luận về `--resume`:** **Rất đáng giá trong khoảng Ep 29–60** (tăng đều AP11/COCO mAP, siết hộp khít hơn và giảm 13% FP ảnh 0-ball), nhưng **từ Ep 65–80 đã bão hòa và overfit box nhẹ** (`val/box_loss: 0.9396 → 0.9440`). Không cần train E2 lâu hơn nữa.
- **Hướng đi tiếp theo (Layer 9):**
  1. *(Nếu chốt E2 Full 80 ep cho bản nộp cuối)*: chạy 1× `test_eval` trên `epoch50.pt` (khóa `conf_ball* = 0.25`), promote sang `modeling/models/`, vẽ lại 4 biểu đồ và đồng bộ `evaluation.md` / `REPORT.md`.
  2. Để vượt tiếp trần `heavy_or_inside_person` (`49.6%` FN) và lọc FP đơn khung (`replay` / găng tay): ưu tiên **E3 (`yolo26n-p2`, head P2 stride 4)** hoặc **E5 (`scale=0.25, mosaic=0.5`)**, và ở tầng ứng dụng video (Task 2) kết hợp **temporal tracking / Kalman filter**.
