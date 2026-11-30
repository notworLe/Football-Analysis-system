# Experiment Log & Model Comparison — SoccerNet_v3_H250 (YOLO26)

> **Quy tắc bất biến:**
> - Toàn bộ bảng so sánh và chọn checkpoint chỉ thực hiện trên tập **Validation (`2,726` ảnh, `2,205` GT balls, `36,834` GT persons, `524` ảnh 0-ball)**.
> - Tập **Test (`2,692` ảnh)** bị khóa cứng (`evaluate.py` từ chối chạy `--split test` nếu thiếu cờ `--confirm-final-test-once`) và chỉ chấm **1 lần duy nhất** sau khi chốt mô hình cuối.
> - Mọi số liệu trong tài liệu này đều được đo trực tiếp trên phần cứng thật; các run chưa thực thi full training được ghi rõ trạng thái `Pending (Engineer full run)`.

---

## 1. Môi trường thực thi đã kiểm chứng (Local Windows & Colab Portable)

| Thông số | Local Laptop (đã kiểm chứng) | Google Colab (profile `colab.yaml`) |
| :--- | :--- | :--- |
| **OS / Python** | Windows 11 / Python `3.13.14` (8C/16T CPU) | Linux / Colab Runtime |
| **Framework** | PyTorch `2.15.0+cu132` (CUDA `13.2`), Ultralytics `8.4.215` | PyTorch + Ultralytics 8.4.x |
| **GPU / VRAM** | **NVIDIA GeForce RTX 4060 Laptop GPU (`8.00 GB` VRAM)** | T4 (`16 GB`) / L4 (`24 GB`) / A100 (`40 GB`) |
| **System RAM** | `15.19 GB` tổng (~`8–11 GB` trống khi tắt IDE chạy thuần Terminal) | `12.7–51 GB` |
| **Dataset (`data/processed/`)** | `14,358` train / `2,726` valid / `2,692` test (**NTFS hardlink**, `0` byte đĩa thừa) | **POSIX symlink** (`0` byte đĩa thừa, đọc từ SSD tạm `/content/data`) |
| **DataLoader `workers`** | **`4` cho Train / `0` cho Val (`WindowsSafeDetectionTrainer`)** — tự hạ `4→2→0` theo RAM trống | `4` (Linux `fork`, copy-on-write) |
| **Nominal Batch Size (`nbs`)** | `64` (tự cộng dồn gradient, giữ effective batch size cố định giữa mọi run) | `64` |

### Giải pháp High-Throughput Terminal Mode chống `WinError 1455` trên Windows 16 GB RAM

Trong lượt thử ban đầu với `workers=2` mặc định của Ultralytics (khi RAM trống thấp), training Epoch 1 chạy ổn định nhưng crash với lỗi:
`OSError: [WinError 1455] The paging file is too small for this operation to complete` (`cublas64_13.dll`) ngay lúc chuyển sang validation cuối Epoch 1.

- **Nguyên nhân gốc đã kiểm chứng trong `ultralytics/models/yolo/detect/train.py` (`DetectionTrainer.get_dataloader`):**
  ```python
  workers=self.args.workers if mode == "train" else self.args.workers * 2
  ```
  Ultralytics nhân đôi số worker khi chạy validation, làm Windows `spawn` tạo đồng thời **`workers + 2 × workers = 3 × workers`** tiến trình Python con cùng nạp CUDA DLL (~1.5–2 GB commit mỗi tiến trình).
- **Giải pháp triệt để (`WindowsSafeDetectionTrainer` trong `modeling/src/training/runner.py`):**
  1. **Train giữ full `workers: 4`** (tốc độ tăng **~3×** so với `workers=0`: E1 giảm từ `8.0 phút/epoch` xuống **`2.70 phút/epoch`**!).
  2. **Validation & `final_eval` ép `workers = 0` trên Windows** — triệt tiêu hoàn toàn cú sốc sinh thêm `2 × workers = 8` tiến trình CUDA lúc chuyển sang validation.
  3. **3-tier Adaptive RAM Guard:** RAM trống `>= 6.0 GB` (tắt IDE chạy thuần Terminal) dùng đủ `workers = 4`; `3.5–6.0 GB` tự hạ xuống `2`; `< 3.5 GB` tự hạ về `0` — tuyệt đối không crash `WinError 1455`.
  4. `YOLO_CONFIG_DIR` được cô lập vào `modeling/.ultralytics/` và giải phóng `model.trainer` + `del model` sau mỗi run.

---

## 2. Kết quả GPU Smoke Test Suite & Đo VRAM / Tốc độ thực tế trên RTX 4060 8 GB (High-Throughput Mode)

Chạy thực tế bằng `python modeling/scripts/smoke_train.py --runs E1 E2 E3 --epochs 2 --fraction 0.015 --test-resume` + đo VRAM `yolo26s @ 1280` (`amp=True`, `nbs=64`, `WindowsSafeDetectionTrainer`, `epochs=80`, `patience=20`).

| Run | Kiến trúc | `imgsz` | Micro-`batch` | Accumulate (`nbs=64`) | Peak VRAM Reserved | Dư VRAM (trên 8 GB) | An toàn (`<= 6.8 GB`) | Hiệu năng đo thật / Ước lượng Full 1 Epoch | Trạng thái |
| :--- | :--- |---:|---:|---:|---:|---:|:---:|:---|:---|
| **`E1` (`smoke_e1`)** | `yolo26n` (2.50M params, 5.9 GFLOPs) | 640 | **32** | 2× | **4.77 GB** | **3.23 GB** | ✅ Pass | `workers=4/0`: train `1.75s / 215 ảnh` (`123 img/s`) + val `30.4s` → **`~2.70 phút/epoch`** (**~3.6 giờ cho 80 epoch**, nhanh gấp 3× bản cũ!) | ✅ 0 crash, `best_ball.pt` OK |
| **`E1 --resume`** | Resume thật từ `epoch0.pt` (Ep 2/2) | 640 | **32** | 2× | **4.79 GB** | **3.21 GB** | ✅ Pass | Tự hạ `workers 4→2` khi RAM còn `4.03 GB` | ✅ Resume giữ nguyên optimizer & EMA |
| **`E2` (`smoke_e2`)** | `yolo26n` | 1280 | **8** | 8× | **5.79 GB** | **2.21 GB** | ✅ Pass | 0 OOM ở `batch=8` (`workers=4` khi tắt IDE ước ~`7–10 phút/epoch`; `workers=0` là `23.9 phút/ep`) | ✅ 0 crash, `best_ball.pt` OK |
| **`E3` (`smoke_e3`)** | `yolo26n-p2` (2.66M params, 9.5 GFLOPs) | 1280 | **4** | 16× | **5.04 GB** | **2.96 GB** | ✅ Pass | Transfer `360/902` (`240/240` backbone `0..10`), `workers=4` khi tắt IDE ước ~`8–11 phút/epoch` | ✅ 0 crash, `best_ball.pt` OK |
| **`E4` (VRAM probe)** | `yolo26s` (~10M params) | 1280 | **4** | 16× | **5.71 GB** | **2.29 GB** | ✅ Pass | Đo trực tiếp forward+backward+step `amp=True` trên RTX 4060 (`4.50 GB` alloc / `5.71 GB` reserved) | ✅ Sẵn sàng nếu cần sau E2/E3 |

> **Khuyến nghị vận hành thuần Terminal (tắt IDE & trình duyệt sau khi reset máy):**
> - **Mở PowerShell trực tiếp** (không mở IDE, không mở Chrome) để có ~`9–11 GB` RAM trống → runner tự động kích hoạt trọn **`workers=4` (train) + `workers=0` (val)**!
> - Chạy **`E1` (`640`, `batch=32`, max `80` epoch, `patience=20`)** trước (~`2.5–3.6 giờ`), đánh giá `evaluate.py --compare-run e1_yolo26n_640`, rồi chạy thẳng **`E2` (`1280`, `batch=8`, max `80` epoch, `patience=20`)** (~`7–10 phút/ep` khi tắt IDE).
> - Mọi run đều hỗ trợ Ctrl+C / tắt máy giữa chừng và nối tiếp bằng `--resume`.

---

## 3. Chiến lược Checkpoint ưu tiên Quả Banh (đã kiểm chứng thực tế)

Kiểm chứng trực tiếp mã nguồn `ultralytics/utils/metrics.py` (`Metric.fitness()`):
```python
w = [0.0, 0.0, 0.0, 1.0]  # [P, R, mAP@0.5, mAP@0.5:0.95] -> 100% mAP@0.5:0.95 trung bình đều 2 class!
```
- **Bằng chứng thực tế ngay ở `smoke_e1`:** từ Epoch 1 sang Epoch 2, `person AP@0.5:0.95` tăng (`0.4379 → 0.4922`) đẩy fitness mặc định tăng (`0.2209 → 0.2476`) khiến Ultralytics ghi đè `best.pt` ở Epoch 2 **dù `ball AP@0.5:0.95` thực tế giảm (`0.00385 → 0.00298`)**. Trong khi đó, `BallCheckpointCallback` đã giữ chính xác `best_ball.pt` tại Epoch 1 (`ball_score = 0.0040 > 0.0037`).
- **Bộ 3 cơ chế bảo vệ checkpoint của pipeline:**
  1. **`weights/best_ball.pt` (Callback riêng theo từng epoch):** tối ưu `ball_score = 0.50 * ball_AP50 + 0.30 * ball_AP50_95 + 0.20 * ball_Recall`, kèm ràng buộc bảo vệ `person_AP50 >= 0.80` từ epoch 5 trở đi. Khi kết thúc run, `on_train_end` tự động `strip_optimizer` để thu gọn file (~5.4–6.1 MB tương đương `best.pt`).
  2. **`save_period: 5` + `weights/best.pt` + `weights/last.pt`:** luôn giữ ứng viên định kỳ mỗi 5 epoch và hỗ trợ `--resume`.
  3. **`evaluate.py --compare-run <run_name>`:** sau khi kết thúc mỗi run, tự động chấm **toàn bộ** ứng viên (`best_ball.pt`, `best.pt`, `last.pt`, `epoch*.pt`) trên cùng tập Validation theo thứ tự ưu tiên quả banh:
     `(1) Ball Center Recall r=5px & Ball AP@0.5 (kèm 0-ball FP/img) → (2) Ball AP@0.5:0.95 → (3) Person AP@0.5 không tụt`.

---

## 4. Bảng tổng hợp các thí nghiệm (Validation Split — `2,726` ảnh)

> Chi tiết lát cắt lỗi và bảng quét ngưỡng confidence của **E0** xem tại [`evaluation.md`](evaluation.md).

| Run | Mô hình | `imgsz` | Yếu tố thay đổi (1 biến / run) | Trạng thái | Ball AP@0.5 | Ball AP11 | Ball AP@0.5:0.95 | Ball Center R (`r=5px`) | Ball Center P (`r=5px`) | `conf_ball*` | 0-Ball FP/img (`N=524`) | Person AP@0.5 | Person AP@0.5:0.95 | Latency Batch=1 (infer / total) |
| :--- | :--- |---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | `yolo26n.pt` (COCO zero-shot, remap `32→0, 0→1`) | 640 | Baseline chưa fine-tune | **✅ Done** | **0.1843** | **0.2159** | **0.0816** | **0.2308** | **0.4825** | `0.20` | **0.1927** (`83.2%` clean) | **0.8607** | **0.5644** | `13.81 / 22.66 ms` |
| **E1** | `yolo26n` fine-tune (`MuSGD`, `lr0=0.01`, `nbs=64`) | 640 | Domain fine-tune trên `SoccerNet_v3_H250` | Pending (Engineer) | — | — | — | — | — | — | — | — | — | — |
| **E2** | `yolo26n` fine-tune | 1280 | Nâng độ phân giải `640 → 1280` | Pending (Engineer) | — | — | — | — | — | — | — | — | — | — |
| **E3** | `yolo26n-p2` fine-tune (transfer backbone từ `yolo26n.pt`) | 1280 | Thêm head `P2` (stride 4) | Pending (Pilot → Full) | — | — | — | — | — | — | — | — | — | — |
| **E4** | `yolo26s` fine-tune | 1280 | Nâng dung lượng model (`n → s`) | Pending (theo lỗi E2/E3) | — | — | — | — | — | — | — | — | — | — |
| **E5** | Best model + chỉnh augmentation (`scale=0.25`, `mosaic=0.5`, `close_mosaic=20`) | 1280 | Giảm co nhỏ bóng khi augment | Pending (theo lỗi E2–E4) | — | — | — | — | — | — | — | — | — | — |

### Nhật ký vòng thí nghiệm

- **Vòng 0 (Setup + Smoke Test + Baseline E0 — Hoàn thành):**
  - **Đã làm:** Chuẩn bị `data/processed/SoccerNet_v3_H250` bằng NTFS hardlink (`14,358 / 2,726 / 2,692`); xác minh 17/17 unit tests; chạy GPU Smoke Test Suite (`E1`, `E1 --resume`, `E2`, `E3 P2`) không crash/OOM; đánh giá đầy đủ **E0** trên toàn bộ `2,726` ảnh `valid`.
  - **Lỗi lớn nhất phát hiện ở E0:**
    1. **Ball dính người (`heavy_or_inside_person`, `N=720` quả banh = 32.7% tập valid)** có Recall tụt thảm hại xuống **`3.19%`** (`AP@0.5 = 0.0219`), so với `40.16%` ở bóng cô lập (`isolated_ball`).
    2. **Khung hình 1080p & Live long-shot ở `imgsz=640`** bị nén mất chi tiết bóng (`1920x1080` chỉ đạt `Ball AP@0.5 = 0.1454`, thấp hơn rõ rệt so với `1280x720` `0.2044`; `live` chỉ `0.1417` vs `replay` `0.2545`).
    3. **Bóng bị motion blur tốc độ cao** hoàn toàn không được bộ nhận diện COCO nhận ra.
    4. **Báo nhầm trên 524 ảnh không có bóng:** `0.1927 FP/img` tại `conf_ball=0.20`.
  - **Bước tiếp theo cho Kỹ sư:** Sau khi khởi động lại máy (RAM trống ~8 GB), chạy **`train.py --preflight`** cho E1/E2 rồi chạy full **E1 (`640`)** để đo chính xác tác động của domain fine-tune, sau đó chạy **E2 (`1280`)** để đo bước nhảy độ phân giải cho quả banh, và dùng `evaluate.py --compare-run` + slice analysis quyết định kích hoạt **E3 (P2)** hay **E5 (Augmentation)**.
