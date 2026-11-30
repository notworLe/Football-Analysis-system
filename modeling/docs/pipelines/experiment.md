# Experiment Log & Model Comparison — SoccerNet_v3_H250 (YOLO26)

> **Quy tắc bất biến:**
> - Toàn bộ bảng so sánh và chọn checkpoint chỉ thực hiện trên tập **Validation (`2,726` ảnh, `2,205` GT balls, `36,834` GT persons, `524` ảnh 0-ball)**.
> - Tập **Test (`2,692` ảnh)** bị khóa cứng (`evaluate.py` từ chối chạy `--split test` nếu thiếu cờ `--confirm-final-test-once`) và chỉ chấm **1 lần duy nhất** sau khi chốt mô hình cuối.
> - Mọi số liệu trong tài liệu này đều được đo trực tiếp trên phần cứng thật; các run chưa thực thi full training được ghi rõ trạng thái `Pending (Engineer full run)`.

---

## 1. Môi trường thực thi đã kiểm chứng (Local Windows & Colab Portable)

| Thông số | Local Laptop (đã kiểm chứng) | Google Colab (profile `colab.yaml`) |
| :--- | :--- | :--- |
| **OS / Python** | Windows 11 / Python `3.13.14` | Linux / Colab Runtime |
| **Framework** | PyTorch `2.15.0+cu132` (CUDA `13.2`), Ultralytics `8.4.215` | PyTorch + Ultralytics 8.4.x |
| **GPU / VRAM** | **NVIDIA GeForce RTX 4060 Laptop GPU (`8.00 GB` VRAM)** | T4 (`16 GB`) / L4 (`24 GB`) / A100 (`40 GB`) |
| **System RAM** | `15.19 GB` tổng (~`8 GB` trống sau khi reset máy) | `12.7–51 GB` |
| **Dataset (`data/processed/`)** | `14,358` train / `2,726` valid / `2,692` test (**NTFS hardlink**, `0` byte đĩa thừa) | **POSIX symlink** (`0` byte đĩa thừa, đọc từ SSD tạm `/content/data`) |
| **DataLoader `workers`** | **`0` (bắt buộc mặc định chống crash)** — có thể thử `--workers 1` sau khi reset máy | `4` (Linux `fork`, copy-on-write) |
| **Nominal Batch Size (`nbs`)** | `64` (tự cộng dồn gradient, giữ effective batch size cố định giữa mọi run) | `64` |

### Phát hiện quan trọng chống crash trên Windows 16 GB RAM (`WinError 1455`)

Trong lượt smoke test đầu tiên với `workers=2` (khi RAM trống thấp), training Epoch 1 chạy ổn định ở `2.55 GB` VRAM, nhưng crash với lỗi:
`OSError: [WinError 1455] The paging file is too small for this operation to complete` (`cublas64_13.dll`) ngay khoảnh khắc chuyển sang validation cuối Epoch 1 và làm PyTorch DataLoader treo.

- **Nguyên nhân gốc đã kiểm chứng trong mã nguồn `ultralytics/models/yolo/detect/train.py` (`DetectionTrainer.get_dataloader`):**
  ```python
  workers=self.args.workers if mode == "train" else self.args.workers * 2
  ```
  Ultralytics nhân đôi số worker khi chạy validation, dẫn đến Windows `spawn` tạo đồng thời **`workers + 2 × workers = 3 × workers`** tiến trình Python con (mỗi tiến trình nạp toàn bộ DLL CUDA ~1.5–2 GB bộ nhớ commit). Với `workers=2`, có tới **7 tiến trình Python** cùng giữ CUDA DLL trên RAM/pagefile.
- **Giải pháp chống crash đã tích hợp sẵn vào pipeline:**
  1. `modeling/configs/hardware/local_rtx4060.yaml` đặt mặc định **`workers: 0`** và **`cache: false`**, loại bỏ hoàn toàn nguy cơ `WinError 1455` và treo DataLoader.
  2. `modeling/src/training/runner.py` tích hợp **Windows Safety Guard**: nếu phát hiện hệ điều hành Windows có RAM trống `< 4.0 GB` mà người dùng truyền `workers > 0`, runner tự hạ xuống `workers = 0` và cảnh báo rõ; nếu tổng RAM `<= 16.5 GB` và `workers >= 2`, in cảnh báo khuyến nghị dùng `0` hoặc `1`.
  3. `YOLO_CONFIG_DIR` được cô lập vào `modeling/.ultralytics/` (đã ignore Git) để tránh lỗi quyền ghi `AppData` trên Windows.

---

## 2. Kết quả GPU Smoke Test Suite & Ước lượng VRAM / Thời gian trên RTX 4060 8 GB

Chạy thực tế bằng `python modeling/scripts/smoke_train.py --runs E1 E2 E3 --epochs 2 --fraction 0.015 --test-resume` (`215` ảnh train / `2,726` ảnh valid, `amp=True`, `workers=0`, `nbs=64`, `save_period=1`).

| Run Smoke | Kiến trúc | `imgsz` | Micro-`batch` | Accumulate (`nbs=64`) | Peak VRAM Reserved | Dư VRAM (trên 8 GB) | An toàn (`<= 6.8 GB`) | Train Steady (`215` ảnh) | Val Full (`2,726` ảnh) | Ước lượng Full 1 Epoch | Ước lượng 60 Epoch | Trạng thái |
| :--- | :--- |---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|:---|
| `smoke_e1` | `yolo26n` (2.50M params, 5.9 GFLOPs) | 640 | 16 | 4× | **2.57 GB** | **5.43 GB** | ✅ Pass | `6.5s` (`33.1 img/s`) | `46.6s` | **~8.0 phút** | **~8.0 giờ** | ✅ 0 crash, `best_ball.pt` OK |
| `smoke_e1 --resume` | Resume thật từ `epoch0.pt` (Ep 2/2) | 640 | 16 | 4× | **2.60 GB** | **5.40 GB** | ✅ Pass | `5.4s` (`39.8 img/s`) | `38.2s` | — | — | ✅ Resume giữ nguyên optimizer & EMA |
| `smoke_e2` | `yolo26n` | 1280 | 4 | 16× | **3.08 GB** | **4.92 GB** | ✅ Pass | `16.8s` (`12.8 img/s`) | `83.0s` | **~20.1 phút** | **~20.1 giờ** | ✅ 0 crash, `best_ball.pt` OK |
| `smoke_e3` | `yolo26n-p2` (2.66M params, 9.5 GFLOPs) | 1280 | 4 | 16× | **5.05 GB** | **2.95 GB** | ✅ Pass | `18.9s` (`11.4 img/s`) | `78.0s` | **~22.3 phút** | **~22.3 giờ** | ✅ Transfer `360/902` (`240/240` backbone `0..10`) |

> **Lưu ý thực tế cho kỹ sư khi chạy Full Fine-Tuning trên Local:**
> - **Nên chạy `E1` trước** (~8 giờ hoặc dừng sớm theo `patience=15`), hoặc dùng **`train.py --preflight`** (`fraction=0.1`, 1 epoch) sau khi reset máy để kiểm tra tốc độ thực tế khi RAM trống ~8 GB (và so sánh `workers=0` vs `--workers 1`).
> - Với **`E2` (1280px)**, `batch=4` chỉ tốn `3.08 GB` VRAM (còn dư `4.92 GB`), rất an toàn; kỹ sư có thể giữ `batch=4` để tuyệt đối không OOM, hoặc thử `--batch 8` qua `--preflight` nếu muốn tăng tốc GPU utilization.
> - Với **`E3` (`yolo26n-p2`, 1280px)**, `batch=4` tiêu thụ `5.05 GB` VRAM (dư `2.95 GB`) và transfer chính xác **100% backbone (`240/240` tensors lớp `0..10`) + nhánh top-down FPN (`360/902` tổng)**. Khuyến nghị chạy **`--pilot`** (`fraction=0.25`, 20 epoch) trước khi quyết định chạy full 60 epoch.
> - **Mọi run full đều hỗ trợ ngắt giữa chừng (Ctrl+C hoặc tắt máy) và nối tiếp chính xác bằng `--resume`** từ `weights/last.pt`.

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
