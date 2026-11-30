---
title: YOLO26 (Ultralytics 8.4.215) Local Windows Training, Anti-Crash Guards & Ball-Priority Evaluation
doc_type: KnowledgeExtraction
author: Antigravity
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-01
updated: 2026-12-01
version: 0.1.0
status: done
source_log: .agents/logs/0002_training_setup.md
---

# Knowledge Extraction — YOLO26 Local Fine-Tuning & Ball-Priority Evaluation

## 1. Ultralytics 8.4.215 / YOLO26 Architecture & Training Internals (Source-Verified)

- **NMS-free & Loss:** `yolo26n` (`26/yolo26.yaml`, `2.50M` params @ `nc=2`) và `yolo26n-p2` (`26/yolo26-p2.yaml`, `2.66M` params) đều dùng `end2end=True`, `reg_max=1`, `E2EDetectLoss = one2many(topk=10) + one2one(topk=1)` (`box_loss + cls_loss + l1_loss`).
- **STAL (`TaskAlignedAssigner.select_candidates_in_gts`):** Tự động nới kích thước GT box nhỏ hơn `self.stride[1]` (`16 px` trên `P3/P4/P5`; `8 px` trên `P2/P3/P4/P5`) khi gán positive candidate. Head `P2` không chỉ tăng độ phân giải feature map gấp 4× mà còn giảm một nửa ngưỡng sàn STAL.
- **Backbone Transfer cho `yolo26n-p2`:** `YOLO("yolo26n-p2.yaml").load("yolo26n.pt")` transfer chính xác `360 / 902` tensors = **100% Backbone (`240/240` lớp `0..10`) + top-down FPN (`11..16`)**. Số `360/902` là hành vi chuẩn do các lớp `17+` dịch chỉ số khi chèn nhánh P2 — không phải lỗi nạp trọng số.
- **Auto Class Remap (`cls_remap=True`):** Khi fine-tune `yolo26n.pt` (COCO) sang dataset có `names={0: ball, 1: person}`, Ultralytics 8.4.215 tự copy hàng trọng số lớp `person` (`1/2 cls head rows`), còn `ball` khởi tạo mới vì COCO đặt tên là `sports ball`.
- **`optimizer=auto` vs `MuSGD` tường minh:** `auto` dùng `MuSGD(lr=0.01, momentum=0.9)` khi `iterations > 10,000` và chuyển sang `AdamW` khi ít iteration. Luôn đặt tường minh `optimizer: MuSGD, lr0: 0.01, momentum: 0.9` trong config thí nghiệm để loại bỏ sai lệch optimizer giữa các run khác độ dài.
- **FP16 Inference API mới:** Từ Ultralytics 8.4.215, truyền `half=True` vào `model.predict()` phát cảnh báo deprecated mỗi frame; tham số chuẩn mới là `quantize=16`.

## 2. Chống Crash Windows 16 GB RAM & 8 GB VRAM (Bài học thực chiến)

- **Bẫy `WinError 1455` trên Windows do Validation DataLoader:** `DetectionTrainer.get_dataloader()` dùng `workers` cho `train` nhưng **`workers * 2`** cho `val`. Trên Windows (`multiprocessing` dùng `spawn`, không copy-on-write như Linux `fork`), đặt `workers=2` làm hệ thống spawn đồng thời **`2 + 4 = 6` tiến trình con**, mỗi tiến trình nạp lại toàn bộ DLL CUDA (~1.5–2 GB commit memory) → bùng nổ pagefile cuối Epoch 1 và làm PyTorch DataLoader treo vĩnh viễn.
  - **Giải pháp triệt để (`WindowsSafeDetectionTrainer`):** Subclass `DetectionTrainer` ghi đè `get_dataloader` (ép `workers=0` khi `mode == "val"`) và `final_eval` (`self.validator.args.workers = 0`) trên Windows, trong khi vẫn giữ **full `workers=4` cho `train`**. Kết hợp 3-tier Adaptive RAM Guard (`>= 6 GB` → 4 workers; `3.5–6 GB` → 2 workers; `< 3.5 GB` → 0 workers), giúp tăng tốc **~3×** (`E1`: `8.0 phút/ep` → **`2.70 phút/ep`**) mà không bao giờ gặp `WinError 1455`. Trên Linux/Colab giữ `workers=4`.
- **Cô lập `YOLO_CONFIG_DIR` & `data/processed/`:**
  - Đặt `YOLO_CONFIG_DIR` vào `modeling/.ultralytics/` và cập nhật `ultralytics.settings["runs_dir"]` để tránh lỗi quyền ghi `AppData` hoặc ghi nhầm ra ngoài workspace.
  - Dùng **NTFS hardlink** (Windows) / **POSIX symlink** (Linux) tạo `data/processed/` để Ultralytics ghi `labels.cache` tại đó, giữ `data/raw/` bất biến 100% mà không tốn thêm dung lượng đĩa.
- **Ngưỡng VRAM đo thực tế trên RTX 4060 Laptop 8 GB (High-Throughput Terminal Mode, `amp=True`, `nbs=64`):**
  - `yolo26n @ 640 (batch=32)`: **`4.77 GB`** (dư `3.23 GB`, `~2.70 phút/epoch` với `workers=4/0`).
  - `yolo26n @ 1280 (batch=8)`: **`5.77–5.79 GB`** (dư `2.21 GB`, **`3.8 it/s` = `30.4 img/s` → `~8.7 phút/epoch`**, chạm đỉnh **`100% GPU / 81.6W`** khi đủ RAM cho `workers=4`).
  - `yolo26n-p2 @ 1280 (batch=4)`: **`5.04 GB`** (dư `2.96 GB`).
  - `yolo26s @ 1280 (batch=4)`: **`5.71 GB`** (dư `2.29 GB`).
- **2 bẫy hiệu năng Windows WDDM đã kiểm chứng trực tiếp (KHÔNG được bật):**
  - **Không vượt trần `~6.8 GB` VRAM** (vì Windows DWM chiếm sẵn `~0.95 GB / 8.00 GB`): thử `E1 @ 640 batch=48` (`7.37 GB`) không báo OOM nhưng bị NVIDIA WDDM tràn sang Shared System RAM qua PCIe, chậm đi **50×** (`59.9s/it`, công suất tụt còn `24.4W`).
  - **Không bật `channels_last=True` + `cudnn.benchmark=True` trên Windows:** thử trên cùng `E2 @ 1280 batch=8` làm thời gian 72 batch tăng từ `38.3s` lên `259s` (**chậm hơn 6.8×** và tăng thêm `+0.50 GB` VRAM) — xác nhận lý do mã nguồn Ultralytics cố tình tắt `channels_last` trên Windows (`and not WINDOWS`).
- **Tách đo `train_time` và `val_time` khi chạy `--preflight` (`fraction < 1.0`):** Chỉ thời gian train tỉ lệ với `1 / fraction`, còn thời gian validation trên toàn bộ `2,726` ảnh là hằng số. Nếu chia tổng thời gian epoch cho `fraction` sẽ thổi phồng ETA lên 3–6×.

## 3. Checkpoint & Đánh giá ưu tiên Quả Banh

- **Không bao giờ tin duy nhất `best.pt` mặc định cho bài toán mất cân bằng độ khó 2 lớp (`ball` vs `person`):**
  - `Metric.fitness()` của Ultralytics 8.4.215 chấm `w = [0, 0, 0, 1]` (`100% mAP@0.5:0.95` trung bình 2 class).
  - Thực nghiệm ngay trên `smoke_e1` xác nhận `person` tăng làm `best.pt` ghi đè ở Epoch 2 dù `ball AP` giảm. Callback `on_fit_epoch_end` (kèm bỏ qua `raw_epoch >= total_epochs` lúc `final_eval`) lưu `best_ball.pt` + `save_period=5` + hậu kiểm `evaluate.py --compare-run` giải quyết triệt để vấn đề này.
- **Song hành `IoU AP` và `Center-Distance r=5px`:**
  - Trên bóng nhỏ góc xa (`live`), `r=5px` đánh giá đúng hơn `IoU@0.5` cho bài toán tracking.
  - Trên bóng cực lớn ở replay cận cảnh (`120–200 px`), lệch tâm 6–8 px vẫn có `IoU > 0.70` nhưng trượt `r=5px`. Luôn báo cáo cả hai chỉ số và lọc `max_iou >= 0.30` khi xuất FP Error Gallery.
- **Bằng chứng định lượng từ Baseline E0 (`valid`, `2,726` ảnh):**
  - `Person AP@0.5 = 0.8607` vs `Ball AP@0.5 = 0.1843` (`Center r=5px Recall = 23.08%`, `0-ball FP = 0.1927 FP/img`).
  - **Nút thắt lớn nhất của bóng:** (1) bóng chồng lấn nặng với người (`heavy_or_inside_person`, `N=720`) chỉ đạt `3.19%` Recall (giảm 12.6× so với bóng cô lập `40.16%`), (2) khung hình `1920x1080` và `live` bị suy giảm mạnh ở `imgsz=640`, (3) bóng nhòe chuyển động nhanh bị bỏ sót hoàn toàn.
