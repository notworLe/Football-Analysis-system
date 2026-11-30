---
title: Task 0002 Log — Local Crash-Safe YOLO26 Training Pipeline & Baseline E0 Evaluation
doc_type: Log
author: Antigravity
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-01
updated: 2026-12-01
version: 0.1.0
status: done
task_ref: .agents/tasks/0002_training/TASK.md
plan_ref: .agents/tasks/0002_training/plans/0001_LOCAL_TRAINING_PLAN.md
---

# Log — 0002 Training Pipeline Setup, GPU Smoke Tests & Baseline E0

## 1. Mục tiêu & Phạm vi thực thi

- Xây dựng trọn bộ Layer **6.4 (Data Preprocessing)** và Layer **7.1–7.3 / 8.1 (Training, Monitoring & Ball-Priority Evaluation)** hỗ trợ fine-tune trực tiếp tại **Local Windows (RTX 4060 Laptop 8 GB VRAM, 15.2 GB RAM)** đồng thời tương thích 100% với **Google Colab + Google Drive**.
- Giao đủ script chạy **Smoke Test**, **Pre-flight**, **Full Fine-Tuning (`E1`–`E5`)**, **`--resume`**, và **Đánh giá ưu tiên quả banh (`--compare-run`)** đều có progress bar (`tqdm` + Ultralytics bar).
- Tuân thủ phân vai: Agent chỉ chạy Unit Tests, GPU Smoke Tests ngắn và đánh giá **Baseline E0** trên `valid` (`2,726` ảnh); **không** chạy full training (`E1`–`E5`) và **tuyệt đối không chạm tập `test` (`2,692` ảnh)**.

## 2. Kết quả từng bước triển khai

1. **Layer 6.4 Data Preprocessing:**
   - Tạo `modeling/configs/data.yaml`, `modeling/configs/exclude_train_md5_dups.txt`, `modeling/src/data/prepare.py`, `modeling/scripts/prepare_data.py`.
   - Chạy thực tế tạo `modeling/data/processed/SoccerNet_v3_H250/` bằng **NTFS hardlink** (`0` byte đĩa thừa): `14,358` train (loại đúng 10 MD5 dups) / `2,726` valid / `2,692` test; `data/raw/` bất biến 100%.
2. **Configs (Hardware Profiles & Experiments E0–E5):**
   - `modeling/configs/hardware/{local_rtx4060,colab}.yaml` (`nbs: 64`, `amp: true`, `cache: false`, `workers: 0` trên Windows / `4` trên Colab).
   - `modeling/configs/{eval_e0_baseline,train_e1_yolo26n_640,train_e2_yolo26n_1280,train_e3_yolo26n_p2_1280,train_e4_yolo26s_1280,train_e5_aug_1280}.yaml`.
3. **Crash-Safe Trainer & Ball-Priority Checkpoint Callback:**
   - `modeling/src/training/{callbacks,runner}.py`, `modeling/scripts/{train,smoke_train,download_pretrained}.py`.
   - Cô lập `YOLO_CONFIG_DIR` về `modeling/.ultralytics/` và `runs_dir` về `modeling/experiments/runs/`.
   - Tích hợp `BallCheckpointCallback` lưu `weights/best_ball.pt`, ghi `monitor/ball_metrics.csv`, tự `strip_optimizer` cuối run, tách đo `train_times` và `val_times` cho ETA chính xác.
   - Tích hợp **Windows Safety Guard** chống `WinError 1455` và kiểm tra tính khả dụng của `last.pt` trước khi `--resume`.
4. **Ball-Priority Evaluation & Error Analysis:**
   - `modeling/src/evaluation/{metrics,error_analysis}.py`, `modeling/scripts/evaluate.py`.
   - Hỗ trợ COCO remap (`32→0, 0→1`), AP@0.5 (101-pt), AP11 (11-pt), AP@0.5:0.95, Center-Distance `r=5px`/`10px`, quét `conf_ball`, FP/ảnh trên `524` ảnh `0-ball`, 7 lát cắt nối `image_tags.csv` (có `N` & `reliable_n`), Error Gallery 4× zoom, `--compare-run` xếp hạng toàn bộ ứng viên checkpoint, và khóa cứng `--split test`.
5. **Kiểm thử (Unit Test + GPU Smoke Test Suite + Normal Test E0):**
   - **Unit tests:** `pytest modeling/tests/ -v` → **17/17 PASSED** (`test_paths`, `test_data_audit`, `test_prepare_data`, `test_eval_metrics`, `test_training_config`).
   - **GPU Smoke Test Suite (`smoke_train.py --runs E1 E2 E3 --epochs 2 --fraction 0.015 --test-resume`) trên RTX 4060 8 GB (`workers=0`):**
     - `E1 (640, batch=16)`: **`2.57 GB`** VRAM (dư `5.43 GB`), `best_ball.pt` giữ Epoch 1 khi Epoch 2 bị `person` kéo `best.pt` mặc định.
     - `E1 --resume` từ `epoch0.pt`: **`2.60 GB`** VRAM, nối tiếp chính xác Epoch 2/2.
     - `E2 (1280, batch=4)`: **`3.08 GB`** VRAM (dư `4.92 GB`).
     - `E3 (P2 1280, batch=4)`: **`5.05 GB`** VRAM (dư `2.95 GB`), transfer **`360/902`** tensors (**`240/240` = 100% Backbone `0..10`**).
   - **Multi-checkpoint `--compare-run`:** kiểm chứng trên `smoke_e1_yolo26n_640` (`--limit 100`, 5 ứng viên checkpoint → chọn `best_ball.pt`).
   - **Baseline E0 Full Validation (`2,726` ảnh, `imgsz=640`, FP16 `quantize=16`):**
     - `Ball`: `AP@0.5 = 0.1843`, `AP11 = 0.2159`, `AP@0.5:0.95 = 0.0816`, Center `r=5px` `R = 0.2308` / `P = 0.4825` / `F1 = 0.3123` (`@conf_ball* = 0.20`), `0-ball` FP = `0.1927 FP/img` (`83.21%` sạch).
     - `Person`: `AP@0.5 = 0.8607`, `AP11 = 0.8373`, `AP@0.5:0.95 = 0.5644`.
     - Latency batch=1: `13.81 ms` infer / `22.66 ms` total (`p95 = 26.50 ms`).
6. **Tài liệu & Báo cáo:**
   - Tạo `modeling/docs/pipelines/{experiment.md, evaluation.md}`, cập nhật `modeling/docs/REPORT.md` (Section 6.4 & 7.1–7.3, loại sạch các nhãn `[cần kiểm]`), cập nhật `modeling/README.md`.

## 3. Lỗi thực tế phát hiện & đã xử lý triệt để

| Lỗi gặp trong kiểm thử | Nguyên nhân gốc | Cách vá vĩnh viễn |
| :--- | :--- | :--- |
| `compute_ap_coco101` lệch `0.9901` thay vì `1.0` | `np.interp` với sentinel `1.0` trùng `recalls[-1]=1.0` | Chuyển sang `np.searchsorted(recalls, x, side="left")` khớp 100% `pycocotools` |
| `OSError: [WinError 1455]` + treo DataLoader cuối Epoch 1 với `workers=2` | `DetectionTrainer.get_dataloader` đặt `workers * 2` cho val → spawn 6 worker CUDA trên Windows 16 GB RAM | Đổi mặc định `workers: 0` trong `local_rtx4060.yaml` + thêm Windows Safety Guard trong `runner.py` |
| `--resume` trên `last.pt` đã hoàn thành rơi sang `D:\...\runs\detect\train` | Ultralytics strip optimizer khi xong run (`epoch=-1`) | Kiểm tra `optimizer is not None` & `epoch >= 0` trước khi resume; khóa `runs_dir`; smoke test dùng `epoch0.pt` thật |
| Dòng thừa `epoch=3` trong `ball_metrics.csv` & ước lượng ETA bị phóng đại | `on_fit_epoch_end` gọi lại trong `final_eval`; công thức ETA cũ chia cả thời gian val cho `fraction` | Chặn `raw_epoch >= total_epochs`; tách đo `train_times` (`on_train_epoch_end`) và `val_times` |
| Spam `WARNING 'half' is deprecated` ở Ultralytics 8.4.215 | Ultralytics 8.4.215 thay `half=True` bằng `quantize=16` | Dùng `quantize=16` khi `DEFAULT_CFG` có trường `quantize` (giữ fallback `half` cho bản cũ) |
| FP Gallery chứa bóng close-up lệch tâm 6–8 px (`IoU > 0.70`) | `r=5px` chặt hơn `IoU` trên bóng replay lớn `140×140 px` | Lọc `max_iou >= 0.30` khi chọn ảnh cho thư mục `false_positives_ball/` để ưu tiên FP nền thật |
