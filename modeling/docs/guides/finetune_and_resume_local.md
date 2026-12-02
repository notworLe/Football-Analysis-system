---
title: Hướng dẫn Fine-tune & Resume Mô hình YOLO26 (Local Windows RTX 4060 & Quy trình Chuẩn)
scope: "Quy trình chuẩn bị dữ liệu, preflight, fine-tune (E1–E5), resume an toàn, đánh giá Validation/Test & promote checkpoint"
updated: "2026-12-02"
---

# HƯỚNG DẪN FINE-TUNE & RESUME MÔ HÌNH YOLO26 (LOCAL & QUY TRÌNH CHUẨN)

Tài liệu này hướng dẫn đầy đủ cách **huấn luyện tinh chỉnh (fine-tune)**, **chạy nối tiếp (`--resume`)** khi dừng giữa chừng, và **đánh giá / chốt trọng số** trên máy Local (Windows 11 + NVIDIA RTX 4060 Laptop 8 GB VRAM).

---

## 1. Kiến trúc File Cấu hình & Script Chính

Toàn bộ thí nghiệm dùng chung 1 bộ mã nguồn di động (chạy được cả Local Windows và Google Colab):

| Thành phần | Đường dẫn | Vai trò |
| :--- | :--- | :--- |
| Chuẩn bị dữ liệu sạch | `modeling/scripts/prepare_data.py` | Tạo `data/processed/` bằng **NTFS hardlink** (Windows) / **symlink** (Linux), loại 10 ảnh trùng MD5 trên train (`14,358 / 2,726 / 2,692`), **0 MB đĩa thừa**. |
| Huấn luyện & Resume | `modeling/scripts/train.py` | Entrypoint huấn luyện hỗ trợ `--preflight`, `--pilot`, `--resume`, tự gắn `WindowsSafeDetectionTrainer` & `BallCheckpointCallback`. |
| Đánh giá & Phân tích lỗi | `modeling/scripts/evaluate.py` | Chấm tách lớp (`AP@0.5`, `AP11`, `COCO mAP`, `Center Recall r=5/10px`, `0-Ball FP/img`), so sánh checkpoint (`--compare-run`), xuất 7 lát cắt & Error Gallery. |
| Profile phần cứng | `modeling/configs/hardware/local_rtx4060.yaml` | Thiết lập `batch_map` an toàn VRAM 8 GB (`640: b=32`, `1280: b=8`), `nbs=64`, `amp=true`, `workers=4` (Adaptive Guard). |
| Cấu hình thí nghiệm | `modeling/configs/train_e1_*.yaml` → `train_e5_*.yaml` | Chỉ đổi **1 biến mỗi run** (`E1: 640`, `E2: 1280`, `E3: P2 stride 4`, `E4: yolo26s`, `E5: augmentation nhẹ`). |

---

## 2. Điều kiện Tiên quyết (Bắt buộc trước khi chạy Local)

1. **Dữ liệu đã chuẩn bị sạch** (chỉ cần chạy 1 lần đầu tiên):
   ```powershell
   cd D:\notworLe\Desktop\gitvanhub\Football-Analysis-system
   python modeling/scripts/prepare_data.py
   ```
   Kiểm tra đầu ra phải đúng: `train = 14,358 | valid = 2,726 | test = 2,692`.
2. **Giải phóng System RAM trước khi train dài (QUAN TRỌNG TRÊN WINDOWS 16 GB RAM):**
   - `WindowsSafeDetectionTrainer` tự động giữ `workers=4` cho train và ép `workers=0` cho validation để chặn lỗi `WinError 1455` (tràn paging file).
   - **Adaptive RAM Guard** tự điều chỉnh `train workers` theo lượng RAM trống lúc khởi chạy:
     - RAM trống **`>= 6.0 GB`** *(đóng IDE + Chrome, chạy PowerShell rời)* → **`workers = 4`** → tốc độ tối đa (**~9.4 phút/ep** cho E2 `1280`, ~100% GPU).
     - RAM trống **`3.5 – 6.0 GB`** → tự hạ **`workers = 2`**.
     - RAM trống **`< 3.5 GB`** *(đang mở IDE + nhiều tab Chrome)* → tự hạ **`workers = 0`** → an toàn `0 crash` nhưng **chậm gấp ~3× (~30 phút/ep)**!
   - **Khuyến nghị:** Luôn đóng IDE + trình duyệt, cắm sạc laptop, tắt chế độ tự **Sleep** trong Windows Power Settings, rồi chạy trong cửa sổ **PowerShell rời**.

---

## 3. Quy trình Fine-tune từ Đầu (Cho Run mới: E1 / E2 / E3 / E4 / E5)

### Bước 1 — Kiểm tra nhanh VRAM & ước tính thời gian (`--preflight`, ~1–2 phút)
Chạy 1 epoch trên 10% tập train để kiểm tra Peak VRAM dưới `6.8 GB` (tránh tràn sang Shared RAM WDDM):
```powershell
python modeling/scripts/train.py --config configs/train_e2_yolo26n_1280.yaml --profile local --preflight
```

### Bước 2 — Chạy Fine-tune Đầy đủ (`80 epochs`, `patience = 20`)
Dùng đường dẫn Python của virtual environment trong PowerShell rời:
```powershell
cd D:\notworLe\Desktop\gitvanhub\Football-Analysis-system

# Ví dụ chạy E2 (YOLO26n @ 1280)
& "D:\notworLe\Desktop\IT\Programing Language\Python\virtual_environment\anything\Scripts\python.exe" modeling/scripts/train.py --config configs/train_e2_yolo26n_1280.yaml --profile local

# Các cấu hình mở rộng khác (đổi --config tương ứng):
# E1 (640 baseline fine-tune): configs/train_e1_yolo26n_640.yaml
# E3 (P2 head stride 4 @ 1280): configs/train_e3_yolo26n_p2_1280.yaml
# E4 (YOLO26s @ 1280):          configs/train_e4_yolo26s_1280.yaml
# E5 (Augmentation nhẹ @ 1280): configs/train_e5_aug_1280.yaml
```

### Bước 3 — Theo dõi Giám sát trong lúc Train
Sau mỗi epoch, hệ thống tự ghi đầy đủ vào `modeling/experiments/runs/<run_name>/`:
- `weights/best_ball.pt`: trọng số có điểm bóng cao nhất (`0.50*AP50 + 0.30*AP50-95 + 0.20*R`, kèm guard `person AP50 >= 0.80`).
- `weights/best.pt`: trọng số theo fitness mặc định Ultralytics.
- `weights/last.pt`: trạng thái epoch gần nhất (**giữ nguyên optimizer + EMA** để `--resume`).
- `weights/epoch5.pt`, `epoch10.pt`, ...: bản sao lưu định kỳ mỗi 5 epoch.
- `monitor/ball_metrics.csv`: nhật ký từng epoch (thời gian, Peak VRAM, P/R/AP riêng cho `ball` & `person`, cờ `saved_best_ball`).
- `results.csv` & `results.png`: đường cong `train/val loss` và `mAP`.

---

## 4. Quy trình Dừng An toàn & Chạy Nối tiếp (`--resume`)

### Cách dừng an toàn nếu cần ngắt giữa chừng
- Chờ epoch hiện tại chạy xong hoàn toàn (vừa qua bước validation và vừa ghi `last.pt`), rồi nhấn **`Ctrl + C`** 1 lần.
- **Nên backup nhanh trước khi resume** để luôn giữ bản đối chiếu an toàn:
  ```powershell
  Copy-Item modeling/experiments/runs/e2_yolo26n_1280/weights/last.pt modeling/experiments/runs/e2_yolo26n_1280/weights/backup_last.pt
  Copy-Item modeling/experiments/runs/e2_yolo26n_1280/weights/best_ball.pt modeling/experiments/runs/e2_yolo26n_1280/weights/backup_best_ball.pt
  ```

### Lệnh chạy nối tiếp (`--resume`)
Chỉ cần thêm cờ **`--resume`** vào đúng câu lệnh cũ:
```powershell
cd D:\notworLe\Desktop\gitvanhub\Football-Analysis-system
& "D:\notworLe\Desktop\IT\Programing Language\Python\virtual_environment\anything\Scripts\python.exe" modeling/scripts/train.py --config configs/train_e2_yolo26n_1280.yaml --profile local --resume
```

### Điều gì tự động xảy ra khi bật `--resume`?
1. `runner.py` kiểm tra `weights/last.pt` còn trạng thái `optimizer` và chưa chạy hết `epochs` (nếu đã hoàn tất 80/80 hoặc đã bị strip optimizer sẽ báo rõ thay vì chạy sai).
2. `BallCheckpointCallback(resume=True)` đọc lại `monitor/ball_metrics.csv` để **khôi phục đúng mốc điểm `best_ball_score` cao nhất trước đó** (không bị ghi đè nhầm bằng epoch kém hơn).
3. Ultralytics nạp nguyên **trọng số + EMA + trạng thái `MuSGD` + đúng nhịp giảm Learning Rate** tại epoch tiếp theo (ví dụ: `Resuming training .../last.pt from epoch 29 to 80 total epochs`).

> **Lưu ý khi muốn train thêm *sau khi đã chạy xong 80/80 epoch*:**
> Khi hoàn tất 80/80 epoch, Ultralytics sẽ strip optimizer khỏi `last.pt`, nên `--resume` sẽ không dùng được nữa. Nếu muốn fine-tune tiếp giai đoạn 2 (ví dụ với `lr0` nhỏ hơn `0.002` và `mosaic=0.0`), hãy tạo config mới trỏ `model.cfg_or_weights` tới `best_ball.pt` và chạy không cần `--resume`.

---

## 5. Đánh giá Sau khi Train & Chốt Mô hình (Chống Test Set Leakage)

### Bước 1 — Chấm Validation & Xếp hạng tất cả Checkpoint (`best_ball.pt` vs `best.pt` vs `last.pt`)
```powershell
python modeling/scripts/evaluate.py --config configs/train_e2_yolo26n_1280.yaml --split valid --compare-run e2_yolo26n_1280
```
Kết quả xuất tại `experiments/runs/e2_yolo26n_1280/val_eval/`:
- `checkpoint_comparison.csv`: bảng xếp hạng theo tiêu chí ưu tiên `ball`.
- `ball_conf_sweep.csv`: chọn ngưỡng `conf_ball*` tối ưu F1 (`r=5px`, kiểm soát `0-ball FP/img`).
- `slice_metrics.csv` & `error_gallery/`: phân tích lỗi 7 lát cắt và ảnh phóng to 4×.

### Bước 2 — Chấm Held-Out Test ĐÚNG 1 LẦN DUY NHẤT (chỉ sau khi chốt mô hình cuối)
```powershell
python modeling/scripts/evaluate.py --config configs/train_e2_yolo26n_1280.yaml --checkpoint experiments/runs/e2_yolo26n_1280/weights/best_ball.pt --split test --confirm-final-test-once
```
*(Bắt buộc phải có cờ `--confirm-final-test-once`, tuyệt đối không tune ngưỡng hay chọn checkpoint dựa trên kết quả Test!)*

### Bước 3 — Rút gọn & Đóng gói Trọng số Chốt sang `modeling/models/`
Sau khi PASS cổng kiểm tra Validation → Test, copy bản trọng số rút gọn (strip optimizer, ~5.3 MB) vào `modeling/models/` và cập nhật `modeling/models/model_metadata.json` để dùng cho [frontend/app.py](file:///d:/notworLe/Desktop/gitvanhub/Football-Analysis-system/frontend/app.py).
