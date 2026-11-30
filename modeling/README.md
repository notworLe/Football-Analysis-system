# Modeling Module — Football Object Detection (YOLO26)

## Purpose

Module `modeling/` chứa toàn bộ vòng đời phát triển mô hình ML/DL cho hệ thống phân tích bóng đá — phát hiện **`ball` (class 0)** và **`person` (class 1)** trên khung hình truyền hình dài từ dataset `SoccerNet_v3_H250`, ưu tiên cao nhất cho chất lượng phát hiện quả bóng và chạy chống crash trên cả **Local Windows (RTX 4060 Laptop 8 GB VRAM)** lẫn **Google Colab + Google Drive**.

## Directory Structure

```text
modeling/
├── configs/
│   ├── data.yaml                     # Portable POSIX dataset YAML (nc: 2, 0: ball, 1: person)
│   ├── exclude_train_md5_dups.txt    # 10 exact train MD5 duplicates excluded in Layer 6.4
│   ├── eda.yaml                      # Audit & EDA config
│   ├── hardware/
│   │   ├── local_rtx4060.yaml        # Local Windows RTX 4060 8 GB profile (workers=0, nbs=64, amp=True)
│   │   └── colab.yaml                # Google Colab GPU profile (workers=4, nbs=64, amp=True)
│   ├── eval_e0_baseline.yaml         # E0: yolo26n.pt COCO zero-shot (remap 32->0, 0->1)
│   └── train_e{1..5}_*.yaml          # E1 (640), E2 (1280), E3 (P2 1280), E4 (26s 1280), E5 (Aug 1280)
├── data/
│   ├── raw/SoccerNet_v3_H250/        # Immutable raw dataset (ignored by Git except SOURCE.md)
│   ├── interim/                      # Cleaning logs & audit JSON (ignored by Git)
│   └── processed/SoccerNet_v3_H250/  # Zero-copy NTFS hardlinks / POSIX symlinks (ignored by Git)
├── docs/
│   ├── REPORT.md                     # Báo cáo tổng thể pipeline (Layers 1–7)
│   ├── pipelines/
│   │   ├── experiment.md             # So sánh các run E0–E5, bảng VRAM & ETA RTX 4060
│   │   └── evaluation.md             # Báo cáo đánh giá chi tiết E0 (per-class, sweep, 7 slices)
│   └── 2311.06892v1.pdf              # Paper tham chiếu Moutselos & Maglogiannis (2023)
├── experiments/
│   ├── eda/                          # summary.json, image_tags.csv, match_splits.csv, plots/
│   └── runs/<run_name>/              # monitor/ (ball_metrics.csv), val_eval/, weights/ (ignored by Git)
├── models/pretrained/                # Pretrained weights (yolo26n.pt, yolo26s.pt — ignored by Git)
├── scripts/                          # CLI entrypoints (all with progress bars)
│   ├── run_eda.py                    # Layer 6.2–6.3 Audit & EDA
│   ├── prepare_data.py               # Layer 6.4 Zero-copy processed dataset builder
│   ├── download_pretrained.py        # Fetch official YOLO26 pretrained weights
│   ├── smoke_train.py                # One-command GPU smoke test (E1/E2/E3 + --resume + VRAM report)
│   ├── train.py                      # Main fine-tuning entrypoint (--preflight, --pilot, --resume)
│   └── evaluate.py                   # Ball-priority eval, conf sweep, 7 slices, gallery, --compare-run
├── src/
│   ├── utils/paths.py                # Portable path resolver (Local Windows <-> Colab/Drive)
│   ├── data/                         # audit.py, eda.py, visualize.py, prepare.py
│   ├── training/                     # runner.py (Windows WinError 1455 guard), callbacks.py (best_ball.pt)
│   └── evaluation/                   # metrics.py (AP11/COCO/Center r=5px/0-ball FP), error_analysis.py
└── tests/                            # 17 unit tests (pytest)
```

## Quickstart Commands (Local Windows RTX 4060 8 GB — có Progress Bar)

Chạy từ thư mục gốc repo `Football-Analysis-system/`:

### 1. Chuẩn bị dữ liệu & tải pretrained weights (1 lần duy nhất)

```bash
# Tạo data/processed/ bằng NTFS hardlink (0 byte ổ cứng thêm, giữ nguyên data/raw/)
python modeling/scripts/prepare_data.py

# Tải trọng số yolo26n.pt (5.3 MB) vào modeling/models/pretrained/
python modeling/scripts/download_pretrained.py --models yolo26n.pt
```

### 2. Chạy Smoke Test xác minh GPU & Resume (~15 phút cho cả E1/E2/E3, hoặc chỉ E1 ~4 phút)

```bash
# Smoke test nhanh riêng E1 + kiểm tra --resume (~4 phút)
python modeling/scripts/smoke_train.py --runs E1 --epochs 2 --fraction 0.015 --test-resume

# Smoke test đủ E1 (640), E2 (1280), E3 (P2 1280) + --resume
python modeling/scripts/smoke_train.py --runs E1 E2 E3 --epochs 2 --fraction 0.015 --test-resume
```

### 3. Pre-flight Check (khuyến nghị chạy sau khi reset máy để đo tốc độ & VRAM thật)

```bash
# Chạy 1 epoch trên 10% train (~1,436 ảnh) -> in peak VRAM và ước lượng thời gian full chính xác
python modeling/scripts/train.py --config configs/train_e1_yolo26n_640.yaml --profile local --preflight
python modeling/scripts/train.py --config configs/train_e2_yolo26n_1280.yaml --profile local --preflight
```

### 4. Fine-tuning Full trên Local — Chế độ Terminal hiệu năng cao (tắt IDE / trình duyệt)

> **Cấu hình đã tối ưu & đo thật trên RTX 4060 8 GB + CPU 8C/16T:** `WindowsSafeDetectionTrainer` chạy full **`workers=4`** cho train và ép **`workers=0`** cho validation (tăng tốc **~3×** mà không bao giờ dính `WinError 1455`), tự hạ `4 → 2 → 0` nếu RAM trống thấp. Toàn bộ `E1`–`E5` đặt `epochs=80`, `patience=20`, `nbs=64`, tự lưu `best_ball.pt`, `best.pt`, `epoch*.pt` (mỗi 5 epoch), `last.pt`.

```bash
# Vòng 1 — E1: yolo26n @ 640 (batch=32, 4.77 GB VRAM, ~2.7 phút/epoch -> ~2.5–3.6 giờ)
python modeling/scripts/train.py --config configs/train_e1_yolo26n_640.yaml --profile local

# Vòng 2 — E2: yolo26n @ 1280 (batch=8, 5.79 GB VRAM; ưu tiên số 1 cho quả banh nhỏ)
python modeling/scripts/train.py --config configs/train_e2_yolo26n_1280.yaml --profile local

# Vòng 3 — E3: yolo26n-p2 @ 1280 (batch=4, 5.04 GB VRAM) — nên chạy --pilot trước
python modeling/scripts/train.py --config configs/train_e3_yolo26n_p2_1280.yaml --profile local --pilot
python modeling/scripts/train.py --config configs/train_e3_yolo26n_p2_1280.yaml --profile local
```

### 5. Nối tiếp khi tắt máy / Ctrl+C (`--resume`)

```bash
python modeling/scripts/train.py --config configs/train_e1_yolo26n_640.yaml --profile local --resume
```

### 6. Đánh giá ưu tiên Quả Banh & So sánh toàn bộ Checkpoint trên Validation

```bash
# Baseline E0 (COCO zero-shot)
python modeling/scripts/evaluate.py --config configs/eval_e0_baseline.yaml --split valid

# So sánh toàn bộ ứng viên (best_ball.pt, best.pt, last.pt, epoch*.pt) sau khi train xong E1 hoặc E2
python modeling/scripts/evaluate.py --config configs/train_e1_yolo26n_640.yaml --compare-run e1_yolo26n_640
python modeling/scripts/evaluate.py --config configs/train_e2_yolo26n_1280.yaml --compare-run e2_yolo26n_1280
```

> **Lưu ý chống lộ tập Test:** `evaluate.py` mặc định chạy `--split valid` và **chặn cứng `--split test`** trừ khi truyền tường minh `--confirm-final-test-once` ở bước chốt model duy nhất cuối cùng.

## Google Colab + Google Drive Mode

Giữ nguyên 100% script, chỉ đổi `--profile colab` và (tùy chọn) trỏ `--data-root` sang SSD tạm `/content/data`:

```bash
export MODELING_ROOT=/content/drive/MyDrive/Football-Analysis-system/modeling
export DATA_ROOT=/content/data
python $MODELING_ROOT/scripts/prepare_data.py
python $MODELING_ROOT/scripts/train.py --config configs/train_e2_yolo26n_1280.yaml --profile colab
```

## Automated Tests

```bash
pytest modeling/tests/ -v
```
