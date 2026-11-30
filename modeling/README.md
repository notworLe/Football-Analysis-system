# Modeling Module — Football Object Detection

## Purpose

Module `modeling/` chứa toàn bộ vòng đời phát triển mô hình ML/DL cho hệ thống phân tích bóng đá (trọng tâm tối thiểu: object detection phát hiện `ball` và `person` trên khung hình truyền hình dài từ dataset `SoccerNet_v3_H250`).

## Directory Structure

Toàn bộ cấu trúc ML theo quy ước dự án được tính từ gốc `modeling/`:

```text
modeling/
├── configs/                  # Base & reusable YAML configs (relative POSIX paths)
├── data/
│   ├── raw/                  # Immutable raw datasets (ignored by Git except SOURCE.md)
│   │   └── SoccerNet_v3_H250/
│   │       └── SOURCE.md
│   ├── interim/              # Cleaning logs, problems.json, exclude_list.txt (ignored by Git)
│   └── processed/            # Training-ready dataset / symlinks (ignored by Git)
├── docs/
│   ├── REPORT.md             # Báo cáo pipeline tổng thể
│   └── 2311.06892v1.pdf      # Paper baseline Moutselos & Maglogiannis (2023)
├── experiments/
│   ├── eda/                  # EDA summary, image_tags, match_splits, plots (+ ignored heavy CSV/samples)
│   └── runs/                 # Per-run monitor/, val_eval/, weights/ (weights ignored by Git)
├── models/                   # Promoted final checkpoints & exported artifacts (ignored by Git)
├── scripts/                  # CLI entrypoints (run_eda.py, train.py, ...)
├── src/
│   ├── utils/                # Path resolution (Local Windows <-> Colab/Drive), config helpers
│   └── data/                 # Data Cleaning Audit, EDA, Visualization
└── tests/                    # Unit tests & Smoke tests
```

## Path Resolution (Local Windows ↔ Google Colab / Google Drive)

- **Local (Windows):** Xử lý dữ liệu (Cleaning Audit, EDA, Preprocessing) và chạy Unit/Smoke/Normal Test.
- **Google Colab + Google Drive:** Clone repo vào Google Drive (vd `/content/drive/MyDrive/gitvanhub/Football-Analysis-system/`), đặt dataset tại `modeling/data/raw/SoccerNet_v3_H250/`. Mọi output sinh ra cũng đi theo đúng cây thư mục trong `modeling/`.
- Toàn bộ đường dẫn được quản lý qua `modeling/src/utils/paths.py`:
  1. `MODELING_ROOT`: ưu tiên CLI `--root` → biến môi trường `MODELING_ROOT` → tự phát hiện từ vị trí mã nguồn (`modeling/`), không phụ thuộc `cwd`.
  2. `DATA_ROOT`: ưu tiên CLI `--data-root` → biến môi trường `DATA_ROOT` → `<MODELING_ROOT>/data` (hỗ trợ đọc dataset từ SSD tạm `/content/data` trên Colab trong khi vẫn lưu runs/checkpoints trên Drive).
  3. Mọi đường dẫn trong `modeling/configs/*.yaml` dùng đường dẫn tương đối kiểu POSIX (`/`).

## Usage

Chạy Data Cleaning Audit & EDA (từ root repo hoặc từ thư mục `modeling/`):

```bash
# Smoke test (50 ảnh mỗi split)
python modeling/scripts/run_eda.py --limit 50

# Full audit & EDA trên toàn bộ SoccerNet_v3_H250
python modeling/scripts/run_eda.py

# Ghi đè root_path (ví dụ trên Google Colab)
python modeling/scripts/run_eda.py --root /content/drive/MyDrive/gitvanhub/Football-Analysis-system/modeling
```

Chạy kiểm thử tự động:

```bash
pytest modeling/tests/
```
