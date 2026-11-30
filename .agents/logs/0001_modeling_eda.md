---
title: Task Log - 0001 Modeling EDA & Data Cleaning Audit
doc_type: Log
author: Antigravity
ai_assisted: true
ai_agent: Antigravity
created: 2026-11-30
updated: 2026-11-30
version: 0.1.0
status: done
---

# Execution Log — `0001_modeling_eda`

## Task

- **Task reference:** [`.agents/tasks/0001_modeling/TASK.md`](../tasks/0001_modeling/TASK.md)
- **Approved Plan:** [`.agents/tasks/0001_modeling/plans/0001_EDA_PLAN.md`](../tasks/0001_modeling/plans/0001_EDA_PLAN.md) (`v0.2.1`)

## Objective

Hoàn thành Layer 6.1 (Provenance), 6.2 (Data Cleaning Audit) và 6.3 (Exploratory Data Analysis) trên toàn bộ dataset gốc `SoccerNet_v3_H250` (`19,786` ảnh) tại local theo đúng cấu trúc tính từ `modeling/`, kèm thiết kế `root_path` dùng chung cho Local (Windows) ↔ Google Colab + Google Drive, làm bằng chứng định lượng cho Layer 6.4 & Layer 7.1 (chưa chốt model).

## Summary

- Dựng khung thư mục chuẩn bên dưới `modeling/` (`src/utils/`, `src/data/`, `scripts/`, `configs/`, `tests/`, `data/interim/`, `experiments/eda/{plots,samples}/`) và viết `modeling/README.md`, `modeling/data/raw/SoccerNet_v3_H250/SOURCE.md`.
- Cập nhật `.gitignore` chặn dữ liệu thô/tạm (`modeling/data/raw/*` trừ `SOURCE.md`, `modeling/data/{interim,processed}/`), checkpoints/models, `*.cache`, và các artifact EDA nặng (`modeling/experiments/eda/box_stats.csv`, `modeling/experiments/eda/samples/`), đồng thời giữ lại `summary.json`, `match_splits.csv`, `image_tags.csv`, `plots/*.png` trên Git để đồng bộ sang Colab/Drive.
- Xây dựng module quản lý đường dẫn `modeling/src/utils/paths.py` hỗ trợ giải quyết `MODELING_ROOT` (CLI `--root` → env `MODELING_ROOT` → auto-detect theo `__file__`, độc lập `cwd`) và tách riêng `DATA_ROOT` (`--data-root` / env `DATA_ROOT`) cho kịch bản SSD tạm trên Colab.
- Cài đặt bộ audit/EDA/visualization trong `modeling/src/data/{audit.py, eda.py, visualize.py}` + CLI `modeling/scripts/run_eda.py` + config `modeling/configs/eda.yaml` (chỉ đọc `data/raw/`, không cài thêm thư viện).
- Thực thi đầy đủ Smoke Test và Normal Test trên toàn bộ `19,786` ảnh / `289,690` bounding boxes (`139.3s`).
- Đồng bộ nguồn dataset Zenodo và cập nhật toàn bộ kết quả đo thật (6.1–6.3) cùng nhận định kỹ thuật cho 6.4 & 7.1 vào `modeling/docs/REPORT.md`.
- Không chỉnh sửa bất kỳ file nào trong `.agents/rules/` hay `.agents/tasks/0001_modeling/TASK.md`; không sửa/xóa file nào trong `modeling/data/raw/SoccerNet_v3_H250/{train,valid,test}/`.

## Modified Files

- `.gitignore`
- `.agents/tasks/0001_modeling/plans/0001_EDA_PLAN.md`
- `modeling/README.md`
- `modeling/docs/REPORT.md`
- `modeling/data/raw/SoccerNet_v3_H250/SOURCE.md`
- `modeling/configs/eda.yaml`
- `modeling/src/__init__.py`
- `modeling/src/utils/__init__.py`
- `modeling/src/utils/paths.py`
- `modeling/src/data/__init__.py`
- `modeling/src/data/audit.py`
- `modeling/src/data/eda.py`
- `modeling/src/data/visualize.py`
- `modeling/scripts/run_eda.py`
- `modeling/tests/conftest.py`
- `modeling/tests/test_paths.py`
- `modeling/tests/test_data_audit.py`
- `.agents/logs/0001_modeling_eda.md`
- `.agents/knowledge_extraction/0001_soccernet_h250_data_characteristics.md`

## Deliverables

- **Tracked trên Git (nhẹ, phục vụ Local ↔ Colab):**
  - `modeling/experiments/eda/summary.json`
  - `modeling/experiments/eda/match_splits.csv` (`399` trận)
  - `modeling/experiments/eda/image_tags.csv` (`19,786` dòng tag slice cho Error Analysis)
  - `modeling/experiments/eda/plots/01_split_resolution_league.png` → `06_occlusion_and_outliers.png`
- **Local / Ignored trên Git:**
  - `modeling/data/interim/cleaning_log.csv`
  - `modeling/data/interim/problems.json`
  - `modeling/data/interim/exclude_list.txt` (`10` bản sao trùng MD5 trong `train`)
  - `modeling/experiments/eda/box_stats.csv` (`289,690` dòng)
  - `modeling/experiments/eda/samples/` (`40` ảnh mẫu có bbox + ô phóng to 4× vùng `ball` và `samples_index.csv`)

## Test Result

### 1. Smoke Test — **PASS**

- **Unit Tests (`pytest modeling/tests/ -v`):** `10 passed in 3.21s` (sau khi tinh chỉnh margin biểu đồ chạy lại `pytest modeling/tests/ -q`: `10 passed in 2.21s`). Bao phủ `paths.py` (CLI/env/auto-detect, tách `DATA_ROOT`, đường dẫn Windows backslash, không phụ thuộc `cwd`) và `audit.py`/`eda.py` (ảnh hỏng, missing/orphan/empty/invalid label, clipped box, dup box IoU, MD5 duplicate, match leakage, letterbox math, ball-person IoA).
- **CLI Smoke Test từ repo root (`python modeling/scripts/run_eda.py --limit 50`):** Exit code `0` (`13.4s`), xử lý `150` ảnh / `2,333` boxes, sinh đủ `6` biểu đồ + `40` ảnh mẫu.
- **CLI Smoke Test từ `modeling/` (`Set-Location modeling; python scripts/run_eda.py --limit 10 --skip-samples`):** Exit code `0` (`10.9s`), tự nhận đúng cùng `MODELING_ROOT` và `DATA_ROOT`.

### 2. Normal Test — **PASS**

- **Lệnh chạy:** `python modeling/scripts/run_eda.py` (full `19,786` ảnh, bật full decode verify + full MD5).
- **Kết quả xác minh:**
  - Exit code `0`, thời gian chạy `139.3s`.
  - Tổng ảnh: `19,786` (`train`: `14,368` / `valid`: `2,726` / `test`: `2,692`), tổng trận: `399` (`290` / `55` / `54`), `unparsed_filenames = 0`.
  - Tổng box hợp lệ: `289,690` (`ball`: `15,502`, `person`: `274,188`, `person:ball = 17.687:1`), ảnh có `ball`: `15,491` (`78.29%`).
  - Lỗi chất lượng: `corrupted = 0`, `missing_labels = 0`, `orphan_labels = 0`, `empty_labels = 0`, `label_errors = 0`, `clipped_boxes = 0`, `dup_box = 1` (`train`, `person`, IoU `0.95137`).
  - Rò rỉ & trùng lặp: `cross_split_match_leakage = 0`, `cross_split_md5_duplicates = 0`; trùng MD5 nội bộ: `10` cặp trên `train` (xuất sang `exclude_list.txt`), `1` cặp trên `valid`, `0` trên `test`.
  - Kiểm tra trực quan bằng ảnh thực tế (`01..06_*.png` và 5 ảnh mẫu trong `samples/`): phát hiện chữ chạm tiêu đề nhẹ ở subplot 1a & 2a → đã sửa `ylim` headroom trong `visualize.py`, vẽ lại 6 biểu đồ và re-verify ảnh + pytest (`10 passed`).
  - Kiểm tra `git status -u modeling/data modeling/experiments`: xác nhận đúng chỉ `SOURCE.md`, `summary.json`, `match_splits.csv`, `image_tags.csv`, `plots/*.png` hiện untracked; toàn bộ raw data, interim, `box_stats.csv` và `samples/` được `.gitignore` lọc sạch.

## Remaining Issues

- Chưa triển khai Layer 6.4 (`modeling/configs/data.yaml` + danh sách train đã loại 10 ảnh trùng MD5) và chưa sang Layer 7.1 (Model Selection + setup Colab training) — chờ Kỹ sư xem kết quả EDA để lên Plan tiếp theo.
- Có `1` cặp ảnh trùng MD5 nội bộ trong `valid` (`Lille0-1ParisSG_14.jpg` và `_14_0.jpg`) đang được giữ nguyên để khớp số lượng `2,726` của paper gốc `2311.06892v1.pdf`; cần lưu ý không gây nhầm lẫn nếu về sau muốn dedup cả `valid`.
- `france_ligue-1` chiếm tỉ lệ rất nhỏ trên tập `test` (`1.71%`, `46` ảnh) so với `train` (`10.48%`) và `valid` (`11.78%`).
- Hai mục `[Agent trích từ bài]` tại mục 3.1 và 3.4 của `modeling/docs/REPORT.md` vẫn giữ nguyên (ngoài scope Plan EDA này).
