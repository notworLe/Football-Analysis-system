---
title: 0001 EDA Plan - Data Cleaning Audit & EDA (SoccerNet_v3_H250)
doc_type: Plan
author: Antigravity
ai_assisted: true
ai_agent: Antigravity
created: 2026-11-30
updated: 2026-11-30
version: 0.2.2
status: done
---

# Plan — 0001 EDA (`SoccerNet_v3_H250`)

## Objective

Thực hiện trọn vẹn **Layer 6.1 (Provenance), 6.2 (Data Cleaning Audit) và 6.3 (Exploratory Data Analysis)** trên toàn bộ dataset gốc `SoccerNet_v3_H250` tại local (`modeling/data/raw/SoccerNet_v3_H250`), từ đó tạo bằng chứng định lượng và trực quan thực tế làm cơ sở cho **Layer 6.4 (Data Preprocessing)** và **Layer 7.1 (Model Selection)** — **chưa chốt model** trước khi có kết quả EDA thật.

Tham chiếu task chỉ hướng: [`.agents/tasks/0001_modeling/TASK.md`](../TASK.md) và [`modeling/docs/REPORT.md`](../../../../modeling/docs/REPORT.md).

---

## Understanding

### Các quyết định và ràng buộc cứng đã được Kỹ sư xác nhận

1. **NGHIÊM CẤM sửa `.agents/rules/`:** Tuyệt đối không chỉnh sửa bất kỳ file nào trong `.agents/rules/` (bao gồm `PROJECT_RULE.md` và toàn bộ `dl-rule/`). Cây thư mục thực tế của module ML chỉ được ghi tại `modeling/README.md` và `modeling/docs/REPORT.md`.
2. **Nguồn dữ liệu chính thức:** Dùng bản gốc **`SoccerNet_v3_H250`** của Moutselos & Maglogiannis (2023) ([GitHub](https://github.com/kmouts/SoccerNet_v3_H250) / [Zenodo DOI 10.5281/zenodo.7808511](https://zenodo.org/records/7808511), CC BY 4.0) đã giải nén tại `modeling/data/raw/SoccerNet_v3_H250/` (`train`: 14,368 · `valid`: 2,726 · `test`: 2,692 = 19,786 ảnh). Bỏ toàn bộ tham chiếu bản re-upload `Ultralytics Platform (chutso)`.
3. **Ranh giới cấu trúc repo:** Toàn bộ cấu trúc ML theo quy ước (`data/`, `src/`, `scripts/`, `configs/`, `experiments/`, `models/`, `tests/`, `docs/`) **nằm gọn và tính từ thư mục `modeling/`** (không đụng tới `backend/` và `frontend/`).
4. **Kiến trúc môi trường Local ↔ Google Colab + Google Drive & xử lý `root_path`:**
   - **Local (Windows, Python 3.13.14):** Xử lý toàn bộ dữ liệu (Data Cleaning Audit, EDA, Preprocessing, viết code & chạy Unit/Smoke/Normal Test).
   - **Google Colab + Google Drive (giai đoạn training sau):** Colab không tương tác trực tiếp với ổ đĩa local. Kỹ sư sẽ mount Google Drive (vd `/content/drive/MyDrive/gitvanhub/`), clone repo GitHub vào đó, đặt dataset đúng vị trí `modeling/data/raw/SoccerNet_v3_H250/`, và mọi file Colab sinh ra (`experiments/runs/`, `models/`, logs...) cũng nằm trên Drive theo đúng cây thư mục `modeling/` — **chỉ khác `root_path`**.
   - **Yêu cầu thiết kế `root_path` ngay từ Plan EDA này:**
     - Tạo module resolver dùng chung `modeling/src/utils/paths.py` (tái sử dụng xuyên suốt Data → Training → Evaluation → Inference trên cả Windows local và Linux/Colab).
     - Resolve `MODELING_ROOT` theo thứ tự ưu tiên rõ ràng: **(1) CLI `--root` → (2) biến môi trường `MODELING_ROOT` → (3) auto-detect từ `Path(__file__).resolve()`**, hoàn toàn không phụ thuộc `cwd` và tuyệt đối không hardcode đường dẫn Windows hay `/content/drive/...`.
     - Hỗ trợ override riêng `DATA_ROOT` (`--data-root` / env `DATA_ROOT`, mặc định `<MODELING_ROOT>/data`) để sau này trên Colab nếu đọc 19,786 ảnh qua Drive FUSE bị nghẽn I/O, kỹ sư có thể trỏ `DATA_ROOT` sang SSD tạm `/content/data` trong khi vẫn giữ mọi output/checkpoint ghi về `<MODELING_ROOT>/experiments/` trên Google Drive mà không cần sửa code.
     - Toàn bộ đường dẫn trong `modeling/configs/*.yaml` viết dạng **relative POSIX (`/`) tính từ `MODELING_ROOT`**.
5. **Chưa chốt model:** EDA phải cung cấp đầy đủ bằng chứng định lượng (đặc biệt là kích thước `ball` theo pixel gốc, theo độ phân giải `720p/1080p/<720p`, và sau khi letterbox về `imgsz = 640 / 960 / 1280` đối chiếu paper `modeling/docs/2311.06892v1.pdf`) để kỹ sư và agent đánh giá khách quan ở Layer 7.1.
6. **`.gitignore`:** Đã được cập nhật để loại trừ `modeling/data/raw/*` (giữ `SOURCE.md`), `modeling/data/interim/`, `modeling/data/processed/`, `modeling/experiments/runs/*/weights/`, `modeling/models/`, `*.cache`, `*.pt`, `*.pth`, `*.onnx`, `*.engine`.
7. **Thư viện trên local:** Đã xác nhận có sẵn `numpy`, `pandas`, `PIL`, `cv2`, `matplotlib`, `seaborn`, `yaml`, `tqdm` — **không cài thêm dependency mới**.

### Assumptions đã được Kỹ sư xác nhận

- **Assumption 1 (Git tracking output EDA — ĐÃ XÁC NHẬN):**
  - Cleaning logs/reports lưu tại `modeling/data/interim/` (đã ignore).
  - Giữ trên Git: `summary.json`, `match_splits.csv`, `image_tags.csv`, `plots/*.png` trong `modeling/experiments/eda/`.
  - Ignore trên Git (đã bổ sung vào `.gitignore`): `modeling/experiments/eda/box_stats.csv` và `modeling/experiments/eda/samples/`.
- **Assumption 2 (Regex tên file & `labels.cache` — ĐÃ XÁC NHẬN):**
  - Parse tên file dạng `<league>_<season>_<match>_<frame_idx>[_<replay_idx>].jpg` theo regex và ghi log rõ mọi tên file không khớp (nếu có).
  - Giữ nguyên 2 file `labels.cache` có sẵn trong `data/raw/SoccerNet_v3_H250/{train,valid}/`; script đọc trực tiếp từ `.jpg` và `.txt`.
- **Assumption 3 (Phạm vi cập nhật tài liệu — ĐÃ XÁC NHẬN):**
  - Không đụng `.agents/tasks/0001_modeling/TASK.md`, không đụng `.agents/rules/*`.
  - Mục `[Agent trích từ bài]` ở 3.1/3.4 trong `REPORT.md` để ngoài scope Plan EDA này.

---

## Scope

### In Scope

- Dựng khung thư mục chuẩn bên dưới `modeling/` (`src/utils/`, `src/data/`, `scripts/`, `configs/`, `data/interim/`, `experiments/eda/{plots,samples}/`, `tests/`).
- Xây dựng module quản lý đường dẫn `modeling/src/utils/paths.py` tương thích 100% giữa Windows local và Linux Google Colab/Drive (có unit test riêng).
- Đồng bộ thông tin dataset gốc `SoccerNet_v3_H250` (Zenodo/GitHub) trong `modeling/docs/REPORT.md`, tạo `modeling/README.md` và `modeling/data/raw/SoccerNet_v3_H250/SOURCE.md`.
- Viết cấu hình `modeling/configs/eda.yaml` (config-first, relative POSIX paths tính từ `MODELING_ROOT`).
- Viết module Data Cleaning Audit & EDA trong `modeling/src/data/` (`audit.py`, `eda.py`, `visualize.py`) và CLI `modeling/scripts/run_eda.py`.
- Viết và chạy Unit/Smoke Test (`modeling/tests/test_paths.py`, `modeling/tests/test_data_audit.py`, `run_eda.py --limit 50`), sau đó chạy Normal Test (full audit & EDA trên toàn bộ 19,786 ảnh `train`/`valid`/`test`).
- Xuất toàn bộ số liệu, `image_tags.csv`, 6 biểu đồ phân tích và 40 ảnh mẫu có vẽ bbox + ô phóng to vùng `ball` để kiểm tra chất lượng nhãn trực quan.
- Cập nhật số liệu thực tế và *Nội dung kỹ thuật* (Input/Output thực tế) vào Mục 6.1, 6.2, 6.3 của `modeling/docs/REPORT.md`, kèm nhận định định lượng làm đầu vào cho Layer 6.4 & Layer 7.1 (chưa chốt model).
- Ghi log kết quả vào `.agents/logs/0001_modeling_eda.md` và trích xuất tri thức (nếu có) vào `.agents/knowledge_extraction/`.

### Out of Scope

- **Mọi chỉnh sửa trong `.agents/rules/` (Cấm tuyệt đối).**
- Chốt model, viết code training, hoặc setup notebook Google Colab (thuộc các Plan tiếp theo sau khi có EDA thật).
- Sửa/xóa bất kỳ file nào trong `modeling/data/raw/` (giữ nguyên tính bất biến).
- Tạo `data/processed/` hoặc chốt chiến lược augmentation/resize (Layer 6.4 sẽ chốt sau khi đọc kết quả Cleaning & EDA).
- Đụng tới `backend/`, `frontend/`, `README.md` ở root, hoặc `.agents/tasks/0001_modeling/TASK.md`.
- Trích xuất benchmark cho mục 3.1/3.4 trong `REPORT.md`.

---

## Work Breakdown

Mỗi bước thực thi độc lập và đi qua Self Audit theo `EXECUTION.md`:

### Step 1: Chuẩn hóa cấu trúc `modeling/`, tạo `SOURCE.md`, `modeling/README.md` & đồng bộ `REPORT.md`
- Tạo cấu trúc tối thiểu cho giai đoạn Data Engineering bên trong `modeling/`:
  - `modeling/src/__init__.py`, `modeling/src/utils/__init__.py`, `modeling/src/data/__init__.py`
  - `modeling/scripts/`, `modeling/configs/`, `modeling/tests/`
  - `modeling/data/interim/`, `modeling/experiments/eda/plots/`, `modeling/experiments/eda/samples/`
- Tạo `modeling/README.md` ghi rõ cây thư mục thực tế tính từ `modeling/`, quy ước `MODELING_ROOT` / `DATA_ROOT` cho Local (Windows) và Google Colab + Google Drive.
- Tạo `modeling/data/raw/SoccerNet_v3_H250/SOURCE.md` ghi rõ: nguồn Zenodo DOI `10.5281/zenodo.7808511`, repo `kmouts/SoccerNet_v3_H250`, giấy phép CC BY 4.0 + citation, MD5 `YOLO.zip`, số file kiểm đếm thực tế (`14,368 / 2,726 / 2,692`), ghi chú về 2 file `labels.cache` có sẵn.
- Đồng bộ phần đầu & Mục 1–2 của `modeling/docs/REPORT.md` từ bản Ultralytics (`chutso`) sang bản gốc `SoccerNet_v3_H250` (Zenodo/GitHub) và chuẩn hóa mọi đường dẫn tương đối tính từ `modeling/`.
- *(Nếu Kỹ sư chốt Assumption 1)* cập nhật thêm ignore cho `box_stats.csv` và `samples/` trong `.gitignore`.

### Step 2: Xây dựng Path Resolver (`modeling/src/utils/paths.py`) & Cấu hình EDA (`modeling/configs/eda.yaml`)
- **`modeling/src/utils/paths.py`:**
  - `resolve_modeling_root(cli_root=None) -> Path`: ưu tiên `cli_root` → env `MODELING_ROOT` → tự suy ra từ `Path(__file__).resolve().parents[2]` (luôn trỏ đúng tới `.../modeling` dù chạy từ repo root, từ `modeling/`, hay từ notebook Colab).
  - `resolve_data_root(modeling_root, cli_data_root=None) -> Path`: ưu tiên `cli_data_root` → env `DATA_ROOT` → `modeling_root / "data"`.
  - `resolve_path(path_value, modeling_root, data_root=None) -> Path`: chuẩn hóa đường dẫn relative POSIX trong YAML thành `Path` tuyệt đối; tự động ánh xạ các đường dẫn bắt đầu bằng `data/` qua `data_root` nếu có override (hỗ trợ kịch bản Drive vs SSD tạm trên Colab mà vẫn giữ nguyên `modeling_root` trên Drive cho outputs/runs).
- **`modeling/configs/eda.yaml`:**
  - Đường dẫn hoàn toàn relative POSIX: `dataset_rel: data/raw/SoccerNet_v3_H250`, `interim_dir: data/interim`, `eda_dir: experiments/eda`.
  - `splits: [train, valid, test]`, `classes: {0: ball, 1: person}`.
  - `audit`: ngưỡng tọa độ `[0.0, 1.0]`, `dup_box_iou: 0.95`, `h250_max_px: 250`.
  - `eda`: `target_imgsz: [640, 960, 1280]`, `stride_thresholds_px: [4, 8, 12, 16]`, các bin phân nhóm `ball_size_bin` và `person_count_bin` cho `image_tags.csv`.
  - `sampling`: `seed: 42`, `num_samples: 40` (phân tầng: ball siêu nhỏ, ball trung bình, ball chồng lấn `person`, ảnh không có ball, ảnh đông người, outliers).

### Step 3: Cài đặt Core Data Audit & EDA Modules (`modeling/src/data/`)
1. **`modeling/src/data/audit.py` (Layer 6.2 — Data Cleaning Audit):**
   - Quét toàn bộ ảnh & nhãn trên `train`, `valid`, `test` (mở chỉ đọc `.jpg`/`.txt`, bỏ qua `.cache`).
   - Kiểm tra 5 nhóm lỗi theo `REPORT.md` mục 6.2:
     - **Corrupted images:** kiểm tra mở & decode ảnh.
     - **Missing / orphan labels:** ảnh không có `.txt` tương ứng, hoặc `.txt` không có ảnh tương ứng.
     - **Empty label files:** file `.txt` rỗng (0 đối tượng) — đếm & ghi nhận, **không** tự xóa.
     - **Incorrect labels:** sai số cột (`!= 5`), NaN/Inf, `class not in {0, 1}`, `x_c, y_c` ngoài `[0, 1]`, `w <= 0` hoặc `h <= 0`, box tràn biên (`x1 < 0`, `y1 < 0`, `x2 > 1`, `y2 > 1`), box trùng lặp cùng class trong 1 ảnh.
     - **Duplicate samples & Split Leakage:**
       - Tính MD5 toàn bộ ảnh để phát hiện ảnh trùng nội bộ trong split và **trùng chéo giữa `train`/`valid`/`test`**.
       - Parse tên file → `(league, season, match_id, frame_idx, is_replay)` để kiểm tra **rò rỉ theo trận (`match_id`)** giữa 3 split và đối chiếu với 290/55/55 trận của paper gốc `2311.06892v1.pdf`.
   - Xuất `modeling/data/interim/cleaning_log.csv`, `problems.json`, và `exclude_list.txt` (chỉ tạo nếu có mẫu lỗi cần loại, không sửa `raw/`).
2. **`modeling/src/data/eda.py` (Layer 6.3 — Exploratory Data Analysis):**
   - Thống kê theo split: số ảnh, số trận, phân bố giải đấu (`league`), mùa giải (`season`), tỉ lệ frame `live` vs `replay`, phân bố độ phân giải (`W × H`) thực tế sau H250 filter (đối chiếu Fig. 4 của paper).
   - **Class imbalance:** số lượng box `ball` vs `person`, % ảnh có `0 / 1 / >=2` ball, phân bố số `person` mỗi ảnh.
   - **Box geometry & scale (đầu vào trực tiếp cho Model Selection Layer 7.1):**
     - Phân vị (`min, p1, p5, p10, p25, median, p75, p90, p95, p99, max`) của `w_px`, `h_px`, `sqrt(area_px)`, `aspect_ratio`, và giá trị chuẩn hóa (`w_norm, h_norm`) riêng cho `ball` và `person`.
     - Tách riêng thống kê theo nhóm độ phân giải (`1280x720`, `1920x1080`, và `<720p`) để đánh giá tác động của ngưỡng lọc cứng `H <= 250 px` (Section IV của paper).
     - **Mô phỏng Letterbox Resize (`imgsz = 640, 960, 1280`):** tính kích thước `ball` (pixel) sau resize giữ tỉ lệ khung hình và % `ball` nhỏ hơn `< 4 px`, `< 8 px` (stride P3), `< 12 px`, `< 16 px`.
   - **Spatial distribution & Occlusion:**
     - Phân bố `(x_center, y_center)` của `ball` và `person`.
     - Tỉ lệ `ball` chồng lấn / nằm trong bbox `person` (`IoA > 0`, `IoA >= 0.5`).
   - **Outliers:** phát hiện `person > 250 px` (nếu lọt), `ball < 5 px` hoặc quá lớn bất thường, aspect ratio cực đoan, ảnh có số box bất thường.
   - Xuất `modeling/experiments/eda/summary.json`, `match_splits.csv`, `box_stats.csv`, và **`image_tags.csv`**.
3. **`modeling/src/data/visualize.py`:**
   - Xuất 6 biểu đồ phân tích tại `modeling/experiments/eda/plots/`:
     1. `01_split_resolution_league.png`
     2. `02_class_balance_counts.png`
     3. `03_box_size_by_resolution.png`
     4. `04_ball_scale_after_resize.png`
     5. `05_spatial_heatmaps.png`
     6. `06_occlusion_and_outliers.png`
   - Xuất **40 ảnh mẫu kiểm nhãn trực quan** tại `modeling/experiments/eda/samples/` (vẽ bbox `person` + `ball` rõ màu, kèm ô **inset phóng to 4× vùng `ball`** ở góc ảnh) + `samples_index.csv`.

### Step 4: Xây dựng CLI Entrypoint & Chạy Testing (Smoke Test → Normal Test)
- Tạo `modeling/scripts/run_eda.py` hỗ trợ `--config`, `--root`, `--data-root`, `--limit` (smoke test), `--skip-md5` (tùy chọn debug; mặc định bật full MD5), hiển thị progress bar (`tqdm`).
- Tạo unit tests:
  - `modeling/tests/test_paths.py` (verify `MODELING_ROOT` & `DATA_ROOT` resolution khi chạy từ bất kỳ `cwd` nào, CLI override, env override, mô phỏng cấu trúc Drive/Colab).
  - `modeling/tests/test_data_audit.py` (verify phát hiện ảnh lỗi, missing/empty/bad box, MD5 duplicate, match leakage, regex parse tên file, hàm tính letterbox scale).
- **Smoke Test:** chạy `pytest modeling/tests/` + chạy `python modeling/scripts/run_eda.py --limit 50` (từ cả repo root lẫn `modeling/` để verify `root_path` không phụ thuộc `cwd`).
- **Normal Test:** chạy `python modeling/scripts/run_eda.py` trên **toàn bộ 19,786 ảnh** thật tại local; đối chiếu tổng số ảnh/box/trận và mở kiểm tra trực quan biểu đồ + ảnh mẫu.

### Step 5: Cập nhật báo cáo EDA thật vào `modeling/docs/REPORT.md`
- Bổ sung heading `# 6. Data Engineering Layer` cùng sơ đồ Mermaid tổng thể Layer 6 (6.1 → 6.2 → 6.3 → 6.4).
- Điền toàn bộ số liệu thực tế từ `cleaning_log.csv` và `summary.json` vào Mục 6.1, 6.2, 6.3 của `modeling/docs/REPORT.md` (cả *Nội dung báo cáo* và *Nội dung kỹ thuật* với đúng đường dẫn trong `modeling/`).
- Tóm tắt **Phát hiện EDA chính → Hàm ý kỹ thuật cho Layer 6.4 (Preprocessing/Augmentation) và Layer 7.1 (Model Selection trên Colab)** dựa trên số liệu thật (chưa chốt model).

### Step 6: Logging & Knowledge Extraction
- Ghi log thực thi & bằng chứng test vào `.agents/logs/0001_modeling_eda.md` theo `LOGGING.md`.
- Trích xuất tri thức tái sử dụng được kiểm chứng (nếu có) vào `.agents/knowledge_extraction/` theo `KNOWLEDGE_EXTRACTION.md`.

---

## Risks

| Rủi ro | Tác động | Cách xử lý |
| :--- | :--- | :--- |
| Lệch `root_path` khi chạy giữa Windows local và Google Colab/Drive | Script không tìm thấy dataset/config hoặc ghi output sai chỗ | Tách tập trung toàn bộ path logic vào `modeling/src/utils/paths.py`, dùng relative POSIX path trong YAML, viết unit test chạy từ nhiều `cwd` khác nhau |
| Bottleneck I/O trên Google Drive khi train Colab sau này | Đọc 19,786 ảnh lẻ từ Drive FUSE làm GPU chờ dữ liệu | Thiết kế sẵn cơ chế tách `DATA_ROOT` khỏi `MODELING_ROOT` trong `paths.py` ngay từ bước này |
| Quét decode + tính MD5 19,786 ảnh (~2.5 GB) trên Windows tốn thời gian | Script chạy lâu nếu xử lý đơn luồng thiếu tối ưu | Dùng `ThreadPoolExecutor` + `tqdm`, tách bước đọc header/verify ảnh gọn nhẹ |
| Regex parse tên file bỏ sót biến thể tên trận trong SoccerNet-v3 | Đếm sai số trận hoặc bỏ sót leakage | Ghi mọi tên file không khớp vào `problems.json` và kiểm tra 100% file được parse trong Normal Test |
| Phát hiện trùng lặp / lỗi nhãn trên `valid` hoặc `test` | Tự ý xóa sẽ làm sai lệch mốc so sánh với paper `2311.06892v1.pdf` | Không sửa `data/raw/`; chỉ báo cáo chi tiết trong `problems.json` để Kỹ sư quyết định ở Layer 6.4 |

---

## Validation

Tuân thủ 2 tầng kiểm thử trong `TESTING.md`:

1. **Smoke Test (chạy trước):**
   - `pytest modeling/tests/` pass 100% (`test_paths.py` + `test_data_audit.py`).
   - `python modeling/scripts/run_eda.py --limit 50` pass khi gọi từ cả repo root và từ bên trong `modeling/`, tạo đủ toàn bộ output với schema hợp lệ.
2. **Normal Test (sau khi Smoke Test pass):**
   - `python modeling/scripts/run_eda.py` chạy trọn vẹn trên toàn bộ **19,786 ảnh** (`14,368` train / `2,726` valid / `2,692` test).
   - Xác minh tổng số ảnh đọc được khớp `19,786`, 100% tên file parse được `match_id` (hoặc có danh sách ngoại lệ rõ ràng), không phát sinh file lạ trong `modeling/data/raw/` (ngoài `SOURCE.md`).
   - Kiểm tra trực quan 6 biểu đồ và các ảnh mẫu trong `modeling/experiments/eda/samples/`.
3. **Acceptance Criteria:**
   - Không có bất kỳ file nào trong `.agents/rules/` bị chỉnh sửa.
   - `paths.py` hoạt động độc lập với `cwd` và hỗ trợ chuyển đổi mượt giữa Windows local và Google Colab/Drive.
   - Có đầy đủ bằng chứng định lượng về chất lượng dữ liệu, leakage theo trận, class imbalance, kích thước `ball` (gốc & sau resize `640/960/1280`) và 40 ảnh mẫu kiểm nhãn.
   - `modeling/docs/REPORT.md` đồng bộ nguồn Zenodo và cập nhật đầy đủ số liệu thật cho mục 6.1–6.3.

---

## Deliverables

- **Code (`modeling/src/` & `modeling/scripts/`):**
  - `modeling/src/utils/paths.py`
  - `modeling/src/data/{audit.py, eda.py, visualize.py}`
  - `modeling/scripts/run_eda.py`
- **Config & Tests:**
  - `modeling/configs/eda.yaml`
  - `modeling/tests/{test_paths.py, test_data_audit.py}`
- **Data Artifacts & Visuals:**
  - `modeling/data/raw/SoccerNet_v3_H250/SOURCE.md`
  - `modeling/data/interim/{cleaning_log.csv, problems.json}` *(và `exclude_list.txt` nếu có)*
  - `modeling/experiments/eda/{summary.json, match_splits.csv, image_tags.csv, box_stats.csv}`
  - `modeling/experiments/eda/plots/01..06_*.png`
  - `modeling/experiments/eda/samples/` (40 ảnh có bbox + crop phóng to `ball` + `samples_index.csv`)
- **Documentation & Logs:**
  - `modeling/README.md`
  - Cập nhật `modeling/docs/REPORT.md` (đồng bộ nguồn Zenodo + kết quả thật 6.1–6.3)
  - `.agents/logs/0001_modeling_eda.md` *(và `.agents/knowledge_extraction/` nếu có tri thức kiểm chứng)*

---

## Estimated Impact

- **File/thư mục sẽ tạo mới hoặc cập nhật:**
  - `.gitignore` *(chỉ bổ sung thêm dòng cho artifact EDA nặng theo Assumption 1 nếu được duyệt)*
  - `modeling/README.md`
  - `modeling/docs/REPORT.md`
  - `modeling/data/raw/SoccerNet_v3_H250/SOURCE.md`
  - `modeling/configs/eda.yaml`
  - `modeling/src/utils/{__init__.py, paths.py}`
  - `modeling/src/data/{__init__.py, audit.py, eda.py, visualize.py}`
  - `modeling/scripts/run_eda.py`
  - `modeling/tests/{test_paths.py, test_data_audit.py}`
  - Outputs tại `modeling/data/interim/` và `modeling/experiments/eda/`
  - `.agents/logs/0001_modeling_eda.md`
- **File/thư mục KHÔNG đụng tới (Tuyệt đối):**
  - **Toàn bộ `.agents/rules/*` (nghiêm cấm chỉnh sửa)**
  - Toàn bộ ảnh/nhãn trong `modeling/data/raw/SoccerNet_v3_H250/{train,valid,test}/` (chỉ đọc)
  - `modeling/docs/2311.06892v1.pdf`
  - `backend/`, `frontend/`, `README.md` ở root
  - `.agents/tasks/0001_modeling/TASK.md` *(trừ khi Kỹ sư yêu cầu đồng bộ)*

---

## Approval Gate & Execution Progress

- **Approval:** Kỹ sư đã duyệt và chốt các Assumptions (giữ `summary.json`, `match_splits.csv`, `image_tags.csv`, `plots/*.png` trên Git; ignore `box_stats.csv` + `samples/`; xác nhận regex + log; cấm sửa `.agents/rules/*` và giữ nguyên `TASK.md`).
- **Execution Progress (theo `EXECUTION.md`):**
  - `✓` Step 1: Chuẩn hóa cấu trúc `modeling/`, cập nhật `.gitignore`, tạo `modeling/README.md` & `SOURCE.md`, đồng bộ nguồn Zenodo trong `REPORT.md`.
  - `✓` Step 2: Cài đặt `modeling/src/utils/paths.py` (`MODELING_ROOT` / `DATA_ROOT`) và `modeling/configs/eda.yaml`.
  - `✓` Step 3: Cài đặt `modeling/src/data/{audit.py, eda.py, visualize.py}` (đã qua Self Audit & tối ưu vectorized filter).
  - `✓` Step 4: Cài đặt `modeling/scripts/run_eda.py` + `modeling/tests/{test_paths.py, test_data_audit.py}`; Smoke Test pass (10/10 pytest + CLI từ cả repo root và `modeling/`); Normal Test pass trọn vẹn trên `19,786` ảnh / `289,690` boxes.
  - `✓` Step 5: Cập nhật sơ đồ Layer 6, số liệu thật 6.1–6.3 và hàm ý kỹ thuật cho 6.4 & 7.1 vào `modeling/docs/REPORT.md`.
  - `✓` Step 6: Ghi log tại `.agents/logs/0001_modeling_eda.md` và trích xuất tri thức tại `.agents/knowledge_extraction/0001_soccernet_h250_data_characteristics.md`.
