---
title: Plan - Data Cleaning Audit & EDA (SoccerNet_v3_H250)
doc_type: Plan
author: Antigravity
ai_assisted: true
ai_agent: Antigravity
created: 2026-11-30
updated: 2026-11-30
version: 0.1.0
status: draft
---

# Plan

## Objective

Thực hiện trọn vẹn **Layer 6.1 (Provenance), 6.2 (Data Cleaning Audit) và 6.3 (Exploratory Data Analysis)** trên toàn bộ dataset gốc `SoccerNet_v3_H250` tại local (`modeling/data/raw/SoccerNet_v3_H250`), từ đó tạo bằng chứng định lượng và trực quan thực tế làm cơ sở cho **Layer 6.4 (Data Preprocessing)** và **Layer 7.1 (Model Selection)** — chưa chốt kiến trúc model trước khi có số liệu EDA thật.

Tham chiếu task chỉ hướng: [`.agents/tasks/0001_modeling/TASK.md`](TASK.md) và [`modeling/docs/REPORT.md`](../../../modeling/docs/REPORT.md).

---

## Understanding

### Các quyết định đã được Kỹ sư xác nhận

1. **Nguồn dữ liệu chính thức:** Dùng bản gốc **`SoccerNet_v3_H250`** của Moutselos & Maglogiannis (2023) ([GitHub](https://github.com/kmouts/SoccerNet_v3_H250) / [Zenodo DOI 10.5281/zenodo.7808511](https://zenodo.org/records/7808511), CC BY 4.0) đã giải nén tại `modeling/data/raw/SoccerNet_v3_H250/` (`train`: 14,368 · `valid`: 2,726 · `test`: 2,692 = 19,786 ảnh). Bỏ toàn bộ tham chiếu bản re-upload `Ultralytics Platform (chutso)`.
2. **Ranh giới cấu trúc repo:** Toàn bộ cấu trúc ML theo `PROJECT_RULE.md` (`data/`, `src/`, `scripts/`, `configs/`, `experiments/`, `models/`, `tests/`, `docs/`) **nằm gọn và tính từ thư mục `modeling/`** (không đụng tới `backend/` và `frontend/`).
3. **Phân tách môi trường chạy:**
   - **Local (Windows, Python 3.13.14):** Xử lý toàn bộ dữ liệu (Data Cleaning Audit, EDA, Preprocessing, viết code & chạy Smoke/Normal Test).
   - **Google Colab:** Chạy full training ở giai đoạn sau. Do đó ngay từ bước EDA này, mọi cấu hình đường dẫn trong `modeling/configs/` phải portable (dùng đường dẫn tương đối từ `modeling/` hoặc override qua CLI/env, không hardcode path Windows).
4. **Chưa chốt model:** EDA phải trả lời trực tiếp các câu hỏi kỹ thuật phục vụ Model Selection (đặc biệt là kích thước `ball` ở pixel gốc và sau khi letterbox về `imgsz = 640 / 960 / 1280`, đối chiếu với paper gốc `modeling/docs/2311.06892v1.pdf`).
5. **`.gitignore`:** Đã được cập nhật để loại trừ `modeling/data/raw/*` (giữ `SOURCE.md`), `modeling/data/interim/`, `modeling/data/processed/`, `modeling/experiments/runs/*/weights/`, `modeling/models/`, `*.cache`, `*.pt`, `*.pth`, `*.onnx`, `*.engine`.
6. **Thư viện hiện có trên local:** Đã xác nhận có sẵn `numpy`, `pandas`, `PIL`, `cv2`, `matplotlib`, `seaborn`, `yaml`, `tqdm` — **không cần cài thêm dependency mới**.

### Assumptions cần Kỹ sư xác nhận khi duyệt Plan

- **Assumption 1 (Vị trí output EDA & Git tracking):**
  - Cleaning logs/reports lưu tại `modeling/data/interim/` (`cleaning_log.csv`, `problems.json`, và `exclude_list.txt` nếu có mẫu lỗi).
  - Kết quả EDA lưu tại `modeling/experiments/eda/` (`summary.json`, `match_splits.csv`, `image_tags.csv`, `box_stats.csv`, `plots/*.png`, `samples/*.jpg`) theo đúng `PROJECT_RULE.md` (không tạo thêm thư mục `reports/` ngoài quy ước).
  - Để tránh làm nặng repo Git, đề xuất thêm `modeling/experiments/eda/samples/` và các file CSV hàng trăm nghìn dòng (`box_stats.csv`, `image_tags.csv`) vào `.gitignore`, chỉ giữ `summary.json`, `plots/*.png` (nhẹ) và phần báo cáo tổng hợp trong `modeling/docs/REPORT.md`. *(Báo mình nếu bạn muốn ignore toàn bộ `modeling/experiments/eda/` hoặc giữ tất cả).*
- **Assumption 2 (Cập nhật `PROJECT_RULE.md` vs `modeling/README.md`):**
  - Mình dự kiến giữ nguyên bộ rule gốc trong `.agents/rules/dl-rule/PROJECT_RULE.md` (tránh sửa template dùng chung) và ghi cây thư mục thực tế của module `modeling/` vào `modeling/README.md` + `modeling/docs/REPORT.md`. *(Báo mình nếu bạn muốn điền cây thư mục trực tiếp vào dòng 79 của `PROJECT_RULE.md`).*
- **Assumption 3 (Tên file `SoccerNet_v3_H250` & file `labels.cache`):**
  - Tên file hiện có dạng `<league>_<season>_<match>_<frame_idx>[_<replay_idx>].jpg` (vd: `england_epl_2014-2015_2015-02-21-18-00Chelsea1-1Burnley_0_0.jpg`). Script sẽ parse theo regex và ghi log rõ mọi tên file không khớp (nếu có) thay vì bỏ qua âm thầm.
  - 2 file `labels.cache` có sẵn trong `train/` và `valid/` của `data/raw/SoccerNet_v3_H250/` được giữ nguyên để đảm bảo `raw/` bất biến; script audit/EDA đọc trực tiếp từ `.jpg` và `.txt`.
- **Assumption 4 (Phạm vi chỉnh `REPORT.md`):**
  - Các mục `[Agent trích từ bài]` ở 3.1 (SoccerNet-Tracking) và 3.4 (Football-PitchVision) tạm để ngoài scope Plan này để tập trung hoàn toàn vào dữ liệu thật `SoccerNet_v3_H250`.

---

## Scope

### In Scope

- Dựng khung thư mục chuẩn bên dưới `modeling/` (`src/data/`, `scripts/`, `configs/`, `data/interim/`, `experiments/eda/{plots,samples}/`, `tests/`).
- Đồng bộ thông tin dataset gốc `SoccerNet_v3_H250` (Zenodo/GitHub) trong `modeling/docs/REPORT.md` và tạo `modeling/data/raw/SoccerNet_v3_H250/SOURCE.md`.
- Viết cấu hình `modeling/configs/eda.yaml` (config-first, portable).
- Viết module Data Cleaning Audit & EDA trong `modeling/src/data/` (`audit.py`, `eda.py`, `visualize.py`) và CLI `modeling/scripts/run_eda.py`.
- Viết và chạy Unit/Smoke Test (`modeling/tests/test_data_audit.py` + `run_eda.py --limit 50`), sau đó chạy Normal Test (full audit & EDA trên toàn bộ 19,786 ảnh `train`/`valid`/`test`).
- Xuất toàn bộ số liệu, `image_tags.csv`, biểu đồ phân tích và 40 ảnh mẫu có vẽ bbox + crop vùng bóng để kiểm tra chất lượng nhãn bằng mắt.
- Cập nhật số liệu thực tế và *Nội dung kỹ thuật* (Input/Output thực tế) vào Mục 6.1, 6.2, 6.3 của `modeling/docs/REPORT.md`, kèm nhận định định lượng làm đầu vào cho Layer 6.4 & Layer 7.1.
- Ghi log kết quả vào `.agents/logs/` và trích xuất tri thức (nếu có) vào `.agents/knowledge_extraction/`.

### Out of Scope

- Chốt model, viết code training, hay setup notebook Google Colab (thuộc Task tiếp theo sau khi Kỹ sư đọc xong báo cáo EDA thật).
- Sửa/xóa bất kỳ file nào trong `modeling/data/raw/` (giữ nguyên tính bất biến).
- Tạo dữ liệu `data/processed/` hoặc chốt pipeline augmentation/resize (Layer 6.4 sẽ chốt sau khi xem kết quả Cleaning & EDA).
- Đụng tới `backend/`, `frontend/`, hoặc `README.md` ở root.
- Trích xuất benchmark cho mục 3.1/3.4 trong `REPORT.md`.

---

## Work Breakdown

Mỗi bước thực thi độc lập và đi qua Self Audit theo `EXECUTION.md`:

### Step 1: Chuẩn hóa cấu trúc `modeling/`, tạo `SOURCE.md` & đồng bộ `REPORT.md`
- Tạo cấu trúc tối thiểu cần thiết cho giai đoạn Data Engineering bên trong `modeling/`:
  - `modeling/src/__init__.py`, `modeling/src/data/__init__.py`
  - `modeling/scripts/`, `modeling/configs/`, `modeling/tests/`
  - `modeling/data/interim/`, `modeling/experiments/eda/plots/`, `modeling/experiments/eda/samples/`
  - `modeling/README.md` (mô tả cấu trúc module `modeling/`, môi trường local vs Colab).
- Tạo `modeling/data/raw/SoccerNet_v3_H250/SOURCE.md` ghi rõ: nguồn Zenodo DOI `10.5281/zenodo.7808511`, repo `kmouts/SoccerNet_v3_H250`, giấy phép CC BY 4.0 + citation, MD5 `YOLO.zip`, số file kiểm đếm thực tế (`14,368 / 2,726 / 2,692`), ghi chú về 2 file `labels.cache` có sẵn trong gói giải nén.
- Đồng bộ phần đầu & Mục 1–2 của `modeling/docs/REPORT.md` từ bản Ultralytics (`chutso`) sang bản gốc `SoccerNet_v3_H250` (Zenodo/GitHub) và cập nhật đường dẫn tương đối trong `modeling/`.

### Step 2: Thiết kế cấu hình EDA (`modeling/configs/eda.yaml`)
- Định nghĩa toàn bộ tham số ngoài code:
  - `dataset_root`: `data/raw/SoccerNet_v3_H250` (tương đối theo `modeling/`)
  - `splits`: `[train, valid, test]`
  - `classes`: `{0: ball, 1: person}`
  - `outputs`: `interim_dir: data/interim`, `eda_dir: experiments/eda`
  - `audit`: ngưỡng kiểm tra tọa độ `[0.0, 1.0]`, ngưỡng box trùng trong cùng ảnh (`dup_box_iou: 0.95`), kiểm tra ngưỡng người `h250_max_px: 250`
  - `eda`: `target_imgsz: [640, 960, 1280]` (mô phỏng kích thước `ball` sau letterbox), `stride_thresholds_px: [4, 8, 12, 16]`, bin phân nhóm `ball_size_bin` và `person_count_bin` cho `image_tags.csv`
  - `sampling`: `seed: 42`, `num_samples: 40` (phân tầng: ball siêu nhỏ, ball trung bình, ball chồng lấn `person`, ảnh không có ball, ảnh đông người, outliers).

### Step 3: Cài đặt Core Data Audit & EDA Modules (`modeling/src/data/`)
1. **`modeling/src/data/audit.py` (Layer 6.2 — Data Cleaning Audit):**
   - Quét tất cả ảnh & nhãn trên `train`, `valid`, `test` (đọc trực tiếp `.jpg`/`.txt`, bỏ qua `.cache`).
   - Kiểm tra 5 nhóm lỗi theo `REPORT.md` mục 6.2:
     - **Corrupted images:** kiểm tra mở & đọc kích thước / decode ảnh.
     - **Missing / orphan labels:** ảnh không có `.txt` tương ứng, hoặc `.txt` không có ảnh tương ứng.
     - **Empty label files:** ảnh có `.txt` rỗng (0 đối tượng) — đếm & ghi nhận, **không** tự xóa.
     - **Incorrect labels:** sai số cột (`!= 5`), NaN/Inf, `class not in {0, 1}`, `x_c, y_c` ngoài `[0, 1]`, `w <= 0` hoặc `h <= 0`, box tràn biên (`x1 < 0`, `y1 < 0`, `x2 > 1`, `y2 > 1`), box trùng lặp cùng class trong 1 ảnh.
     - **Duplicate samples & Split Leakage:**
       - Tính MD5 toàn bộ ảnh để phát hiện ảnh trùng nội bộ trong split và **trùng chéo giữa `train`/`valid`/`test`**.
       - Parse tên file → `(league, season, match_id, frame_idx, is_replay)` để kiểm tra **rò rỉ theo trận (`match_id`)** giữa 3 split và đối chiếu với 290/55/55 trận của paper gốc.
   - Ghi ra `modeling/data/interim/cleaning_log.csv`, `problems.json`, và `exclude_list.txt` (chỉ tạo danh sách loại nếu có lỗi thực sự, tuân thủ nguyên tắc hạn chế đụng `valid`/`test`).
2. **`modeling/src/data/eda.py` (Layer 6.3 — Exploratory Data Analysis):**
   - Thống kê theo split: số ảnh, số trận, phân bố giải đấu (`league`), mùa giải (`season`), tỉ lệ frame `live` vs `replay`, phân bố độ phân giải (`W × H`) thực tế sau H250 filter (đối chiếu Fig. 4 của `2311.06892v1.pdf`).
   - **Class imbalance:** số lượng box `ball` vs `person`, % ảnh có `0 / 1 / >=2` ball, phân bố số `person` mỗi ảnh.
   - **Box geometry & scale (trọng tâm phục vụ Model Selection Layer 7.1):**
     - Thống kê phân vị (`min, p1, p5, p10, p25, median, p75, p90, p95, p99, max`) của `w_px`, `h_px`, `sqrt(area_px)`, `aspect_ratio`, và giá trị chuẩn hóa (`w_norm, h_norm`) riêng cho `ball` và `person`.
     - Tách riêng thống kê `ball` và `person` theo nhóm độ phân giải (`1280x720`, `1920x1080`, và `<720p`) để đánh giá ảnh hưởng của bộ lọc cứng `H <= 250 px` (hạn chế mà tác giả nêu ở Section IV của paper).
     - **Mô phỏng Letterbox Resize (`imgsz = 640, 960, 1280`):** tính kích thước `ball` (pixel) sau resize giữ tỉ lệ khung hình và % `ball` rơi xuống dưới `< 4 px`, `< 8 px` (1 ô feature map stride P3), `< 12 px`, `< 16 px`.
   - **Spatial distribution & Occlusion:**
     - Phân bố `(x_center, y_center)` của `ball` và `person`.
     - Tỉ lệ `ball` giao cắt / nằm gọn trong bbox `person` (IoA > 0, IoA >= 0.5) — đo mức độ che khuất/chồng lấn giữa bóng và cầu thủ.
   - **Outliers:** phát hiện `person` vượt `250 px`, `ball` quá nhỏ (`< 5 px`) hoặc bất thường lớn, aspect ratio cực đoan, ảnh có số box bất thường.
   - Xuất `modeling/experiments/eda/summary.json`, `match_splits.csv`, `box_stats.csv`, và **`image_tags.csv`** (tag sẵn từng ảnh để tái sử dụng cho Error Analysis trên Validation ở Layer 9).
3. **`modeling/src/data/visualize.py`:**
   - Tạo bộ 6 biểu đồ phân tích lưu tại `modeling/experiments/eda/plots/`:
     1. `01_split_resolution_league.png`
     2. `02_class_balance_counts.png`
     3. `03_box_size_by_resolution.png`
     4. `04_ball_scale_after_resize.png`
     5. `05_spatial_heatmaps.png`
     6. `06_occlusion_and_outliers.png`
   - Tạo **40 ảnh mẫu kiểm nhãn trực quan** tại `modeling/experiments/eda/samples/` (vẽ bbox `person` + `ball` rõ màu, kèm ô **inset phóng to 4× vùng `ball`** trên góc ảnh để nhìn rõ độ khít nhãn bóng nhỏ) cùng file mục lục `samples_index.csv`.

### Step 4: Xây dựng CLI Entrypoint & Chạy Testing (Smoke Test → Normal Test)
- Tạo `modeling/scripts/run_eda.py` hỗ trợ `--config`, `--limit` (cho smoke test), `--skip-md5` (tùy chọn debug nhanh; mặc định bật full MD5), hiển thị progress bar (`tqdm`).
- Tạo `modeling/tests/test_data_audit.py`: unit test trên mini-dataset tổng hợp (kiểm tra phát hiện ảnh hỏng, missing label, tọa độ lệch, class sai, MD5 trùng nội bộ/chéo split, match leakage, regex parse tên file, hàm tính letterbox scale).
- **Smoke Test:** chạy `pytest modeling/tests/test_data_audit.py` + chạy `python modeling/scripts/run_eda.py --limit 50` (xác minh toàn bộ luồng end-to-end, không lỗi runtime, đúng schema đầu ra).
- **Normal Test:** chạy `python modeling/scripts/run_eda.py` trên **toàn bộ 19,786 ảnh** thật tại local; xác minh tính nhất quán tổng số ảnh/box/trận và kiểm tra trực quan một số ảnh mẫu vừa xuất.

### Step 5: Cập nhật báo cáo EDA thật vào `modeling/docs/REPORT.md`
- Bổ sung heading `# 6. Data Engineering Layer` cùng sơ đồ Mermaid tổng thể Layer 6 (6.1 → 6.2 → 6.3 → 6.4).
- Điền toàn bộ số liệu thực tế từ `cleaning_log.csv` và `summary.json` vào Mục 6.1, 6.2, 6.3 của `modeling/docs/REPORT.md` (cả *Nội dung báo cáo* và *Nội dung kỹ thuật* với đúng đường dẫn file trong `modeling/`).
- Tóm tắt các **Phát hiện EDA chính → Đề xuất kỹ thuật cho Layer 6.4 (Preprocessing/Augmentation) và Layer 7.1 (Model Selection trên Colab)** dựa trên số liệu đo được (không bịa số, không tự chốt model).

### Step 6: Logging & Knowledge Extraction
- Ghi log thực thi & bằng chứng test vào `.agents/logs/0001_modeling_eda.md` theo `LOGGING.md`.
- Nếu EDA phát hiện đặc thù dữ liệu tái sử dụng lâu dài (vd: ngưỡng ball pixel theo stride, phân bố resolution, đặc thù nhãn), trích xuất vào `.agents/knowledge_extraction/` theo `KNOWLEDGE_EXTRACTION.md`.

---

## Risks

| Rủi ro | Tác động | Cách xử lý |
| :--- | :--- | :--- |
| Quét decode + tính MD5 cho 19,786 ảnh (~2.5 GB) trên đĩa Windows tốn thời gian | Script chạy chậm nếu làm thiếu tối ưu | Đọc header kích thước ảnh bằng PIL + kiểm decode tối ưu; dùng `ThreadPoolExecutor` / progress bar `tqdm`; ước lượng chạy trong vài phút |
| Regex parse tên file không bao phủ hết biến thể tên trận trong SoccerNet-v3 | Đếm sai số trận hoặc bỏ sót leakage | Ghi log mọi tên file không match regex vào `problems.json`, kiểm tra 100% file được parse thành công trong Normal Test |
| Phát hiện trùng lặp / lỗi nhãn trên `valid` hoặc `test` | Nếu tự xóa sẽ làm lệch khả năng so sánh với benchmark paper `2311.06892v1.pdf` | Tuyệt đối không sửa `data/raw/`; chỉ báo cáo chi tiết trong `problems.json` và dừng để Kỹ sư quyết định ở Layer 6.4 |
| `modeling/experiments/eda/` sinh file CSV lớn và 40 ảnh `.jpg` làm nặng Git | Repository bị phình dung lượng | Quy ước rõ trong `.gitignore` (Assumption 1) trước khi commit |
| Framework hoặc script vô tình ghi file tạm vào `data/raw/` | Vi phạm nguyên tắc raw data bất biến | Script mở `data/raw/` ở chế độ chỉ đọc (`read-only`), mọi output ghi sang `data/interim/` và `experiments/eda/` |

---

## Validation

Tuân thủ 2 tầng kiểm thử trong `TESTING.md`:

1. **Smoke Test (chạy trước):**
   - `pytest modeling/tests/test_data_audit.py` pass 100% (bao phủ các ca lỗi nhãn, ảnh hỏng, trùng MD5, match leakage, letterbox math).
   - `python modeling/scripts/run_eda.py --limit 50` chạy thành công từ đầu đến cuối, tạo đủ các file output (`cleaning_log.csv`, `problems.json`, `summary.json`, `image_tags.csv`, `box_stats.csv`, 6 biểu đồ, ảnh mẫu) với schema hợp lệ.
2. **Normal Test (sau khi Smoke Test pass):**
   - `python modeling/scripts/run_eda.py` chạy trọn vẹn trên toàn bộ **19,786 ảnh** (`14,368` train / `2,726` valid / `2,692` test).
   - Xác minh tổng số ảnh đọc được khớp `19,786`, 100% tên file parse được `match_id` (hoặc có danh sách ngoại lệ rõ ràng), không phát sinh file mới trong `modeling/data/raw/` (ngoài `SOURCE.md` đã định trước).
   - Mở kiểm tra trực quan biểu đồ và các ảnh trong `modeling/experiments/eda/samples/` để xác nhận bbox & ô phóng to `ball` hiển thị đúng tọa độ.
3. **Acceptance Criteria:**
   - Có đầy đủ bằng chứng định lượng về chất lượng dữ liệu, leakage theo trận, mất cân bằng class, kích thước `ball` (gốc & sau resize `640/960/1280`) và 40 ảnh mẫu kiểm nhãn.
   - `modeling/docs/REPORT.md` đồng bộ nguồn dữ liệu và cập nhật đầy đủ số liệu thật cho mục 6.1–6.3.
   - Sẵn sàng số liệu để sang bước chọn cấu hình Preprocessing (6.4) & Model Selection (7.1) cho Google Colab.

---

## Deliverables

- **Code (`modeling/src/data/` & `modeling/scripts/`):**
  - `modeling/src/data/audit.py`
  - `modeling/src/data/eda.py`
  - `modeling/src/data/visualize.py`
  - `modeling/scripts/run_eda.py`
- **Config & Tests:**
  - `modeling/configs/eda.yaml`
  - `modeling/tests/test_data_audit.py`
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
  - `.gitignore` *(đã cập nhật theo yêu cầu trước khi lập Plan; có thể bổ sung 2 dòng cho CSV/samples EDA theo Assumption 1)*
  - `modeling/README.md`
  - `modeling/docs/REPORT.md`
  - `modeling/data/raw/SoccerNet_v3_H250/SOURCE.md`
  - `modeling/configs/eda.yaml`
  - `modeling/src/data/{__init__.py, audit.py, eda.py, visualize.py}`
  - `modeling/scripts/run_eda.py`
  - `modeling/tests/test_data_audit.py`
  - Outputs tại `modeling/data/interim/` và `modeling/experiments/eda/`
  - `.agents/logs/0001_modeling_eda.md`
- **File/thư mục KHÔNG đụng tới:**
  - Toàn bộ ảnh/nhãn trong `modeling/data/raw/SoccerNet_v3_H250/{train,valid,test}/` (chỉ đọc)
  - `modeling/docs/2311.06892v1.pdf`
  - `backend/`, `frontend/`, `README.md` ở root
  - `.agents/rules/dl-rule/*` *(trừ khi Kỹ sư xác nhận muốn cập nhật `PROJECT_RULE.md` ở Assumption 2)*
  - `.agents/tasks/0001_modeling/TASK.md`

---

## Approval Gate (Bắt buộc)

- **STOP** — chưa tạo code, chưa sửa `REPORT.md`, chưa chạy audit/EDA trước khi Kỹ sư duyệt Plan này.
- Kỹ sư vui lòng xác nhận:
  1. Duyệt toàn bộ phạm vi & 6 bước trong Plan này (hoặc yêu cầu chỉnh sửa).
  2. Xác nhận 4 mục trong **Assumptions** (nhất là Assumption 1 về Git tracking output EDA và Assumption 2 về `PROJECT_RULE.md` vs `modeling/README.md`).
