---
title: Verified Data Characteristics & Portability Patterns for SoccerNet_v3_H250
doc_type: Knowledge Extraction
author: Antigravity
ai_assisted: true
ai_agent: Antigravity
created: 2026-11-30
updated: 2026-11-30
version: 0.1.0
status: approved
---

# Knowledge Extraction — `0001_modeling_eda`

Các tri thức kỹ thuật dưới đây đều được kiểm chứng bằng dữ liệu đo thật trên toàn bộ `19,786` ảnh (`289,690` boxes) và unit/normal test trong [`.agents/logs/0001_modeling_eda.md`](../logs/0001_modeling_eda.md).

---

## 1. Ball Scale Collapse vs Feature-Map Stride Under Letterbox Resize

- **Category:** Data Engineering / Model Engineering
- **Description:** Trên `SoccerNet_v3_H250`, bóng có kích thước gốc median `16.76 px` (`14.89 px` trên `720p`, `20.96 px` trên `1080p`). Khi áp dụng letterbox resize về `imgsz = 640`, `59.48%` số quả bóng có `sqrt(area) < 8 px` (`66.73%` có cạnh nhỏ nhất `< 8 px`, median chỉ `7.31 px`) — tức nhỏ hơn 1 ô grid của feature map `P3` (stride `8`). Tỉ lệ `< 8 px` giảm mạnh xuống `17.08%` ở `imgsz = 960` và chỉ còn `2.47%` (`0.00% < 4 px`) ở `imgsz = 1280`.
- **Evidence:** `modeling/experiments/eda/summary.json` (`letterbox_ball_scale`), `modeling/experiments/eda/plots/04_ball_scale_after_resize.png`, khớp hoàn toàn với bước nhảy Ball COCO mAP (`0.1207 → 0.2362`) trong paper `modeling/docs/2311.06892v1.pdf`.
- **Recommendation:** Không đánh giá chất lượng cuối cùng của model detection bóng đá ở `imgsz = 640` với chỉ head P3/P4/P5. Ở Layer 7.1, dùng `640` chỉ làm mốc baseline nhanh/đối chiếu paper, còn thí nghiệm cải tiến phải ưu tiên `imgsz >= 960–1280`, kiến trúc có head độ phân giải cao `P2` (stride `4`), hoặc tiling/SAHI.

---

## 2. High Ball–Person Bounding Box Overlap Requires Class-Aware NMS & Careful Augmentation

- **Category:** Data Engineering / Model Engineering
- **Description:** `47.32%` (`7,335 / 15,502`) box `ball` chạm/giao cắt với ít nhất một box `person` (`IoA > 0`), `31.30%` bị chồng lấn nặng (`IoA >= 0.5`), và `15.93%` (`2,470`) nằm gần như hoàn toàn bên trong box `person` (`IoA >= 0.95`, bóng ở chân/thân cầu thủ).
- **Evidence:** `modeling/experiments/eda/summary.json` (`ball_person_occlusion`), `modeling/experiments/eda/plots/06_occlusion_and_outliers.png`, và kiểm tra trực quan mẫu `12_ball_overlap_person_...`.
- **Recommendation:**
  - Luôn dùng **class-aware NMS** (tuyệt đối không bật `agnostic_nms=True`) để box `person` không triệt tiêu box `ball` nằm bên trong.
  - Khi thiết kế augmentation ở Layer 6.4, thận trọng với Random Erasing / CutOut diện tích lớn và scale-down mạnh vì dễ che/xóa mất bóng vốn đã nhỏ và bị cầu thủ che khuất một phần.

---

## 3. Live-vs-Replay Exact MD5 Duplicates in `SoccerNet_v3_H250`

- **Category:** Data Engineering
- **Description:** Trong bản gốc Zenodo `SoccerNet_v3_H250` (`14,368 / 2,726 / 2,692`), có `0` trận rò rỉ chéo split và `0` ảnh trùng MD5 chéo split, nhưng tồn tại đúng `10` cặp ảnh trùng MD5 nội bộ trong `train` và `1` cặp trong `valid` (toàn bộ đều là cặp live frame `<idx>.jpg` và replay frame `<idx>_0.jpg`/`_1.jpg` giống hệt từng byte). Đây cũng là nguyên nhân chính xác khiến bản re-upload trên Ultralytics Platform (`14,358 / 2,725 / 2,692`) ít hơn đúng `10` train và `1` valid.
- **Evidence:** `modeling/data/interim/problems.json` (`within_split_md5_duplicates`, `cross_split_match_leakage`), `modeling/data/interim/cleaning_log.csv`.
- **Recommendation:** Loại `10` bản sao dư trong `train` bằng file list `exclude_list.txt` ở Layer 6.4 (không sửa `data/raw/`), đồng thời giữ nguyên `valid` (`2,726`) và `test` (`2,692`) để bảo đảm so sánh công bằng 1-1 với benchmark gốc.

---

## 4. Portable `MODELING_ROOT` & `DATA_ROOT` Separation for Windows Local ↔ Colab/Drive

- **Category:** Project Convention / Performance
- **Description:** Khi xử lý data trên Windows local nhưng huấn luyện trên Google Colab (clone repo vào Google Drive), việc viết đường dẫn tương đối POSIX trong YAML kết hợp resolver tập trung (`modeling/src/utils/paths.py`) giúp mọi script/test chạy độc lập với `cwd` và hệ điều hành. Tách riêng `DATA_ROOT` khỏi `MODELING_ROOT` cho phép trên Colab đọc dataset từ SSD cục bộ (`/content/data`) để tránh nghẽn I/O Google Drive FUSE, trong khi vẫn lưu toàn bộ runs/checkpoints về Google Drive (`MODELING_ROOT`).
- **Evidence:** `modeling/tests/test_paths.py` (5/5 passed) và Smoke Test chạy thành công từ cả repo root lẫn `modeling/`.
- **Recommendation:** Mọi script mới ở Layer 6.4, 7, 8 (`prepare_data.py`, `train.py`, `evaluate.py`, `infer.py`) đều phải dùng `build_project_paths()` từ `modeling/src/utils/paths.py` thay vì tự ghép `Path` hay phụ thuộc `os.getcwd()`.

---

## 5. Hidden Loopholes of the Fixed `H <= 250 px` Filter in `SoccerNet_v3_H250`

- **Category:** Data Engineering
- **Description:** Mặc dù bộ lọc `max_person_height_px <= 250` thỏa mãn trên mọi ảnh có `person` (`max = 249.98 px` trên train, `249.74` trên valid, `249.15` trên test), kiểm tra trực quan xác nhận 2 nhóm ảnh **cận cảnh replay** vẫn lọt qua bộ lọc này:
  1. **`101` ảnh `0 person` (`0.51%`):** `97/101` là replay và `96/101` có bóng cỡ `large` (tới `230×216 px` cận cảnh bóng sau lưới) lọt qua do tập box `person` rỗng.
  2. **`622` box `person` có `w/h >= 2.5`:** các ca lớn nhất (`953×216 px` ở `valid`, `871×186 px` ở `train`) không phải lỗi nhãn mà là **cảnh replay cực cận của cầu thủ nằm sấp / thủ môn bay người ngang** — lọt qua vì lọc chỉ kiểm tra chiều cao `h <= 250` mà không kiểm tra chiều rộng `w`.
- **Evidence:** Kiểm tra trực tiếp trên `image_tags.csv`, `box_stats.csv` và kiểm tra trực quan 6 ảnh thực tế (`Elche0-2RealMadrid_12_0`, `BayernMunich5-1Arsenal_5_1`, `Chelsea5-1NewcastleUtd_1_1`, `ManchesterUnited2-0WestBrom_11`).
- **Recommendation:** Không vội xóa các mẫu này khỏi `valid`/`test` để giữ tương thích benchmark gốc, nhưng nên tách riêng slice `is_replay` và `has_outlier` khi đánh giá Validation để kết quả trên cảnh replay cận cảnh không làm sai lệch đánh giá trên cảnh Live long-shot thực tế.
