# Train Label Audit Report (`conf > 0.60`)

- **Checkpoint:** `epoch50.pt` (`imgsz=1280`)
- **Train images scanned:** `14,358`
- **Read-only safety:** `100%` read-only — **không chỉnh sửa** bất kỳ file nào trong `modeling/data/raw/` hoặc `modeling/data/processed/` (bảo vệ HardLink).

## 1. Ball Contradictions (`conf > 0.60`)

| Category | Count | Meaning |
| --- | ---: | --- |
| `missing_gt_on_0ball` | 26 | Ảnh gắn nhãn `0-ball`, nhưng model dự đoán có bóng với `conf > 0.60` (ứng viên mạnh nhất cho **nhãn thiếu bóng**) |
| `extra_or_far_fp` | 5 | Ảnh đã có GT bóng ở vị trí khác, nhưng model dự đoán bóng `conf > 0.60` cách GT `> 15 px` (`IoU < 0.10`) |
| `box_shift_low_iou` | 45 | Tâm gần GT (`<= 15 px`) nhưng `IoU < 0.30` (ứng viên **box GT bị lệch / sai kích thước**) |
| **Tổng ball contradictions** | **76** | Trên **76** ảnh train riêng biệt |

- **Theo loại khung hình:** {"": 76}
- **Theo độ phân giải:** {"1280x720": 57, "1920x1080": 18, "1366x768": 1}

## 2. Secondary Signals

- **GT balls với zero model support (`max_conf_r15 < 0.05`):** `1,016` box (xem `train_ball_zero_response_gt.csv` — gồm bóng bị che khuất hoàn toàn hoặc nhãn GT bị đặt nhầm chỗ).
- **Person contradictions (`conf > 0.60`, `IoU < 0.10` với mọi GT person):** `586` box trên `531` ảnh (xem `train_person_contradictions_conf06.csv` — thường là trọng tài/HLV/khán giả sát đường biên chưa gán nhãn).

## 3. Artifacts để duyệt trực quan

- [train_ball_contradictions_conf06.csv](train_ball_contradictions_conf06.csv)
- [train_ball_zero_response_gt.csv](train_ball_zero_response_gt.csv)
- [train_person_contradictions_conf06.csv](train_person_contradictions_conf06.csv)
- [gallery_index.html](gallery_index.html) (76 ảnh có khung GT xanh + Pred đỏ + 4x zoom crop)
