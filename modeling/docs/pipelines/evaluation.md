# Evaluation Report — Baseline E0 (`yolo26n.pt` COCO Zero-Shot @ 640)

- **Run:** `e0_yolo26n_coco_640` (`modeling/configs/eval_e0_baseline.yaml`)
- **Split đánh giá:** `valid` (**`2,726` ảnh** | `2,205` GT `ball` trên `2,202` ảnh | `36,834` GT `person` trên `2,711` ảnh | **`524` ảnh `0-ball` âm tính**)
- **Checkpoint:** `modeling/models/pretrained/yolo26n.pt` (COCO pretrained, chưa fine-tune)
- **Ánh xạ class COCO → Dataset:** `32 (sports ball) → 0 (ball)`, `0 (person) → 1 (person)` (lọc bỏ 78 class COCO còn lại)
- **Thiết lập suy luận:** `imgsz=640`, `batch=1`, FP16 (`quantize=16`), `agnostic_nms=False`, `max_det=300`, `conf_infer=0.01`
- **Phần cứng & phiên bản:** RTX 4060 Laptop GPU (8 GB VRAM), PyTorch `2.15.0+cu132`, Ultralytics `8.4.215`
- **Artifacts gốc:** `modeling/experiments/runs/e0_yolo26n_coco_640/val_eval/{metrics_summary.json, ball_conf_sweep.csv, slice_metrics.csv, error_gallery/}`

---

## 1. Kết quả tổng thể & Theo từng class

| Class | GT Boxes | AP@0.5 (COCO 101-pt) | AP11 (IoU>0.5, Paper Table I) | AP@0.5:0.95 (COCO) | Operating `conf` | IoU@0.5 Precision | IoU@0.5 Recall | IoU@0.5 F1 | TP / FP / FN |
| :--- |---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ball` (0)** | 2,205 | **0.1843** | **0.2159** | **0.0816** | `0.20` | 0.4313 | 0.2064 | 0.2791 | 455 / 600 / 1,750 |
| **`person` (1)** | 36,834 | **0.8607** | **0.8373** | **0.5644** | `0.25` | 0.9346 | 0.7769 | 0.8485 | 28,615 / 2,002 / 8,219 |
| **Overall Mean** | 39,039 | **0.5225** | 0.5266 | **0.3230** | — | — | — | — | — |

- **Độ trễ suy luận (`batch=1`, FP16, RTX 4060 Laptop):**
  - Inference GPU trung bình: **`13.81 ms/ảnh`**
  - Tổng end-to-end (đọc ảnh + tiền xử lý + inference + hậu xử lý): **`22.66 ms/ảnh`** (`p95 = 26.50 ms`, ~44 FPS end-to-end).
- **Nhận xét cốt lõi:**
  - `person` đạt mức nền rất cao ngay ở zero-shot (`AP@0.5 = 0.8607`, `AP@0.5:0.95 = 0.5644`, `Precision = 0.9346`).
  - `ball` rất thấp (`AP@0.5 = 0.1843`, `AP@0.5:0.95 = 0.0816`), nhưng vẫn cao hơn mốc YOLOv8n COCO zero-shot trong paper Moutselos & Maglogiannis (2023) trên tập Test (`Ball AP11 = 0.1333`, `Ball COCO mAP = 0.0370`, `Recall r=5px = 0.118`; lưu ý khác split `valid` vs `test` và khác họ model YOLO26n vs YOLOv8n nên chỉ mang tính định hướng).
  - **Chỉ số `Overall mAP@0.5 = 0.5225` gây hiểu nhầm nghiêm trọng nếu nhìn đơn lẻ:** điểm `person` (`0.8607`) che khuất sự yếu kém của `ball` (`0.1843`). Mọi quyết định tối ưu ở E1–E5 bắt buộc tách riêng metric của `ball`.

---

## 2. Quét ngưỡng Confidence riêng cho `ball` (Center-Distance `r = 5 px` & Ảnh âm `0-ball`)

Đánh giá trên toàn bộ `2,726` ảnh `valid` (trong đó có `524` ảnh không có bóng, `2,205` bóng GT). Điểm vận hành tối ưu theo F1 tâm `r=5px` trên Validation là **`conf_ball* = 0.20`** (tách biệt với `conf_person = 0.25`).

| `conf_ball` | Center `r=5px` TP | FP | FN | Precision (`r=5px`) | Recall (`r=5px`) | **F1 (`r=5px`)** | Recall (`r=10px`) | 0-Ball FP (`N=524`) | **0-Ball FP/img** | % Ảnh 0-ball sạch | % Frame dự đoán đúng ball |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.05` | 730 | 2,368 | 1,475 | 0.2356 | 0.3311 | 0.2753 | 0.3551 | 433 | 0.8263 | 45.42% | 20.32% |
| `0.10` | 624 | 1,293 | 1,581 | 0.3255 | 0.2830 | 0.3028 | 0.3020 | 230 | 0.4389 | 66.60% | 26.67% |
| `0.15` | 555 | 825 | 1,650 | 0.4022 | 0.2517 | 0.3096 | 0.2667 | 143 | 0.2729 | 77.48% | 29.53% |
| **`0.20` ★** | **509** | **546** | **1,696** | **0.4825** | **0.2308** | **0.3123** | **0.2408** | **101** | **0.1927** | **83.21%** | **30.89%** |
| `0.25` | 469 | 379 | 1,736 | 0.5531 | 0.2127 | 0.3072 | 0.2204 | 66 | 0.1260 | 88.36% | 31.58% |
| `0.30` | 418 | 285 | 1,787 | 0.5946 | 0.1896 | 0.2875 | 0.1964 | 50 | 0.0954 | 90.84% | 30.96% |
| `0.40` | 343 | 139 | 1,862 | 0.7116 | 0.1556 | 0.2553 | 0.1619 | 24 | 0.0458 | 95.42% | 30.01% |
| `0.50` | 266 | 67 | 1,939 | 0.7988 | 0.1206 | 0.2096 | 0.1256 | 12 | 0.0229 | 97.71% | 28.39% |
| `0.60` | 188 | 36 | 2,017 | 0.8393 | 0.0853 | 0.1548 | 0.0889 | 5 | 0.0095 | 99.05% | 25.86% |

- **Ghi chú kỹ thuật quan trọng về `r=5px` vs `IoU@0.5`:**
  - Ở bóng nhỏ trên cảnh quay xa (`live`, 75%+ dataset), `r=5px` rộng lượng hơn `IoU@0.5` (lệch 3–4 px ở bóng 10 px đã mất IoU nhưng vẫn trúng tâm → tổng thể `Center r=5px Recall = 23.08% > IoU@0.5 Recall = 20.64%`).
  - Ngược lại, ở cảnh replay siêu cận (bóng lớn `120–200 px`), lệch tâm 6–8 px vẫn có `IoU > 0.70` nhưng bị `r=5px` đánh trượt (`r=10px` thu hồi thêm +22 ca trên toàn tập valid). Do đó luôn báo cáo **song song** cả `AP@0.5 / AP@0.5:0.95` lẫn `Center r=5px / r=10px`.

---

## 3. Phân tích lỗi theo Lát cắt (`slice_metrics.csv` tại `conf_ball = 0.20`, `r = 5 px`)

Kết nối trực tiếp với `modeling/experiments/eda/image_tags.csv`. Mọi lát cắt ghi rõ số ảnh `N` và số bóng GT; các lát cắt có `N < 20` được gắn cờ `reliable_n = False` và **không dùng để kết luận**.

### 3.1 Theo mức độ chồng lấn `ball`–`person` (Yếu tố gây sụt giảm mạnh nhất)

| Lát cắt (`overlap_slice`) | Ảnh (`N`) | GT Balls | Tin cậy | Ball AP@0.5 | Ball AP@0.5:0.95 | Center `r=5px` Recall | Center `r=5px` Precision | Ball FP/img |
| :--- |---:|---:|:---:|---:|---:|---:|---:|---:|
| `isolated_ball` (`IoA = 0`) | 1,117 | 1,118 | ✅ | **0.3571** | **0.1566** | **0.4016** | **0.6470** | 0.2193 |
| `touching_light_person` (`0 < IoA < 0.5`) | 366 | 367 | ✅ | 0.0748 | 0.0340 | 0.1008 | 0.3364 | 0.1995 |
| **`heavy_or_inside_person` (`IoA >= 0.5`)** | **719** | **720** | ✅ | **0.0219** | **0.0128** | **0.0319** | **0.1533** | 0.1766 |
| `no_ball` (mẫu âm) | 524 | 0 | ✅ | — | — | — | — | **0.1927** (101 FP) |

> **Phát hiện số 1:** Khi bóng chạm hoặc lọt vào trong box người (`IoA >= 0.5`, chiếm tới **32.7%** toàn bộ quả bóng trên tập `valid`), zero-shot COCO bỏ sót tới **697 / 720 quả bóng (`Recall = 3.19%`)**, giảm **12.6 lần** so với bóng cô lập (`40.16%`). Đây là bằng chứng trực tiếp cho thấy cần domain fine-tuning (`E1/E2`) để mạng học nhận diện bóng dưới chân cầu thủ và bắt buộc giữ `agnostic_nms: False`.

### 3.2 Theo kích thước quả bóng (`ball_size_bin`), độ phân giải & loại frame

| Trục lát cắt | Giá trị lát cắt | Ảnh (`N`) | GT Balls | Tin cậy | Ball AP@0.5 | Ball AP@0.5:0.95 | Center `r=5px` Recall | Center `r=5px` Precision | Ball FP/img |
| :--- | :--- |---:|---:|:---:|---:|---:|---:|---:|---:|
| **`ball_size_bin`** | `large` (`>= 32 px`) | 196 | 197 | ✅ | **0.2583** | **0.1381** | **0.2944** | 0.4462 | 0.3673 |
| | `medium` (`16–32 px`) | 589 | 589 | ✅ | 0.1698 | 0.0811 | 0.2530 | 0.4950 | 0.2581 |
| | `small` (`10–16 px`) | 999 | 1,001 | ✅ | 0.2104 | 0.0916 | 0.2188 | 0.5718 | 0.1642 |
| | `tiny` (`< 10 px`) | 418 | 418 | ✅ | 0.1838 | 0.0698 | **0.1986** | 0.5929 | 0.1364 |
| **`frame_type`** | `live` (góc rộng) | 1,699 | 1,358 | ✅ | **0.1417** | **0.0580** | **0.1922** | 0.5039 | 0.1513 |
| | `replay` (góc gần) | 1,027 | 847 | ✅ | 0.2545 | 0.1235 | 0.2928 | 0.4618 | 0.2814 |
| **`resolution`** | `1280x720` (scale `0.50×` ở 640) | 1,876 | 1,530 | ✅ | 0.2044 | 0.0916 | 0.2425 | 0.5369 | 0.1706 |
| | **`1920x1080` (scale `0.33×` ở 640)** | **850** | **675** | ✅ | **0.1454** | **0.0638** | **0.2044** | **0.3791** | **0.2659** |
| **`position_zone`** | `center` | 2,156 | 2,158 | ✅ | 0.1911 | 0.0843 | 0.2289 | 0.5329 | 0.2008 |
| | `border` (`<= 10%` mép) | 46 | 47 | ✅ | 0.3556 | 0.1396 | 0.3192 | 0.5556 | 0.2609 |
| **`person_count_bin`** | `crowded` (`> 18` người) | 412 | 338 | ✅ | **0.1133** | **0.0467** | **0.1568** | 0.4690 | 0.1456 |
| | `normal` (`10–18` người) | 1,647 | 1,299 | ✅ | 0.1586 | 0.0675 | 0.2102 | 0.4715 | 0.1858 |
| | `sparse` (`1–9` người) | 652 | 553 | ✅ | 0.2728 | 0.1311 | 0.3128 | 0.4957 | 0.2699 |
| | `zero` (`0` người) | 15 | 15 | ⚠️ `N<20` | 0.8449 | 0.4992 | 0.6667 | 0.7143 | 0.2667 |

### 3.3 Theo giải đấu (`league` — kiểm tra độ ổn định theo sân / chất lượng phát sóng)

| Giải đấu (`league`) | Ảnh (`N`) | GT Balls | Ball AP@0.5 | Center `r=5px` Recall | Center `r=5px` Precision | Ball FP/img |
| :--- |---:|---:|---:|---:|---:|---:|
| `spain_laliga` | 676 | 520 | 0.2189 | 0.2442 | 0.4980 | 0.1893 |
| `italy_serie-a` | 463 | 373 | 0.2033 | 0.2627 | 0.5000 | 0.2117 |
| `england_epl` | 473 | 383 | 0.1842 | 0.2167 | 0.5608 | 0.1374 |
| `france_ligue-1` | 321 | 276 | 0.1786 | 0.2210 | 0.4040 | 0.2804 |
| `germany_bundesliga` | 266 | 226 | 0.1746 | 0.1947 | 0.4536 | 0.1992 |
| `europe_uefa-champions-league` | 527 | 427 | 0.1527 | 0.2248 | 0.4615 | 0.2125 |

---

## 4. Phân tích trực quan Error Gallery & Hành động cho Vòng Fine-Tuning (E1 → E5)

Kiểm tra trực quan các ảnh trong `modeling/experiments/runs/e0_yolo26n_coco_640/val_eval/error_gallery/`:
1. **Motion blur mạnh khi sút/chuyền nhanh** (vd `Villarreal2-3RealMadrid_26_3.jpg`, bóng `117×200 px` kéo vệt dọc trước cầu môn): detector COCO chỉ quen bóng tròn tĩnh nên bỏ sót hoàn toàn → Fine-tuning trên `SoccerNet_v3_H250` (E1/E2) sẽ trực tiếp học biểu diễn bóng nhòe chuyển động.
2. **Suy giảm mạnh ở `1920x1080` (`AP@0.5 = 0.1454`) và `live` (`0.1417`) ở `imgsz=640`:** xác nhận đúng dự báo EDA (59.5% bóng `< 8 px` ở `640` so với chỉ 2.5% ở `1280`) → ưu tiên so sánh trực tiếp **E1 (`640`) vs E2 (`1280`)**.
3. **Sập Recall khi bóng dính cầu thủ (`3.19%`) & khung cảnh đông người (`15.68%`):** cần theo dõi sát lát cắt `heavy_or_inside_person` ở E1 và E2; nếu E2 vẫn yếu rõ rệt ở `tiny`/`small` thì ưu tiên **E3 (`yolo26n-p2`)**, còn nếu yếu chủ yếu ở bóng dính người hoặc bị mosaic làm hỏng ngữ cảnh thì chuyển sang **E5 (`scale=0.25`, `mosaic=0.5`, `close_mosaic=20`)**.
