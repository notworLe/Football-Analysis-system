# Evaluation Report — E0 vs E1 vs E2 (Validation & Final Held-Out Test)

> **Nguyên tắc chống Test Set Leakage (`MODEL_PIPELINE.md` Layer 8):**
> - Toàn bộ quá trình so sánh mô hình (**E0 → E1 → E2**), chọn checkpoint (`best_ball.pt` vs `best.pt`), quét ngưỡng `conf_ball*` và phân tích lỗi 7 lát cắt + Error Gallery đều thực hiện **100% trên tập Validation (`2,726` ảnh)**.
> - Tập **Test (`2,692` ảnh)** chỉ được chấm **đúng 1 lần cuối** trên mô hình vô địch **E2 (`best_ball.pt`, Ep 28)** sau khi chốt trên Validation, báo cáo tại **ngưỡng `conf_ball* = 0.20` khóa cứng từ Validation** (không tinh chỉnh lại sau khi xem Test).
> - Thiết lập suy luận thống nhất cho mọi run: `batch=1`, FP16 (`quantize=16`), `agnostic_nms=False`, `max_det=300`, `conf_infer=0.01`, trên **RTX 4060 Laptop GPU (8 GB VRAM)** (`PyTorch 2.15.0+cu132`, `Ultralytics 8.4.215`).

---

## Phần A — Layer 8.1: Evaluation on Validation (`2,726` ảnh)

- **Quy mô tập `valid`:** `2,726` ảnh | `2,205` GT `ball` trên `2,202` ảnh | `36,834` GT `person` trên `2,711` ảnh | **`524` ảnh `0-ball` âm tính**.
- **Artifacts gốc:**
  - E0: `modeling/experiments/runs/e0_yolo26n_coco_640/val_eval/`
  - E1: `modeling/experiments/runs/e1_yolo26n_640/val_eval/`
  - E2: `modeling/experiments/runs/e2_yolo26n_1280/val_eval/`

### 1. Tổng hợp hiệu năng theo từng class (`E0 → E1 → E2`)

| Run (Checkpoint) | `imgsz` | Class | AP@0.5 (COCO) | AP11 (Paper Table I) | AP@0.5:0.95 (COCO) | Operating `conf` | IoU@0.5 P | IoU@0.5 R | IoU@0.5 F1 | Latency `batch=1` (infer / total) |
| :--- |---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** (`yolo26n.pt` COCO) | 640 | `ball` | 0.1843 | 0.2159 | 0.0816 | `0.20` | 0.4313 | 0.2064 | 0.2791 | `13.81 / 22.66 ms` |
| | 640 | `person` | 0.8607 | 0.8373 | 0.5644 | `0.25` | 0.9346 | 0.7769 | 0.8485 | |
| | 640 | *Overall* | *0.5225* | *0.5266* | *0.3230* | — | — | — | — | |
| **E1** (`best.pt`, Ep 68/80) | 640 | `ball` | 0.4816 | 0.4903 | 0.2094 | `0.25` | 0.6963 | 0.4939 | 0.5779 | `14.16 / 22.42 ms` |
| | 640 | `person` | 0.9564 | 0.9062 | 0.7110 | `0.25` | 0.9626 | 0.9555 | 0.9591 | |
| | 640 | *Overall* | *0.7190* | *0.6982* | *0.4602* | — | — | — | — | |
| **E1** (`best_ball.pt`, Ep 63/80) | 640 | `ball` | 0.4807 | 0.4888 | 0.2085 | `0.25` | 0.6952 | 0.4943 | 0.5778 | `13.54 / 22.16 ms` |
| | 640 | `person` | 0.9565 | 0.9063 | 0.7109 | `0.25` | 0.9624 | 0.9560 | 0.9592 | |
| | 640 | *Overall* | *0.7186* | *0.6976* | *0.4597* | — | — | — | — | |
| **E2** (`best_ball.pt`, Ep 28/80) ★ | **1280** | **`ball`** | **0.6381** | **0.6148** | **0.3025** | **`0.20`** | **0.7365** | **0.6476** | **0.6892** | **`17.91 / 29.89 ms`** *(p95=51.33 ms, ~33.5 FPS)* |
| | **1280** | **`person`** | **0.9662** | **0.9065** | **0.7298** | `0.25` | **0.9655** | **0.9607** | **0.9631** | |
| | **1280** | *Overall* | ***0.8022*** | ***0.7606*** | ***0.5161*** | — | — | — | — | |

**Kết luận chọn mô hình trên Validation:** **E2 (`best_ball.pt`, Epoch 28 @ 1280)** thắng tuyệt đối trên mọi tiêu chí ưu tiên quả banh (`Ball AP@0.5 +0.4538` so với E0 và `+0.1565` so với E1; `Ball Center r=5px Recall` nhảy từ `23.08% → 57.14% → 73.97%`), đồng thời `person` đạt `AP@0.5 = 0.9662`, `AP@0.5:0.95 = 0.7298`, độ trễ vẫn đạt ~33.5 FPS end-to-end (dư chuẩn cho bài toán xử lý offline).

---

### 2. Quét ngưỡng Confidence riêng cho `ball` của E2 trên Validation (`ball_conf_sweep.csv`)

Tách riêng ngưỡng `conf_ball` khỏi `conf_person = 0.25`. Điểm đạt đỉnh F1 tâm `r = 5 px` trên Validation (với ràng buộc `0-ball FP/img <= 0.25`) là **`conf_ball* = 0.20`**, trong khi **`conf_ball = 0.25`** là điểm thay thế rất đáng chú ý nếu ưu tiên giảm báo nhầm bóng trên khung hình âm:

| `conf_ball` | Center `r=5px` TP | FP | FN | Precision (`r=5px`) | Recall (`r=5px`) | **F1 (`r=5px`)** | Recall (`r=10px`) | 0-Ball FP (`N=524`) | **0-Ball FP/img** | % Ảnh 0-ball sạch | % Frame đúng hoàn toàn |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.05` | 1,785 | 1,624 | 420 | 0.5236 | 0.8095 | 0.6359 | 0.8531 | 391 | 0.7462 | 50.76% | 48.94% |
| `0.10` | 1,714 | 745 | 491 | 0.6970 | 0.7773 | 0.7350 | 0.8181 | 207 | 0.3950 | 67.75% | 65.81% |
| `0.15` | 1,680 | 446 | 525 | 0.7902 | 0.7619 | 0.7758 | 0.8000 | 156 | 0.2977 | 73.85% | 71.50% |
| **`0.20` ★** | **1,631** | **308** | **574** | **0.8412** | **0.7397** | **0.7872** | **0.7742** | **106** | **0.2023** | **80.92%** | **72.93%** |
| `0.25` | 1,590 | 245 | 615 | 0.8665 | 0.7211 | 0.7871 | 0.7537 | 86 | **0.1641** | **84.73%** | 72.82% |
| `0.30` | 1,532 | 184 | 673 | 0.8928 | 0.6948 | 0.7814 | 0.7247 | 71 | 0.1355 | 87.21% | 71.97% |
| `0.35` | 1,462 | 146 | 743 | 0.9092 | 0.6630 | 0.7669 | 0.6903 | 58 | 0.1107 | 89.50% | 70.29% |
| `0.40` | 1,334 | 112 | 871 | 0.9225 | 0.6050 | 0.7308 | 0.6299 | 40 | 0.0763 | 92.56% | 66.43% |
| `0.50` | 835 | 43 | 1,370 | 0.9510 | 0.3787 | 0.5417 | 0.3896 | 15 | 0.0286 | 97.33% | 49.30% |
| `0.60` | 391 | 15 | 1,814 | 0.9631 | 0.1773 | 0.2995 | 0.1819 | 3 | 0.0057 | 99.43% | 33.46% |

- **Ghi chú so sánh `r = 5 px` vs `r = 10 px`:** Mở bán kính lên `10 px` thu hồi thêm **`+76` bóng** (`73.97% → 77.42%`, `F1 = 0.8238`) — chủ yếu là các quả bóng lớn ở cảnh replay cận cảnh (`32–200 px`), nơi lệch tâm `6–8 px` vẫn có `IoU > 0.70`.

---

### 3. Phân tích Lát cắt Lỗi (`Slice Error Analysis`: E0 vs E1 vs E2 trên Validation)

![03. Validation Slice Error Analysis E0 vs E1 vs E2](../../experiments/comparison/plots/03_slice_improvement_e0_e1_e2.png)

Mọi lát cắt nối trực tiếp với `modeling/experiments/eda/image_tags.csv` (E0 tại `conf=0.20`, E1 `best_ball.pt` tại `conf=0.25`, E2 `best_ball.pt` tại `conf=0.20`; nhóm `N < 20` đánh dấu ⚠️ không dùng kết luận):

| Trục lát cắt | Giá trị lát cắt | Ảnh (`N`) | GT Balls | Tin cậy | **E0** Ball AP@0.5 / R@5px | **E1** Ball AP@0.5 / R@5px | **E2** Ball AP@0.5 / R@5px | **E2** Center P@5px / F1 | Bước nhảy `E0 → E2` (R@5px) |
| :--- | :--- |---:|---:|:---:|---:|---:|---:|---:|---:|
| **Chồng lấn người** | `isolated_ball` (`IoA=0`) | 1,117 | 1,118 | ✅ | `0.357` / `40.2%` | `0.657` / `73.7%` | **`0.767` / `82.9%`** | `89.2%` / `0.860` | **+42.7 pts** |
| | `touching_light_person` (`0<IoA<0.5`) | 366 | 367 | ✅ | `0.075` / `10.1%` | `0.440` / `60.8%` | **`0.621` / `75.5%`** | `91.4%` / `0.827` | **+65.4 pts** |
| | **`heavy_or_inside_person` (`IoA>=0.5`)** | **719** | **720** | ✅ | `0.022` / `3.2%` | `0.233` / `29.2%` | **`0.482` / `59.3%`** | `87.0%` / `0.705` | **+56.1 pts (18.6×!)** |
| | `no_ball` (mẫu âm — báo FP/img) | 524 | 0 | ✅ | `0.1927 FP/img` | `0.1374 FP/img` | `0.2023 FP/img` | — | *(0.1641 @ conf=0.25)* |
| **Kích thước bóng** | `tiny` (`< 10 px`) | 418 | 418 | ✅ | `0.184` / `19.9%` | `0.542` / `58.9%` | **`0.690` / `75.1%`** | `92.9%` / `0.831` | **+55.2 pts** |
| | `small` (`10–16 px`) | 999 | 1,001 | ✅ | `0.210` / `21.9%` | `0.522` / `58.0%` | **`0.734` / `76.2%`** | `92.6%` / `0.836` | **+54.3 pts** |
| | `medium` (`16–32 px`) | 589 | 589 | ✅ | `0.170` / `25.3%` | `0.432` / `56.7%` | **`0.562` / `73.0%`** | `89.0%` / `0.802` | **+47.7 pts** |
| | `large` (`>= 32 px`) | 196 | 197 | ✅ | `0.258` / `29.4%` | `0.489` / `48.7%` | **`0.551` / `62.9%`** | `66.0%` / `0.644` | **+33.5 pts** *(bị r=5px phạt)* |
| **Độ phân giải** | `1280x720` | 1,876 | 1,530 | ✅ | `0.204` / `24.2%` | `0.493` / `59.5%` | **`0.643` / `75.2%`** | `85.1%` / `0.798` | **+51.0 pts** |
| | **`1920x1080`** | **850** | **675** | ✅ | `0.145` / `20.4%` | `0.452` / `51.4%` | **`0.633` / `71.3%`** | `81.9%` / `0.762` | **+50.9 pts** *(gần đuổi kịp 720p!)* |
| **Loại frame** | **`live` (góc rộng chính)** | **1,699** | **1,358** | ✅ | `0.142` / `19.2%` | `0.436` / `55.2%` | **`0.606` / `73.2%`** | `86.4%` / `0.792` | **+54.0 pts** |
| | `replay` (góc gần) | 1,027 | 847 | ✅ | `0.255` / `29.3%` | `0.546` / `59.9%` | **`0.690` / `75.2%`** | `80.8%` / `0.779` | **+45.9 pts** |
| **Vị trí khung** | `center` | 2,156 | 2,158 | ✅ | `0.191` / `22.9%` | `0.491` / `57.0%` | **`0.656` / `74.1%`** | `89.1%` / `0.810` | **+51.2 pts** |
| | `border` (`<= 10%` mép) | 46 | 47 | ✅ | `0.356` / `31.9%` | `0.504` / `55.3%` | **`0.636` / `66.0%`** | `81.6%` / `0.729` | **+34.1 pts** |
| **Mật độ người** | `crowded` (`> 18` người) | 412 | 338 | ✅ | `0.113` / `15.7%` | `0.421` / `56.2%` | **`0.583` / `73.7%`** | `83.0%` / `0.781` | **+58.0 pts** |
| | `normal` (`10–18` người) | 1,647 | 1,299 | ✅ | `0.159` / `21.0%` | `0.441` / `54.2%` | **`0.619` / `72.9%`** | `85.2%` / `0.786` | **+51.9 pts** |
| | `sparse` (`1–9` người) | 652 | 553 | ✅ | `0.273` / `31.3%` | `0.586` / `63.7%` | **`0.705` / `76.9%`** | `83.3%` / `0.800` | **+45.6 pts** |
| | `zero` (`0` người) | 15 | 15 | ⚠️ `N<20` | `0.845` / `66.7%` | `0.991` / `73.3%` | `0.980` / `66.7%` | `58.8%` / `0.625` | *(không kết luận)* |

**4 phát hiện lớn từ Error Analysis & Kiểm tra trực quan Error Gallery của E2 (`e2_yolo26n_1280/val_eval/error_gallery/`):**
1. **`heavy_or_inside_person` vẫn là nguồn FN số 1 (chiếm 51.0% tổng FN của E2 = `293 / 574`):** Dù E2 tăng gấp đôi Recall nhóm này so với E1 (`29.2% → 59.3%`, gấp **18.6×** E0), bóng bị che nặng dưới chân/thân cầu thủ vẫn cần tiếp tục xử lý ở vòng sau (`--resume` hết 80 epoch + thử E5 giảm co nhỏ `scale`/`mosaic`).
2. **E2 đã xử lý thành công bóng motion-blur tốc độ cao mà E0 bỏ sót:** Kiểm tra trực quan lại đúng ca khó nổi bật ở E0 (`Villarreal2-3RealMadrid_26_3.jpg`, bóng kéo vệt `117×200 px` trước khung thành) cho thấy **E2 đã detect chính xác với `conf = 0.73` (`IoU > 0.70`)**.
3. **Giải mã hiện tượng `large (>= 32 px)` có `r=5px Recall` thấp hơn `tiny`/`small` (`62.9%` vs `75–76%`):** Kiểm tra trực quan các top-FN lớn (`Villarreal2-3RealMadrid_26_3`, `Toulouse2-0ParisSG_31_0` `conf=0.92`, `Lille0-1ParisSG_17` `conf=0.87`, `Darmstadt2-1Dortmund_15_1` `conf=0.82`) xác nhận **E2 đều đã detect trúng bóng với box rất khít (`conf 0.73–0.92`)**, nhưng vì bóng cỡ `50–200 px` có hộp GT vẽ hơi dư lề nên lệch tâm `6–8 px` bị `r = 5 px` đánh trượt.
4. **Phân tách FP thực thụ vs Nhiễu nhãn GT trong SoccerNet-v3:**
   - **FP thực thụ (vật thể giống bóng trên nền cỏ):** găng tay trắng của thủ môn khi đổ người (`Dortmund6-0Darmstadt_17.jpg`, `conf=0.60`), bàn tay mờ sát mặt cỏ ở replay cực cận (`Elche0-2RealMadrid_12_0.jpg`, `conf=0.67`).
   - **Nhiễu nhãn GT của tập dữ liệu:** một số ca bị gắn mác "FP confidence cao" thực tế E2 đã phát hiện **đúng quả bóng thật** bị sinh viên gắn nhãn bỏ sót trên ảnh `0-ball` (`ParisSG2-0Nantes_3.jpg`, `conf=0.60`), hoặc vẽ hộp GT lệch rộng (`Southampton1-2Chelsea_11_0.jpg`, `conf=0.66` — box E2 ôm khít quả bóng cam hơn hẳn box GT).

---

## Phần B — Layer 8.2: Final Evaluation on Held-Out Test (`2,692` ảnh — 1 lần duy nhất)

- **Lệnh thực thi:** `python modeling/scripts/evaluate.py --config configs/train_e2_yolo26n_1280.yaml --checkpoint experiments/runs/e2_yolo26n_1280/weights/best_ball.pt --split test --confirm-final-test-once --skip-gallery`
- **Quy mô tập `test`:** `2,692` ảnh (`54` trận độc lập, `0` rò rỉ) | `2,108` GT `ball` | `38,004` GT `person` | `584` ảnh `0-ball`.
- **Artifact gốc:** `modeling/experiments/runs/e2_yolo26n_1280/test_eval/{metrics_summary.json, ball_conf_sweep.csv, slice_metrics.csv}`.

### 1. Tổng hợp Validation vs Test (Kiểm tra độ tổng quát & chống Leakage)

Báo cáo chính thức trên Test sử dụng **đúng ngưỡng `conf_ball* = 0.20` đã khóa trên Validation** (kèm cột tham khảo `conf = 0.25` để quan sát độ bền ngưỡng):

| Chỉ số | E2 trên **Validation** (`2,726` ảnh, `conf=0.20`) | E2 trên **Held-Out Test** (`2,692` ảnh, **khóa Val `conf=0.20`**) | Chênh lệch (`Test − Val`) | Tham khảo Test @ `conf=0.25` | **Paper Table I:** YOLOv8n @ 1200 (Ep 56, Test) |
| :--- |---:|---:|---:|---:|---:|
| **Ball AP@0.5 (COCO)** | 0.6381 | **0.6305** | `-0.0076` | 0.6305 *(độc lập ngưỡng)* | — |
| **Ball AP11 (IoU > 0.5)** | 0.6148 | **0.6301** | **`+0.0153`** | 0.6301 *(độc lập ngưỡng)* | 0.5361 *(Ours **+0.0940**)* |
| **Ball COCO mAP (`AP@0.5:0.95`)** | 0.3025 | **0.2745** | `-0.0280` | 0.2745 *(độc lập ngưỡng)* | 0.2362 *(Ours **+0.0383**)* |
| **Ball Center Recall (`r=5px`)** | 0.7397 | **0.7467** | **`+0.0070`** | 0.7306 | 0.7070 *(Ours **+0.0397**)* |
| **Ball Center Precision (`r=5px`)** | 0.8412 | **0.8271** | `-0.0141` | 0.8584 | — |
| **Ball Center F1 (`r=5px`)** | 0.7872 | **0.7848** | `-0.0024` | 0.7893 | — |
| **Ball Center Recall (`r=10px`)** | 0.7742 | **0.7837** | **`+0.0095`** | 0.7633 | — |
| **0-Ball FP / ảnh (`N=584` Test)** | 0.2023 (`80.9%` clean) | **0.1849 (`82.5%` clean)** | **`-0.0174` (tốt hơn)** | 0.1353 (`86.5%` clean) | — |
| **Person AP@0.5 (COCO)** | 0.9662 | **0.9641** | `-0.0021` | 0.9641 | — |
| **Person AP11 (IoU > 0.5)** | 0.9065 | **0.9054** | `-0.0011` | 0.9054 | 0.9058 *(tương đương)* |
| **Person COCO mAP (`AP@0.5:0.95`)** | 0.7298 | **0.7123** | `-0.0175` | 0.7123 | 0.7025 *(Ours **+0.0098**)* |
| **Overall mAP@0.5 / mAP@0.5:0.95** | 0.8022 / 0.5161 | **0.7973 / 0.4934** | `-0.0049 / -0.0227` | 0.7973 / 0.4934 | — |

### 2. Kiểm toán Domain Shift theo Giải đấu trên Tập Test (`Shift Audit`)

EDA 6.3 từng cảnh báo `france_ligue-1` chỉ còn 1 trận (`46` ảnh) trên tập Test. Kết quả phân rã theo giải đấu trên Test cho thấy **không có hiện tượng sụt giảm hay overfit giải đấu**:

| Giải đấu (`league` trên Test) | Ảnh (`N`) | GT Balls | Ball AP@0.5 | Ball AP@0.5:0.95 |
| :--- |---:|---:|---:|---:|
| `england_epl` | 483 | 366 | **0.6718** | 0.2867 |
| `europe_uefa-champions-league` | 619 | 490 | **0.6398** | 0.2583 |
| `spain_laliga` | 773 | 634 | **0.6205** | 0.2851 |
| `italy_serie-a` | 450 | 322 | **0.6181** | 0.2697 |
| `germany_bundesliga` | 321 | 257 | **0.6148** | 0.2833 |
| `france_ligue-1` *(1 trận duy nhất)* | 46 | 39 | 0.8508 | 0.4570 |

- Cả 5 giải lớn trên Test đều duy trì `Ball AP@0.5` ổn định trong dải hẹp `0.615–0.672`, chênh lệch tổng thể Validation vs Test ở `Ball AP@0.5` chỉ `-0.0076` và `Ball Center r=5px Recall` thậm chí tăng `+0.0070` (`73.97% → 74.67%`).
- **Quyết định Gate Layer 8.2 (`MODEL_PIPELINE.md`):** **PASS** — tổng quát hóa tốt, không lệch phân bố, vượt rõ rệt cả Baseline E0 nội bộ lẫn mốc mạnh nhất `YOLOv8n @ 1200` của Moutselos & Maglogiannis (2023). Mô hình **E2 (`best_ball.pt`, Epoch 28)** được promote sang `modeling/models/final_e2_yolo26n_1280_ep28_best_ball.pt` (bản đã strip optimizer, ~5.5 MB, sẵn sàng inference; giữ nguyên `experiments/runs/e2_yolo26n_1280/weights/last.pt` để tiếp tục `--resume` sau báo cáo).
