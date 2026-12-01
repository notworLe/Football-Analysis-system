# Football Analysis System — Long-Shot Player & Ball Object Detection

## 1. Project Overview

Hệ thống phân tích trận bóng đá từ video truyền hình bằng thị giác máy tính. Giai đoạn hiện tại hoàn thiện trọn vẹn **Task 1 (Object Detection)** — phát hiện chính xác **quả bóng (`ball`)** và **cầu thủ/người trên sân (`person`)** ở cảnh quay xa (long-shot) trên bộ dữ liệu chuẩn **`SoccerNet_v3_H250`** (`19,786` ảnh, `399` trận, 6 giải châu Âu), tối ưu hóa đặc biệt cho **quả bóng siêu nhỏ (`median 16.8 px`, `47.3%` chồng lấn với cầu thủ)** và chạy ổn định trên cả **Local Windows (RTX 4060 Laptop 8 GB VRAM)** lẫn **Google Colab**.

## 2. Problem Statement

- **Thách thức cốt lõi:** Trong phát sóng bóng đá góc rộng, `person` lớn và dễ nhận diện (`median height 84.5 px`), nhưng `ball` cực nhỏ (`median 16.8 px`), thường xuyên nhòe chuyển động và **47.3% bị chạm/che bởi cầu thủ** (`31.3%` chồng lấn `IoA >= 0.5`). Ở độ phân giải chuẩn `640`, tới **`59.48%` quả bóng bị nén xuống `< 8 px`** (nhỏ hơn stride tầng P3 của detector).
- **Mục tiêu đo lường:** Xây dựng pipeline ML end-to-end tái lập được (Audit → EDA → Zero-copy Preprocessing → Controlled Ablation Training → Ball-Priority Evaluation & 7-Slice Error Analysis → 1× Held-Out Test), vượt rõ rệt cả **Baseline zero-shot (E0)** lẫn mốc mạnh nhất **`YOLOv8n @ 1200`** của Moutselos & Maglogiannis (2023).

## 3. Main Features

- **Zero-Leakage Data Pipeline:** Audit 100% ảnh/nhãn (`0` rò rỉ trận chéo split), loại đúng `10` bản sao trùng MD5 trên `train` bằng **NTFS hardlink / POSIX symlink** (0 byte đĩa thừa, giữ `data/raw/` bất biến tuyệt đối).
- **Crash-Safe Windows & Colab Training (`WindowsSafeDetectionTrainer`):** Giữ `workers=4` cho train và ép `workers=0` cho validation trên Windows + 3-tier Adaptive RAM Guard, triệt tiêu hoàn toàn lỗi `WinError 1455` trên laptop 16 GB RAM mà vẫn đạt tốc độ cao (`nbs=64`, `amp=True`, hỗ trợ `--resume`).
- **Ball-Priority Checkpointing & Unified Evaluation:** Callback `BallCheckpointCallback` lưu song song `best_ball.pt` (khắc phục việc `best.pt` mặc định bị `person` chi phối), cùng bộ `evaluate.py` đo đồng thời `AP@0.5`, `AP11`, `AP@0.5:0.95`, `Center-Distance Recall (r=5px, 10px)`, `0-ball FP/img`, 7 lát cắt lỗi theo `image_tags.csv`, Error Gallery 4× zoom, và khóa bảo vệ chống rò rỉ Test (`--confirm-final-test-once`).

## 4. System Architecture

```mermaid
flowchart LR
    A["Raw SoccerNet_v3_H250\n(19,786 imgs, immutable)"] --> B["Audit & EDA\n(image_tags.csv, 6 plots)"]
    B --> C["Zero-Copy Processed Dataset\n(14,358 / 2,726 / 2,692)"]
    C --> D["YOLO26n Training\n(MuSGD, nbs=64, best_ball.pt)"]
    D --> E["Validation Eval & 7-Slice Error Analysis\n(2,726 imgs, conf_ball* sweep)"]
    E --> F["1x Final Held-Out Test\n(2,692 imgs, frozen conf_ball*)"]
    F --> G["Promoted Final Model\n(modeling/models/)"]
```

## 5. Folder Structure

```text
Football-Analysis-system/
├── .agents/                  # Engineering rules (DL_RULE), tasks, execution logs, knowledge extraction
├── modeling/
│   ├── configs/              # data.yaml, hardware/{local_rtx4060,colab}.yaml, eval_e0 & train_e1..e5
│   ├── data/                 # raw/ (immutable), interim/, processed/ (hardlinks/symlinks)
│   ├── docs/
│   │   ├── REPORT.md         # Báo cáo tổng thể pipeline Layers 1–9
│   │   └── pipelines/        # experiment.md & evaluation.md
│   ├── experiments/
│   │   ├── eda/              # summary.json, image_tags.csv, 6 EDA plots
│   │   ├── comparison/plots/ # Training dynamics, ablation vs paper, slice error plots
│   │   └── runs/             # e0, e1, e2 (monitor/, val_eval/, test_eval/, weights/)
│   ├── models/               # Promoted final stripped checkpoint & metadata
│   ├── scripts/              # CLI: run_eda.py, prepare_data.py, train.py, evaluate.py, smoke_train.py
│   ├── src/                  # Core modules: utils/, data/, training/, evaluation/
│   └── tests/                # 18 automated unit tests (pytest)
├── backend/                  # Reserved for serving / video analytics backend (future)
└── frontend/                 # Reserved for web UI (future)
```

## 6. Installation & Quickstart

Xem hướng dẫn đầy đủ tại [modeling/README.md](modeling/README.md). Tóm tắt lệnh chính từ thư mục gốc repo:

```bash
# 1. Chuẩn bị dataset sạch (hardlink/symlink, 0 MB thêm) & tải weights gốc
python modeling/scripts/prepare_data.py
python modeling/scripts/download_pretrained.py --models yolo26n.pt

# 2. Chạy unit tests
pytest modeling/tests/ -v

# 3. Huấn luyện (Local RTX 4060 hoặc đổi --profile colab; thêm --resume để nối tiếp)
python modeling/scripts/train.py --config configs/train_e1_yolo26n_640.yaml --profile local
python modeling/scripts/train.py --config configs/train_e2_yolo26n_1280.yaml --profile local

# 4. Đánh giá trên Validation (mặc định khóa tập Test)
python modeling/scripts/evaluate.py --config configs/train_e2_yolo26n_1280.yaml --checkpoint experiments/runs/e2_yolo26n_1280/weights/best_ball.pt --split valid
```

## 7. Benchmark Results (`SoccerNet_v3_H250`, RTX 4060 Laptop 8 GB)

### Controlled Ablation (Validation — `2,726` ảnh) & Held-Out Test (`2,692` ảnh, 1× final run @ frozen Val `conf_ball*=0.20`)

| Model / Experiment | Split | `imgsz` | Params | Ball AP11 | Ball AP@0.5 | Ball COCO mAP | Ball Center R (`r=5px`) | 0-Ball FP/img | Person AP11 | Person COCO mAP |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E0** — `yolo26n` COCO Zero-Shot | `valid` | 640 | 2.39M | 0.2159 | 0.1843 | 0.0816 | 0.2308 | 0.1927 | 0.8373 | 0.5644 |
| **E1** — `yolo26n` Fine-Tune (Ep 68/80) | `valid` | 640 | 2.39M | 0.4903 | 0.4816 | 0.2094 | 0.5714 | 0.1317 | 0.9062 | 0.7110 |
| **E2** — `yolo26n` Fine-Tune (Ep 28/80) | `valid` | 1280 | 2.39M | 0.6148 | 0.6381 | 0.3025 | 0.7397 | 0.2023 | 0.9065 | 0.7298 |
| **E2** — **`yolo26n` Fine-Tune (Ep 28/80)** | **`test`** | **1280** | **2.39M** | **0.6301** | **0.6305** | **0.2745** | **0.7467** | **0.1849** | **0.9054** | **0.7123** |
| *Paper Ref:* `YOLOv8n` FT (Ep ≤100) | `test` | 640 | 3.01M | 0.3093 | — | 0.1207 | 0.4100 | — | 0.9052 | 0.6824 |
| *Paper Ref:* `YOLOv8n` FT (Ep 56) | `test` | 1200 | 3.01M | 0.5361 | — | 0.2362 | 0.7070 | — | 0.9058 | 0.7025 |

- **Điểm nổi bật:** Dù mới dừng sớm ở **Epoch 28/80** và nhẹ hơn **20.5% số tham số** (`2.39M` vs `3.01M`), **E2 (`YOLO26n @ 1280`)** vượt mốc mạnh nhất của bài báo Moutselos & Maglogiannis (2023) trên cùng tập Test: **`Ball AP11 +0.0940`**, **`Ball COCO mAP +0.0383`**, **`Ball Center r=5px Recall +3.97 pts`**, **`Person COCO mAP +0.0098`**, đạt độ trễ `17.9 ms` inference (~33.5 FPS end-to-end trên RTX 4060 Laptop).

Báo cáo kỹ thuật đầy đủ: [modeling/docs/REPORT.md](modeling/docs/REPORT.md) · [modeling/docs/pipelines/experiment.md](modeling/docs/pipelines/experiment.md) · [modeling/docs/pipelines/evaluation.md](modeling/docs/pipelines/evaluation.md).

## 8. Limitations

- **E2 dừng sớm tại Epoch 28/80** do giới hạn thời gian báo cáo (chưa hạ LR sâu và chưa vào 10 epoch `close_mosaic`) → kết quả hiện tại là **cận dưới (lower bound)** và có thể nối tiếp qua `--resume`.
- Nhóm bóng bị che nặng bởi cầu thủ (`heavy_or_inside_person`, `IoA >= 0.5`) vẫn chiếm **51.0% tổng FN** của E2 trên Validation (`Recall = 59.3%`).
- Mô hình hiện xử lý ảnh đơn lẻ (single-frame), chưa có thông tin chuyển động liên khung nên đôi khi báo nhầm vật thể tròn/trắng (găng tay trắng của thủ môn).
- Dataset `SoccerNet_v3_H250` thuộc phát sóng châu Âu 2014–2017 (`CC BY 4.0`, trích dẫn: *Moutselos, K., & Maglogiannis, I. (2023). SoccerNet_v3_H250 (Version 1.0). Zenodo*).

## 9. Future Improvements

1. Chạy `--resume` nốt E2 từ Epoch 29 → 80; thử nghiệm **E5** (`scale=0.25, mosaic=0.5, close_mosaic=20`) và **E3 (`yolo26n-p2` stride 4)** dựa trên kết quả Error Analysis.
2. Export ONNX / TensorRT FP16 phục vụ triển khai (`Layer 10`).
3. Mở rộng pipeline sang chuỗi video: Multi-Object Tracking (ByteTrack + Kalman filter lọc FP bóng), Team Assignment, Pitch Homography Mapping và thống kê trận đấu.
