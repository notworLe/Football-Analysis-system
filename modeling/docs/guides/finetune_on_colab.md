---
title: Hướng dẫn Fine-tune & Resume Mô hình YOLO26 trên Google Colab Pro
scope: "Thiết lập Google Drive, tối ưu SSD /content/data, khắc phục lỗi Drive FUSE, vá last.pt Windows->Linux để Resume và đồng bộ kết quả"
notebook: "modeling/notebook/train_colab.ipynb"
updated: "2026-12-02"
---

# HƯỚNG DẪN FINE-TUNE & RESUME TRÊN GOOGLE COLAB PRO

Tài liệu này hướng dẫn quy trình chạy **tốc độ cao, chống mất dữ liệu khi ngắt kết nối** trên **Google Colab Pro** bằng notebook đã dựng sẵn: [train_colab.ipynb](file:///d:/notworLe/Desktop/gitvanhub/Football-Analysis-system/modeling/notebook/train_colab.ipynb).

---

## 1. Kiến trúc Lưu trữ Chuẩn trên Colab (Quy tắc Vàng về Tốc độ & An toàn)

| Loại dữ liệu | Vị trí lưu khi chạy Colab | Lý do bắt buộc |
| :--- | :--- | :--- |
| **Ảnh & Nhãn Dataset (`~40,000` files)** | **SSD cục bộ Colab (`/content/data/`)** | Đọc trực tiếp từ Google Drive FUSE bị giới hạn ~1 file/giây → chậm gấp 20×. Giải nén từ `.zip` ra `/content/data/` chỉ mất **~25 giây** và đạt tốc độ đọc ~500 MB/s. |
| **Mã nguồn Repo** | `/content/Football-Analysis-system/` | Clone trực tiếp từ GitHub (`git clone`), import Python nhanh tức thì. |
| **Checkpoints & Logs (`runs/`)** | **Google Drive (`/content/drive/MyDrive/gitvanhub/Foot-ball/runs/`)** *(gắn qua POSIX symlink)* | Mọi file `last.pt`, `best_ball.pt`, `best.pt`, `ball_metrics.csv` tự động ghi thẳng ra Drive sau **từng epoch** → **rớt Colab không mất dữ liệu!** |

---

## 2. Chuẩn bị 1 Lần trên Google Drive (Siêu Gọn)

Tạo cấu trúc thư mục sau trên Google Drive (`Drive của tôi`):

```text
MyDrive/gitvanhub/Foot-ball/
├── data/
│   └── raw/
│       └── YOLO.zip                 <-- Khuyên dùng! Up 1 file nén duy nhất (~2.5 GB)
├── resume_e2/                       <-- Chỉ cần khi muốn Resume E2 (Ep 29 -> 80) từ máy Local
│   ├── last.pt                      (15.8 MB, copy từ modeling/experiments/runs/e2_yolo26n_1280/weights/last.pt)
│   ├── best_ball.pt                 (tùy chọn, từ cùng thư mục weights/)
│   └── ball_metrics.csv             (tùy chọn, từ modeling/experiments/runs/e2_yolo26n_1280/monitor/ball_metrics.csv)
├── runs/                            <-- Notebook tự tạo & tự lưu mọi checkpoint vào đây
└── final_models/                    <-- Notebook tự gom trọng số chốt sau khi xong
```

> **⚠️ Bài học thực tế cực quan trọng (Tránh mất 15 phút – 10 tiếng chờ copy!):**
> - **NÊN up 1 file nén `YOLO.zip`** thay vì up thư mục đã giải nén gồm 39,577 file rời!
>   - Up 1 file `YOLO.zip` vào Drive → Cell 3 giải nén ra SSD chỉ mất **~25 giây**, và **không bị lỗi Drive tự sinh file trùng tên `... (1).jpg`**.
>   - Nếu lỡ up thư mục rời `SoccerNet_v3_H250`, copy qua Drive FUSE tốn 15+ phút và có thể lẫn file ` (1).jpg` làm `prepare_data.py` báo `Missing paired label file`.
> - Nếu tải trực tiếp từ Zenodo trên Colab, **không dùng `wget` 1 luồng** (bị bóp `~770 KB/s` ≈ 63 phút); notebook đã đổi sẵn sang **`aria2c -x 16 -s 16`** tải 16 luồng (~3–5 phút).

---

## 3. Quy trình Chạy 7 Cell trong `train_colab.ipynb`

### Bước 0 — Mở Notebook & Chọn GPU
1. Truy cập **https://colab.research.google.com** → **File → Upload notebook** → chọn `modeling/notebook/train_colab.ipynb`.
2. Vào **Runtime → Change runtime type**:
   - Chọn **`A100 GPU`** *(nhanh nhất: ~45–60 phút cho Ep 29 → 80)* hoặc **`L4 GPU`** *(tiết kiệm Compute Units nhất: ~2 giờ, chỉ ~4–6 units)*.
   - **Tắt `High-RAM`** (A100/L4 đã có sẵn 53–83 GB RAM) và **không chọn TPU / T4** *(xem chi tiết tại [colab_gpu_ranking.md](colab_gpu_ranking.md))*.

### Bước 1 — Chạy tuần tự Cell 1 → Cell 7 (KHÔNG bỏ qua Cell 1, 2)
- **Cell 1 (Mount Drive & Auto-Tune GPU):**
  - Mount `/content/drive` và tự động chọn cặp `(AUTO_BATCH_1280, AUTO_WORKERS)` phù hợp GPU (`A100 → 32/8`, `L4 → 16/6`, `T4 → 8/4`) trong khi vẫn giữ cứng **`nbs = 64`**.
- **Cell 2 (Clone Repo, Cài `ultralytics` & Symlink `runs/` ra Drive):**
  - Clone `Football-Analysis-system`, cài `ultralytics>=8.4.215`, và nối `modeling/experiments/runs` → `Drive/gitvanhub/Foot-ball/runs`.
- **Cell 3 (Đưa Dataset lên SSD `/content/data/` & Chạy `prepare_data.py`):**
  - Đặt `DOWNLOAD_FROM_ZENODO = False` nếu bạn đã có `YOLO.zip` (hoặc thư mục raw) trên Drive; đặt `True` nếu muốn kéo trực tiếp từ Zenodo bằng `aria2c`.
  - Xóa các file `.cache` cũ và chạy `prepare_data.py --data-root /content/data` (tạo symlink sạch `14,358 / 2,726 / 2,692`).
- **Cell 4 (Vá đường dẫn Windows → Linux trong `last.pt`):**
  - **Cơ chế đặc biệt cho Resume chéo HĐH:** File `last.pt` lưu trên Windows chứa các đường dẫn `D:\notworLe\...` bên trong `ckpt['train_args']`; nếu đưa thẳng lên Linux sẽ lỗi `FileNotFoundError`.
  - Cell 4 tự động copy `last.pt` từ `resume_e2/` (chỉ copy khi `runs/e2_yolo26n_1280/weights/last.pt` chưa tồn tại để **không ghi đè phiên Colab mới hơn**!), ghi lại `runtime_data.yaml` trỏ tới `/content/data/processed/SoccerNet_v3_H250`, và cập nhật toàn bộ đường dẫn + `batch/workers` trong `last.pt` sang Linux Colab.
- **Cell 5A (Chạy Resume E2: Epoch `29 → 80`):**
  ```bash
  python /content/Football-Analysis-system/modeling/scripts/train.py \
    --config configs/train_e2_yolo26n_1280.yaml \
    --profile colab \
    --data-root /content/data \
    --batch $AUTO_BATCH_1280 \
    --workers $AUTO_WORKERS \
    --resume
  ```
  - **Dấu hiệu chạy chuẩn:** Hiện dòng `Resuming training .../last.pt from epoch 29 to 80 total epochs` và `Ball AP@0.5` ngay Epoch 29 nằm quanh `~0.63–0.65`.
  - **Mẹo chạy rảnh tay:** Xếp hàng bấm chạy luôn **Cell 6 & Cell 7** ngay sau khi bấm Cell 5A.
- **Cell 5B *(Tùy chọn — chỉ chạy khi train mới từ đầu)*:**
  - Dùng để chạy các thí nghiệm mới sau khi xong E2 như `configs/train_e3_yolo26n_p2_1280.yaml` (head P2 stride 4), `configs/train_e4_yolo26s_1280.yaml` (model lớn hơn), hoặc `configs/train_e5_aug_1280.yaml` (giảm `scale`/`mosaic` cho bóng dính cầu thủ).
- **Cell 6 (Đánh giá Validation & So sánh Checkpoint):**
  ```bash
  python /content/Football-Analysis-system/modeling/scripts/evaluate.py \
    --config configs/train_e2_yolo26n_1280.yaml \
    --data-root /content/data \
    --split valid \
    --compare-run e2_yolo26n_1280
  ```
- **Cell 7 (In tóm tắt & Lưu trọng số chốt sang `Drive/.../final_models/`):**
  - Tự động copy `best_ball.pt`, `best.pt`, `last.pt` sang thư mục riêng `final_models/` trên Drive để dễ tải về máy.

---

## 4. Xử lý Nhanh Các Sự cố Thường gặp trên Colab

| Sự cố | Nguyên nhân | Cách xử lý tức thì |
| :--- | :--- | :--- |
| `FileNotFoundError: Missing paired label file: ... (1).txt` | Google Drive sinh file ảnh trùng tên đuôi ` (1).jpg` khi upload thư mục rời. | Chạy đoạn xóa `for p in SSD_RAW.rglob("* (*).*"): p.unlink()` rồi chạy lại `prepare_data.py --data-root /content/data --force`. Về lâu dài hãy dùng 1 file `YOLO.zip`. |
| Colab bị ngắt kết nối giữa chừng (ví dụ ở Epoch 60) | Hết thời lượng phiên hoặc đóng trình duyệt khi không có Background Execution. | Kết quả tới Ep 60 đã nằm an toàn trên `Drive/.../runs/e2_yolo26n_1280/weights/last.pt`. Chỉ cần mở runtime mới và chạy lại **Cell 1 → 2 → 3 → 4 → 5A** — Cell 4 tự giữ `last.pt` Ep 60 và nối tiếp ngay từ **Ep 61 → 80**! |
| Đổi loại GPU (ví dụ T4 → A100) | Đổi runtime sẽ làm sạch ổ tạm `/content`. | Chỉ cần chạy lại **Cell 1 → 2 → 3 → 4 → 5A** (nếu đã để `YOLO.zip` trên Drive thì tổng thời gian setup lại chỉ ~2 phút). |
| Muốn tắt máy laptop đi ngủ khi đang train | Phụ thuộc quyền **Background execution** của gói Colab. | Nếu bật được **Background execution** (Pro+ hoặc tài khoản được mở) → đóng tab/Shutdown thoải mái. Nếu không có → chọn **A100** (~50 phút xong ngay) hoặc để tab mở và tắt Sleep trên Windows. |

---

## 5. Đưa Kết quả từ Colab về Máy Local & Chạy Demo Streamlit

1. Tải trọng số tốt nhất (`e2_yolo26n_1280_ep80_best_ball.pt`) và thư mục `monitor/` từ `Drive/gitvanhub/Foot-ball/` về máy Local.
2. Kiểm chứng Held-Out Test **đúng 1 lần** bằng `evaluate.py --split test --confirm-final-test-once` (giữ nguyên ngưỡng `conf_ball*` chọn trên Validation).
3. Nếu vượt mốc Ep 28 hiện tại, promote trọng số sang `modeling/models/` và cập nhật đường dẫn trong `frontend/inference.py` để chạy demo ngay bằng `streamlit run frontend/app.py`.
