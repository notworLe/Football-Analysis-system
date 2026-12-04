# Football AI — Streamlit Demo (Detection & Task 2 Tracking)

Giao diện demo suy luận trực tiếp trên **Ảnh** và **Video** sử dụng mô hình chốt **E2 — YOLO26n Ep 50** (`modeling/models/final_e2_yolo26n_1280_ep50.pt`, `5.30 MB`).

## Chạy nhanh (từ thư mục gốc dự án)

```powershell
streamlit run frontend/app.py
```

## Tính năng chính
- **Tab Suy luận Ảnh:** Tải ảnh bất kỳ (`.jpg/.png/.webp`) hoặc chọn 1 trong **4 ảnh mẫu thực tế** của dự án; hỗ trợ **3-View WBF TTA (`1280` gốc + `1280` lật ngang + `1536` gốc)** đạt độ chính xác cao nhất (`Test Ball AP@0.5 = 0.6660`, `AP11 = 0.6576`, `Recall r=5px = 78.27%`), **so sánh trực tiếp song song `E0 (COCO gốc)` vs `E2 (Chốt)`**, ô phóng to **4× vùng bóng**, bảng khung bao chi tiết và tải ảnh kết quả.
- **Tab Tracking Video (Task 2):** Kết hợp **ByteTrack** (giữ mã ID cầu thủ `#1, #2...` xuyên qua che khuất) và **Ball Kalman Filter + nội suy Hermite 1–5 frame** (tự động bù vị trí quả bóng khi bị cầu thủ che khuất và lọc báo nhầm đơn khung như găng tay thủ môn); hiển thị khung nội suy màu xanh cyan, đuôi quỹ đạo bóng, Zoom 4×, thống kê số frame đã nội suy & FP đã lọc, xuất video **H.264 phát trực tiếp trên trình duyệt** và tải `.mp4` / `.csv`.
- **Tách ngưỡng theo lớp & đa phân giải:** Hỗ trợ `imgsz` từ `640` đến `1536` (`1408`/`1536` tăng miễn phí `+1.4%–1.9%` Ball AP ở tốc độ `24–30 FPS`), tách riêng `conf_ball` và `conf_person`, khóa `agnostic_nms = False`.
