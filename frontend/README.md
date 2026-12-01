# Football AI — Streamlit Demo (Image & Video)

Giao diện demo suy luận trực tiếp trên **Ảnh** và **Video** sử dụng mô hình chốt **E2 — YOLO26n @ 1280** (`modeling/models/final_e2_yolo26n_1280_ep28_best_ball.pt`).

## Chạy nhanh (từ thư mục gốc dự án)

```powershell
streamlit run frontend/app.py
```

## Tính năng chính
- **Tab Suy luận Ảnh:** Tải ảnh bất kỳ (`.jpg/.png/.webp`) hoặc chọn 1 trong **4 ảnh mẫu thực tế** của dự án; hỗ trợ **so sánh trực tiếp song song `E0 (COCO gốc)` vs `E2 (Chốt)`**, ô phóng to **4× vùng bóng**, bảng khung bao chi tiết và tải ảnh kết quả.
- **Tab Suy luận Video:** Tải clip bóng đá (`.mp4/.mov/.avi/.mkv`), tùy chỉnh giới hạn thời lượng demo & bước nhảy frame, vẽ **đuôi quỹ đạo bóng (Ball Trail)** + **Zoom 4×**, xem trước trực tiếp lúc chạy, xuất video **H.264 phát trực tiếp trên trình duyệt**, biểu đồ dòng thời gian và tải `.mp4` / `.csv`.
- **Tách ngưỡng theo lớp:** `conf_ball` (mặc định `0.20`), `conf_person` (mặc định `0.25`), khóa `agnostic_nms = False` để bảo vệ bóng dính chân cầu thủ.
