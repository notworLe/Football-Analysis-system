---
title: E1 & E2 Empirical Benchmark, Early-Stop Monitoring Backfill & Error Analysis Findings
doc_type: KnowledgeExtraction
author: Antigravity
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-01
updated: 2026-12-01
version: 0.1.0
status: done
source_log: .agents/logs/0003_eval_and_report.md
---

# Knowledge Extraction — YOLO26n SoccerNet_v3_H250 Benchmark & Error Analysis

## 1. Bằng chứng thực nghiệm về Độ phân giải (`640 → 1280`) cho Quả Bóng Nhỏ

- **Hiệu ứng ngay Epoch 1:** Nâng `imgsz` từ `640` lên `1280` giúp `yolo26n` ngay tại **Epoch 1** (`Ball AP@0.5 = 0.4804`, `AP@0.5:0.95 = 0.2085`) đạt ngang mức hội tụ của toàn bộ 80 epoch ở `imgsz=640` (`0.4821` / `0.2141`).
- **Tác động kép lên bóng dính người (`heavy_or_inside_person`, `IoA >= 0.5`):** Trước thí nghiệm từng giả định tăng `imgsz` chủ yếu cứu bóng `tiny` cô lập. Thực tế đo trên Validation (`N=719`, 720 bóng) chứng minh `640 → 1280` **tăng gấp đôi Recall nhóm bóng dính người** (`29.2% → 59.3%`, gấp `18.6×` E0 `3.2%`), vì ở `1280` bóng cạnh giày/tất cầu thủ giữ được đủ pixel cấu trúc để phân biệt khỏi chi tiết trang phục.
- **Vượt mốc paper gốc bằng model nhẹ hơn 20.5% và 1/2 số epoch:** Trên cùng tập Held-Out Test (`2,692` ảnh, giữ nguyên ngưỡng Validation `conf_ball* = 0.20`), **E2 (`YOLO26n @ 1280`, 2.39M fused params, 28/80 ep)** đạt `Ball AP11 = 0.6301`, `Ball COCO mAP = 0.2745`, `Ball Center r=5px Recall = 0.7467`, `Person COCO mAP = 0.7123` — vượt toàn diện `YOLOv8n @ 1200` (3.01M params, Ep 56: `0.5361 / 0.2362 / 0.707 / 0.7025`).

## 2. Bài học về Chống Test Set Leakage trong `evaluate.py`

- `summarize_evaluation()` trong `modeling/src/evaluation/metrics.py` tự động chọn `best_ball_operating_point` theo F1 trên tập dữ liệu được truyền vào.
- Khi chấm `--split test`, **không được** dùng tự động `recommended_conf_ball` do script chọn lại trên Test (ở E2 Test, script chọn `0.25` thay vì `0.20` trên Val). Bắt buộc đọc dòng ứng với **ngưỡng `conf_ball*` đã khóa trên Validation (`0.20`)** từ `test_eval/ball_conf_sweep.csv` để đảm bảo đánh giá hoàn toàn không thiên vị (`Recall = 0.7467`, `Precision = 0.8271`, `0-ball FP = 0.1849/img`).

## 3. Bài học về Monitoring khi Dừng sớm (`Ctrl+C`) & Promote Model

- `runner.py` chỉ gọi `_sync_monitor_artifacts()` và ghi `monitor/run_env.json` sau khi `model.train()` kết thúc bình thường; nếu dừng sớm bằng `Ctrl+C`, dữ liệu gốc vẫn nguyên vẹn trong `monitor/ball_metrics.csv` và `<run_dir>/results.csv`, có thể backfill ra `monitor/results.png` + `run_env.json` mà không làm hỏng trạng thái `--resume`.
- Khi promote checkpoint từ một run dừng sớm (`best_ball.pt` ~15.8 MB còn optimizer) sang `modeling/models/`, **chỉ chạy `strip_optimizer` trên bản copy trong `modeling/models/`**, tuyệt đối không strip trên `experiments/runs/<run>/weights/last.pt` để giữ nguyên khả năng `--resume`.

## 4. Ba phát hiện quan trọng từ Kiểm tra trực quan Error Gallery của E2

1. **Giới hạn của `r = 5 px` trên bóng lớn (`large >= 32 px`):** Các quả bóng cận cảnh/motion blur cỡ `50–200 px` (vd `Villarreal2-3RealMadrid_26_3` `conf=0.73`, `Toulouse2-0ParisSG_31_0` `conf=0.92`, `Lille0-1ParisSG_17` `conf=0.87`) đã được E2 phát hiện rất khít (`IoU > 0.70`) nhưng vẫn bị `r=5px` tính FN do tâm lệch `6–8 px` so với box GT vẽ rộng. Luôn báo cáo song song `IoU AP` + `r=5px` + `r=10px`.
2. **Nhiễu nhãn GT trong `SoccerNet_v3_H250`:** Xuất hiện các ảnh gắn mác `0-ball` nhưng thực tế có bóng trong cuộc (`ParisSG2-0Nantes_3.jpg`) và box GT vẽ lệch rộng (`Southampton1-2Chelsea_11_0.jpg`) khiến dự đoán đúng bị phạt thành FP.
3. **FP thực thụ đặc thù miền bóng đá:** Găng tay trắng của thủ môn khi đổ người (`Dortmund6-0Darmstadt_17.jpg`) và bàn tay mờ ở replay cận cảnh (`Elche0-2RealMadrid_12_0.jpg`) — khó giải quyết triệt để chỉ bằng single-frame detector, giải pháp hiệu quả nhất ở bước tiếp theo là lọc quỹ đạo thời gian (tracking) trong video.
