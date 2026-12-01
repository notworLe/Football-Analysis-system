---
title: 0003 E1/E2 Unified Evaluation, Held-Out Test & Final Report Synthesis Log
doc_type: ExecutionLog
author: Antigravity
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-01
updated: 2026-12-01
version: 0.1.0
status: done
---

# Execution Log — 0003 E1/E2 Evaluation, Held-Out Test & Report Synthesis

## Task

Tổng hợp kết quả huấn luyện thực tế của Kỹ sư (**E1 `yolo26n @ 640` full 80/80 ep** và **E2 `yolo26n @ 1280` dừng sạch tại 28/80 ep**), chạy đánh giá thống nhất trên Validation (`2,726` ảnh), chấm Held-Out Test (`2,692` ảnh) đúng **1 lần duy nhất**, đồng bộ monitoring bị thiếu của E2 do dừng sớm, sinh biểu đồ so sánh, cập nhật trọn bộ báo cáo (`REPORT.md`, `experiment.md`, `evaluation.md`, root `README.md`), và promote checkpoint cuối sang `modeling/models/`.

## Objective

Hoàn thiện Layer 7.3 / 8.1 / 8.2 / 9 theo [`MODEL_PIPELINE.md`](../rules/dl-rule/MODEL_PIPELINE.md) và [`PROJECT_RULE.md`](../rules/dl-rule/PROJECT_RULE.md) với số liệu đo thật 100%, không rò rỉ tập Test, và giữ nguyên `e2_yolo26n_1280/weights/last.pt` để Kỹ sư có thể `--resume` sau báo cáo.

## Summary

1. **Xác nhận trạng thái trước khi đánh giá:** GPU RTX 4060 trống (`0%`, `6.5 GB` free); E1 hoàn thành `80/80` epochs (`3.46h`, Peak VRAM `5.30 GB`); E2 dừng sạch ngay sau Epoch 28 (`4.37h`, Peak VRAM `6.03 GB`), `best_ball.pt == best.pt == last.pt` cùng đạt đỉnh tại Ep 28.
2. **Layer 8.1 — Unified Validation Evaluation (`2,726` ảnh, `evaluate.py`):**
   - **E1 (`best.pt`, Ep 68):** `Ball AP@0.5 = 0.4816`, `AP11 = 0.4903`, `AP@0.5:0.95 = 0.2094`, `Center r=5px R = 0.5714`, `P = 0.8056`, `F1 = 0.6686` (`@conf=0.25`), `0-ball FP = 0.1317/img`, `Person AP@0.5 = 0.9564`, `AP@0.5:0.95 = 0.7110`, `14.16 / 22.42 ms`.
   - **E1 (`best_ball.pt`, Ep 63):** `Ball AP@0.5 = 0.4807`, `AP11 = 0.4888`, `AP@0.5:0.95 = 0.2085`, `Center r=5px R = 0.5701`, `0-ball FP = 0.1374/img`, `Person AP@0.5 = 0.9565`.
   - **E2 (`best_ball.pt`, Ep 28 ★):** `Ball AP@0.5 = 0.6381`, `AP11 = 0.6148`, `AP@0.5:0.95 = 0.3025`, `Center r=5px R = 0.7397`, `P = 0.8412`, `F1 = 0.7872` (`@conf_ball* = 0.20`), `0-ball FP = 0.2023/img` (`0.1641` ở `conf=0.25`), `Person AP@0.5 = 0.9662`, `AP@0.5:0.95 = 0.7298`, `17.91 / 29.89 ms` (~33.5 FPS).
3. **Layer 8.2 — 1× Final Held-Out Test Evaluation (`2,692` ảnh, khóa cứng Val `conf_ball* = 0.20`, `--confirm-final-test-once --skip-gallery`):**
   - **E2 (`best_ball.pt`, Ep 28):** `Ball AP@0.5 = 0.6305`, **`Ball AP11 = 0.6301`** (vs Paper YOLOv8n @ 1200 `0.5361`, **`+0.0940`**), **`Ball COCO mAP = 0.2745`** (vs Paper `0.2362`, **`+0.0383`**), **`Ball Center r=5px Recall = 0.7467`** (vs Paper `0.707`, **`+3.97 pts`**), `Precision = 0.8271`, `F1 = 0.7848`, `0-ball FP/img = 0.1849` (`82.53%` clean), **`Person AP11 = 0.9054`** (`AP@0.5 = 0.9641`), **`Person COCO mAP = 0.7123`** (vs Paper `0.7025`, **`+0.0098`**).
   - **Shift Audit:** 5 giải chính trên Test ổn định trong `0.615–0.672` Ball AP@0.5; không lệch phân bố hay rò rỉ.
4. **Backfill Monitoring E2 & Sinh Biểu đồ So sánh:**
   - Đồng bộ `args.yaml`, `results.csv`, `labels.jpg`, tạo `run_env.json` & `results.png` vào `e2_yolo26n_1280/monitor/` (giữ nguyên `weights/last.pt`).
   - Sinh và kiểm tra trực quan 3 biểu đồ chuẩn báo cáo tại `modeling/experiments/comparison/plots/`.
   - Kiểm tra trực quan 6 ảnh Error Gallery của E2 trên Validation (phân tách rõ True FN/FP vs giới hạn `r=5px` trên bóng lớn vs nhiễu nhãn GT).
5. **Cập nhật tài liệu & Promote Model:** Cập nhật `modeling/docs/pipelines/{experiment,evaluation}.md`, `modeling/docs/REPORT.md` (v1.0.0), root `README.md`, và promote bản stripped checkpoint sang `modeling/models/final_e2_yolo26n_1280_ep28_best_ball.pt` + `model_metadata.json`.

## Modified Files

- `modeling/docs/pipelines/experiment.md`
- `modeling/docs/pipelines/evaluation.md`
- `modeling/docs/REPORT.md`
- `README.md`
- `.agents/logs/0003_eval_and_report.md`
- `.agents/knowledge_extraction/0003_e1_e2_benchmark_and_error_analysis.md`

## Deliverables

- **Validation & Test Artifacts:**
  - `modeling/experiments/runs/e1_yolo26n_640/val_eval/{metrics_summary.json, checkpoint_comparison.csv, ball_conf_sweep.csv, slice_metrics.csv, error_gallery/}`
  - `modeling/experiments/runs/e2_yolo26n_1280/monitor/{results.csv, args.yaml, labels.jpg, run_env.json, results.png}`
  - `modeling/experiments/runs/e2_yolo26n_1280/val_eval/{metrics_summary.json, checkpoint_comparison.csv, ball_conf_sweep.csv, slice_metrics.csv, error_gallery/}`
  - `modeling/experiments/runs/e2_yolo26n_1280/test_eval/{metrics_summary.json, checkpoint_comparison.csv, ball_conf_sweep.csv, slice_metrics.csv}`
- **Comparison Plots (tracked Git):**
  - `modeling/experiments/comparison/plots/01_training_curves_e1_vs_e2.png`
  - `modeling/experiments/comparison/plots/02_ablation_e0_e1_e2_vs_paper.png`
  - `modeling/experiments/comparison/plots/03_slice_improvement_e0_e1_e2.png`
- **Promoted Final Model (ignored Git):**
  - `modeling/models/final_e2_yolo26n_1280_ep28_best_ball.pt` (optimizer stripped)
  - `modeling/models/model_metadata.json`

## Test Result

- **Regression Unit Tests (`pytest modeling/tests/ -v -p no:cacheprovider`):** **18/18 PASSED** (`5.11s`).
- **Model Promotion & Resumability Verification:** `modeling/models/final_e2_yolo26n_1280_ep28_best_ball.pt` (`5.31 MB`, `optimizer=None`) + `model_metadata.json` verified; `e2_yolo26n_1280/weights/last.pt` (`15.06 MB`, `epoch=27` [0-indexed = Ep 28], `optimizer=OK`) untouched and 100% resumable.
- **Visual Plot & Artifact Verification:** Đã mở kiểm tra trực quan toàn bộ 4 biểu đồ (`results.png`, `01`–`03`) và 6 ảnh Error Gallery của E2, sửa sạch 2 lỗi chồng chữ trên biểu đồ `01` và `02`.
- **Resumability Integrity:** `e2_yolo26n_1280/weights/last.pt` giữ nguyên kích thước `15,796,451` bytes (optimizer + EMA chưa bị strip) để hỗ trợ `--resume`.

## Remaining Issues

- E2 mới dừng sớm ở Epoch 28/80 (chưa hạ LR sâu và chưa vào 10 epoch `close_mosaic`) — có thể chạy `--resume` sau báo cáo để lấy thêm gain.
- `heavy_or_inside_person` vẫn chiếm `51.0%` tổng FN của E2 (`293 / 574`), ưu tiên tiếp E2 resume → E5 (Augmentation) / E3 (P2).
- `modeling/docs/REPORT.docx` chưa được sinh lại từ `REPORT.md` (chỉ cập nhật bản Markdown chuẩn; có thể convert sang `.docx` nếu Kỹ sư cần nộp file Word).
