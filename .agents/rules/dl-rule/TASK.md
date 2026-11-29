---
title: Task Definition
doc_type: Template
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-11-23
updated: 2026-11-29
version: 0.2.0
status: approved
---

# Task

ENGINEER and AGENT write, track at `.agents/tasks/<task_name>/task.md`.

## Abstract

Standard ML/DL task template for engineers to specify problems clearly before planning and implementation.

> **Rule:** AGENT MUST NOTIFY the engineer if a task is assigned without following this template or is missing required sections.

---

## Task Metadata

- **Name:** `<task_name>`
- **Status:** `Draft | In Progress | Done`
- **Owner:** `<engineer>`
- **Pipeline:** `MODEL_PIPELINE.md` *(hoặc `DEPLOY_MODEL.md`)*
- **Version:** `<version>`
- **Priority:** `High | Medium | Low`

---

## Objective

Mục tiêu cốt lõi của task (xem mỗi task/bài thực hành như một dự án AI thu nhỏ, đi qua đúng các lớp cần thiết của pipeline trong phạm vi vừa đủ).

---

## Background

Bối cảnh của vấn đề và lý do cần thực hiện (tham chiếu `MODEL_PIPELINE.md` hoặc `DEPLOY_MODEL.md`).

---

## Inputs

Ghi rõ các tài nguyên đầu vào được cung cấp:

- **Dataset:** `<nguồn, đường dẫn, quy mô>`
- **Input sample:** `<shape, định dạng, đặc trưng>`
- **Target:** `<nhãn / biến mục tiêu>`
- **Models / Baselines:** `<ví dụ: baseline scratch, pretrained backbones...>`
- **Source code / Documents:** `<đường dẫn file liên quan>`

---

## Business Requirement

`<Mô tả yêu cầu nghiệp vụ / mục tiêu sử dụng thực tế>`

---

## Problem Definition

- **Task:**
- **Input:**
- **Output:**
- **Target:**
- **Scope:**
- **Constraints:**
- **Evaluation Metric:**
- **Acceptance Criteria:**

---

## Requirements

*(Giữ các mục phù hợp với task, bỏ hoặc đánh dấu N/A mục không áp dụng.)*

### Documentation

Thiết kế và tài liệu hóa pipeline theo `MODEL_PIPELINE.md` (hoặc `DEPLOY_MODEL.md`), giải thích rõ:

- Data flow & tensor shapes
- Preprocessing
- Model architecture
- Training & evaluation pipeline

### Implementation

Các thành phần cần cài đặt (đặt core logic trong `src/`, CLI entrypoint trong `scripts/`):

- Dataset loading & preprocessing
- DataLoader
- Baseline & candidate models
- Training, evaluation, inference pipelines
- Model saving / loading & resume checkpointing

### Experiment

Các thí nghiệm cần chạy và ghi nhận đầy đủ (ví dụ: learning rate, optimizer, batch size, epochs, architecture/backbone, augmentation).

### Visualization

Các biểu đồ/hình ảnh cần xuất (ví dụ: loss/metric curves, confusion matrix, error gallery / predicted vs actual).

### Analysis

So sánh giữa các run/mô hình (ví dụ: baseline vs candidate, scratch vs transfer/fine-tune) theo tốc độ hội tụ, độ ổn định, overfitting, số tham số, thời gian train, ưu/nhược điểm.

### Task Breakdown (Tùy chọn)

| ID | Task | Pipeline Layer | Output |
| :--- | :--- | :--- | :--- |
| T1 | `<mô tả bước 1>` | `<layer>` | `<output>` |
| T2 | `<mô tả bước 2>` | `<layer>` | `<output>` |

---

## Evaluation

- Mô hình chính được chọn dựa trên **metric tốt nhất trên tập Validation**.
- Tập **Test** chỉ được đánh giá **1 lần duy nhất sau khi chọn mô hình** (không tune theo Test).

---

## Deliverables

- **Documentation:** `docs/pipelines/pipeline_overall.md`, `docs/pipelines/models/`, `docs/pipelines/experiment.md`, `docs/pipelines/evaluation.md` *(và `deploy.md` nếu có deploy)*
- **Source & Scripts:** core modules trong `src/`; CLI scripts trong `scripts/` (`train.py`, `evaluate.py`, `inference.py`, ...)
- **Notebook (nếu cần):** `experiments/`
- **Artifacts:** runs & checkpoints tại `experiments/runs/<run_name>/`, biểu đồ đánh giá & confusion matrix

---

## Acceptance Criteria

Điều kiện hoàn thành task (ví dụ):

- Toàn bộ pipeline được tài liệu hóa rõ ràng, giải thích đầy đủ tensor shapes
- Smoke Test và Normal Test pass; scripts train/evaluate/inference chạy ổn định
- Kết quả thí nghiệm tái lập được (reproducible)
- Đạt ngưỡng metric mục tiêu đã chốt ở `Problem Definition`
- Báo cáo rõ ràng, có bằng chứng số liệu thực tế

---

## Constraints

- **Training ownership:** Full training do kỹ sư chạy (có progress bar log); Agent chỉ chạy Smoke Test hoặc Normal Test training ngắn để xác minh pipeline.
- **No test leakage:** Không tune hyperparameter hay chọn model dựa trên tập Test.
- **No fabricated numbers:** Không ghi con số metric cứng khi chưa chạy thực tế.
- **Repository boundaries:** Tuân thủ cấu trúc `src/`, `scripts/`, `configs/`, `experiments/`, `models/` trong `PROJECT_RULE.md`.
- **Task-specific constraints:** `<ví dụ: không đổi API, giới hạn thư viện được cài, không sửa module X>`

---

## References

AI phải đọc trước khi lập Plan:

- [`PROJECT_RULE.md`](PROJECT_RULE.md)
- [`MODEL_PIPELINE.md`](MODEL_PIPELINE.md) *(hoặc [`DEPLOY_MODEL.md`](DEPLOY_MODEL.md) nếu là task deploy)*
- `README.md` của dự án

---

## Assumptions

Nếu thiếu thông tin hoặc cần đề xuất giá trị mặc định (epochs, optimizer, lr, freeze/unfreeze strategy...), AI phải liệt kê rõ:

- Assumption 1
- Assumption 2

và yêu cầu kỹ sư xác nhận trước khi thực thi.

---

## Validation Checklist

- [ ] Đã đọc Project Rules (`PROJECT_RULE.md`)
- [ ] Đã hiểu Objective và Business Requirement
- [ ] Inputs đầy đủ
- [ ] Acceptance Criteria và Constraints rõ ràng
- [ ] Không còn ambiguity

Nếu còn mục chưa check được:

```text
=> STOP
=> hỏi kỹ sư xác nhận trước khi sang bước Planning.
```
