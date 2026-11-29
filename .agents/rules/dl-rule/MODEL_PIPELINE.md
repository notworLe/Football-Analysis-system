---
title: AI Development Pipeline
doc_type: Workflow
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-11-23
updated: 2026-11-29
version: 0.2.0
status: approved
---

# AI Development Pipeline

## Overview

This document describes the complete AI Development Pipeline used in the project.

The objective of this workflow is not only to train a model, but to guide the entire engineering lifecycle from business requirements to a deployable AI system.

The pipeline emphasizes:

- Requirement-driven development
- Evidence-based engineering
- Reuse of existing research and open-source projects
- Continuous experimentation
- Root-cause analysis
- Iterative model improvement

## Focus Areas

The pipeline focuses on clearly understanding and documenting:

- How data (e.g., images, tensors) flows through the pipeline
- How tensors change shape across stages
- How preprocessing affects the data
- How training and evaluation are performed
- How engineering documents support reproducibility
- How to choose appropriate baseline and pretrained models

## Global Constraints

- **No fabricated numbers:** Agent không được nói con số metric/benchmark cứng khi chưa chạy training hoặc evaluation thực tế.
- **Training ownership:** **Training chính (full training)** do **Kỹ sư chạy** (Agent chuẩn bị script, config và progress bar log, không tự chạy full training). Agent **được phép** chạy **Smoke Test** hoặc **Normal Test training ngắn** (1–2 batch / 1 epoch kiểm tra pipeline) theo [`TESTING.md`](TESTING.md).
- **No Test Set Leakage:** Mọi vòng lặp Error Analysis → chỉnh Hyperparameter / Model / Data Preprocessing **chỉ được làm trên tập Validation**. Tập **Test** chỉ chấm 1 lần cuối sau khi Validation đạt; không dùng Test set để tune.

---

# Architecture

```mermaid
flowchart TD
    A[Business Requirement] --> B[Problem Definition]
    B --> C[Project Reference]
    C -- Existing Solution --> D[Experiment Reference]
    C -- No Suitable Solution --> E[Model Design]
    D --> E
    E --> F[Data Collection]
    F --> G[Data Cleaning]
    G --> H[Exploratory Data Analysis]
    H --> I[Data Preprocessing]
    I --> J[Model Selection]
    J --> K[Training]
    K --> L[Evaluation on Validation]
    K --> M[Training Monitoring]
    L -- Pass --> N[Evaluation on Test]
    L -- Fail --> O[Error Analysis]
    N -- Pass --> T[Deployment]
    N -- Fail --> U[Shift / Leakage Audit]
    U --> F
    O --> P[Hyperparameter]
    P --> K
    O --> Q[Model]
    Q --> J
    O --> R[Data Preprocessing]
    R --> I
    O --> S[Dataset]
    S --> F
```

---

# Pipeline Layers

## 1. Business Requirement Layer
### Quy tắc
**Định nghĩa:** Business Requirement là quá trình thu thập, phân tích và xác nhận nhu cầu nghiệp vụ của các bên liên quan, nhằm hiểu bài toán thực tế trước khi chuyển thành bài toán AI.

**Contrainst:** Kỹ sư là người làm rõ layer này. Agent thúc ép kỹ sư điền đủ và làm rõ từng mục.  

**Success criteria:** Kỹ sư phải viết khung tựa như trên thì mới tiến hành các layer dưới.   

### Nội dung cần viết ra
**Nội dung giải thích:**
- Bối cảnh
- Các users liên quan (user của họ và chính họ, mọi người liên quan)
- quy trình hiện tại, 
- điều quan trọng nhất 
- các ngoại lệ
- Business objectives
- User pain points
- Họ cung cấp được gì cho mình 
- Mong muốn của họ

**Nội dung kỹ thuật:**
- Input: Các file nào.
- Ouput: Các file nào.

**Tham khảo:** 



---

## 2. Problem Definition Layer
### Quy tắc
**Define:** Sau các requirement, kỹ và agent cần nắm vấn đề thuộc những loại bài toán nào, nói rõ mục tiêu, input, output,....


**Constraint:** Agent và kỹ sư làm rõ.  


**Success criteria:** Làm rõ được task trong ML taks, có nhiều task thì ghi rõ từng task.

### Nội dung cần viết ra
**Nội dung báo cáo:**
- Tên đề tài: Công nghệ/hành động + bài toán + phạm vi.
- Hướng chính: Realtime / Tối ưu toàn cục / AI dự đoán / Tự động hoá.
- Input: Dữ lieu dạng gì ra sao
- Output: Dữ lieu dạng gì ra sao
- Target (Mục tiêu: Đầu ra cần đạt và mục tiêu đo lường dự kiến.)
- Dữ liệu: Nguồn, trường dữ liệu, quy mô dự kiến, quyền sử dụng, phương án thay thế.
- Scope: Phần bắt buộc và phần mở rộng
- Constraints: 
- Evaluation: Chỉ số, bộ tình huống, cách chia dữ liệu hoặc kịch bản mô phỏng.
- Kế hoạch và rủi ro: Phân công, mốc hoàn thành, phụ thuộc và cách xử lý.
- Sơ đồ: use case

**Nội dung kỹ thuật:**
 - Input: Các file nào.
 - Ouput: Các file nào.


### Thinking
Mục này hướng dẫn và ví dụ cho kỹ sư và agent. Không ghi mục này vào báo cáo

**Example:** Transform business requirements into a measurable AI problem.  

```text
User Requirement: Pressing
  ↓ AI Requirement
  - Player Tracking
  - Formation
  - Team Shape
  - Distance Matrix
```


---
## 3. Project Reference Layer
### Quy tắc
**Định nghĩa:** Agent tìm hiểu các dự án đã giải quyết đề task trên. Ghi tóm tắt cho kỹ sư.  

**Tham khảo:** Open-source repositories, Research papers, Existing models, diễn đàn, internet....

**ContrainstL**
Layer này là sự tham khảo dự án, không phải là kim nam châm chỉ hướng.

**Success criteria:** None

### Nội dung cần viết ra
**Nội dung báo cáo:** 
- Mỗi mục là 1 idea hay project chứa thông tin sau:
-- Task giải quyết.
-- Literature review
-- Cách làm, core idea
-- Result
-- Link


**Nội dung kỹ thuật:**
- Input: Các file nào.
- Ouput: Các file nào.



### Decision

- **Existing solution** → Layer 4 (Experiment Reference)
- **No suitable solution** → Layer 5 (AI module Design)




---

## 4. Experiment Reference Layer
### Quy tắc
Lúc này mới bắt đầu chạy.

**Mục tiêu là:** "Liệu project này có thực sự đáp ứng yêu cầu của mình không?"

Các hoạt động:
- Clone repo
- Build environment
- Download checkpoint
- Download dataset
- Chạy inference
- Chạy evaluation
- Nếu cần thì reproduce training

### Nội dung cần viết ra

**Nội dung kỹ thuật:**
- Input: Các file nào.
- Ouput: Các file nào.



---
## 5. 

Tạm trống

---
## 6. Data Engineering Layer
### Quy tắc
**Define:** This layer prepares high-quality data for training.

### Nội dung cần viết ra
**Nội dung báo cáo:** 
- Sơ đồ cho tổng thể các module dưới


**Nội dung kỹ thuật:**
- Input: Các file nào.
- Ouput: Các file nào.


### 6.1 Data Collection

### Nội dung cần viết ra
**Nội dung báo cáo:** 
- Tham thập nguồn nào.
- Lưu ở đâu: database hay folder.  


**Nội dung kỹ thuật:**
- Input: Các file nào.
- Ouput: Các file nào.


---
### 6.2 Data Cleaning


### Nội dung cần viết ra
**Nội dung báo cáo:** 
- các loại xử lý


**Nội dung kỹ thuật:**
- Input: Các file nào.
- Ouput: Các file nào.

Remove:

- Corrupted data
- Duplicate samples
- Incorrect labels
- Missing values

- **Input:** Raw Dataset (`data/raw/`).
- **Output:** Clean / Interim Dataset (`data/interim/`).
- **Description:** Tóm tắt số mẫu bị loại và tiêu chí làm sạch.

---

### 6.3 Exploratory Data Analysis (EDA)

Analyze:

- Distribution
- Class imbalance
- Bias
- Outliers
- Dataset statistics

- **Input:** Clean / Interim Dataset (`data/interim/`).
- **Output:** EDA Report.
- **Description:** Tóm tắt phát hiện chính từ phân tích dữ liệu.

---

### 6.4 Data Preprocessing

Prepare data for training (e.g., Resize, Normalize, Tokenization, Augmentation, Feature Engineering, Train/Val/Test split chống data leakage).

- **Input:** Clean / Interim Dataset + EDA findings.
- **Output:** Training-ready Dataset (`data/processed/`).
- **Description:** Tóm tắt pipeline tiền xử lý và chiến lược chia tập.

---

## 7. Model Engineering Layer

### 7.1 Model Selection
Xem xét dataset EDA như vậy mọi backbone, pretrained có phù hợp, bị gap scale, bị data leakage không.  
Choose Baseline: giải thích tại sao chọn baseline như vậy.  
Backbone: mục đích gì hợp với dữ lieu không, gap shift domain không.
Loss: what, tại sao chọn loại này, which (thư viện nào hỗ trợ)
Optimizer: what, tại sao chọn loại này, which (thư viện nào hỗ trợ)
Scheduler.what, tại sao chọn loại này, which (thư viện nào hỗ trợ)

- **Input:** Training-ready Dataset, model specs (`docs/pipelines/models/`), constraints.
- **Output:** Training Configuration (`configs/`).
- **Description:** Lý do chọn baseline và cấu hình huấn luyện ban đầu.

---

### 7.2 Training

> **Constraint:** Training chính (full training) do **Kỹ sư chạy** (có progress bar log và hỗ trợ resume). Agent chỉ chạy Smoke Test hoặc Normal Test training ngắn để verify pipeline theo [`TESTING.md`](TESTING.md).

Train the model and monitor:

- Loss
- Accuracy / task metrics
- GPU utilization
- Learning rate

- **Input:** Training Configuration (`configs/`) + Training-ready Dataset (`data/processed/`).
- **Output:** Candidate Model (`experiments/runs/<run_name>/weights/`).
- **Description:** Tóm tắt lệnh chạy, phần cứng và cấu hình đã dùng.

---

### 7.3 Training Monitoring

Monitor Train Loss, Validation Loss, Learning Rate, GPU Memory, Throughput to detect training issues early.

- **Input:** Training logs / curves (`experiments/runs/<run_name>/monitor/`).
- **Output:** Monitoring summary / plots.
- **Description:** Ghi nhận xu hướng hội tụ hoặc dấu hiệu bất thường (overfit, NaN, bottleneck).

---

### 7.4 Experiments Management

Thử nghiệm các cấu hình tham số cải tiến so với baseline hoặc hướng tới mục tiêu mong muốn. Mỗi run lưu tách biệt tại `experiments/runs/<run_name>/`:

```text
experiments/runs/<run_name>/
├── monitor/      # Log loss, metric, biểu đồ quan sát quá trình train
├── val_eval/     # Kết quả evaluate trên tập validation với best weight
└── weights/      # Checkpoint best và last (hỗ trợ resume)
```

- Tổng hợp so sánh các run tại `docs/pipelines/experiment.md`.

---

## 8. Evaluation Layer

### 8.1 Evaluation on Validation

Evaluate candidate model performance on the **validation dataset** to compare runs and guide improvements.

Metrics may include: Accuracy, Precision, Recall, F1-score, mAP, IoU.

- **Input:** Validation dataset (`data/processed/`) + `best` checkpoint (`experiments/runs/<run_name>/weights/`).
- **Output:**
  - Per-class Precision / Recall / F1
  - Confusion matrix
  - Validation monitoring & metrics (`experiments/runs/<run_name>/val_eval/`, tổng hợp tại `docs/pipelines/evaluation.md`)
- **Tiêu chí đánh giá:** Đối chiếu với Acceptance Criteria đã chốt ở Layer 2 (`Problem Definition`) và `TASK.md`.
- **Decision:**
  - **Pass** → 8.2 Evaluation on Test
  - **Fail** → Layer 9 (Error Analysis & Continuous Improvement)

---

### 8.2 Evaluation on Test

Final unbiased evaluation on the **held-out test dataset** (chỉ chạy **sau khi Validation đã Pass**).

Metrics may include: Accuracy, Precision, Recall, F1-score, mAP, IoU.

- **Input:** Held-out test dataset (`data/processed/`) + validated `best` checkpoint.
- **Output:**
  - Per-class Precision / Recall / F1
  - Confusion matrix
  - Final evaluation report (`docs/pipelines/evaluation.md`)
- **Tiêu chí đánh giá:** Đạt Acceptance Criteria và không sụt giảm bất thường so với kết quả trên Validation.
- **Decision:**
  - **Pass** → Promote best checkpoint vào `models/` → Layer 10 (Deployment)
  - **Fail** → **Shift / Leakage Audit** (kiểm tra lệch phân bố hoặc data leakage giữa Train/Val/Test và quay lại Data Collection/Split — **không** lặp lại tune hyperparameter trực tiếp theo Test set)

---

## 9. Continuous Improvement Layer

When **Validation evaluation** fails, the goal is **not simply retraining**. Identify the root cause on Validation and return to the correct stage.

### Error Analysis

Determine why the model failed. Possible causes:

- Dataset quality
- Data preprocessing
- Model architecture
- Hyperparameters
- Wrong problem formulation

#### Hyperparameter Issue → Return to Training

Examples: Learning Rate, Batch Size, Epoch, Scheduler.

- **Input:** Validation metrics, training curves (`monitor/`), current config (`configs/`).
- **Output:** Updated hyperparameter config + hypothesis for next run.

#### Model Issue → Return to Model Selection

Examples: Backbone, Architecture, Loss Function.

- **Input:** Validation error patterns, baseline vs candidate comparison.
- **Output:** Updated model/loss choice + updated spec (`docs/pipelines/models/`).

#### Data Issue → Return to Data Collection or Data Preprocessing

Examples: Missing data, Class imbalance, Label errors, Weak augmentation.

- **Input:** Validation error gallery, confusion matrix, EDA report.
- **Output:** Data cleaning / augmentation / collection action plan.

### Error Analysis Template — Classification

| Bước | Làm gì | Câu hỏi trả lời |
| :--- | :--- | :--- |
| 1 | Per-class metrics + confusion matrix | Lỗi ở đâu? |
| 2 | Error gallery (chia theo confidence) | Lỗi trông như thế nào? |
| 3 | Gán nhãn nguyên nhân và đếm tỷ lệ | Nguyên nhân nào chiếm bao nhiêu %? |
| 4 | Slice analysis (tùy chọn) | Lỗi có tăng theo thuộc tính nào không (ảnh tối, vật nhỏ, nền phức tạp, nguồn dữ liệu)? |
| 5 | Giả thuyết → sửa → đo lại trên Validation | Sửa đúng nguyên nhân thì lỗi có giảm không? |

---

## 10. Deployment Layer

Deploy the validated model into production.

Deployment itself belongs to a separate engineering workflow: [`DEPLOY_MODEL.md`](DEPLOY_MODEL.md).

Typical deployment includes: Model Export, Model Optimization, Packaging, Model Serving, Production Monitoring, Feedback Collection, Continuous Retraining.

- **Input:** Promoted `best` checkpoint (`models/`), preprocessing config, final test report (`docs/pipelines/evaluation.md`).
- **Output:** Deployed inference service + deployment doc (`docs/pipelines/deploy.md`).

---

# Documentation Output

Write project-specific modeling pipeline documentation under `docs/pipelines/`:

- `docs/pipelines/pipeline_overall.md` — tổng quan pipeline & đặc tả bài toán
- `docs/pipelines/models/` — đặc tả kiến trúc từng model
- `docs/pipelines/experiment.md` — tổng hợp các thí nghiệm & so sánh runs
- `docs/pipelines/evaluation.md` — báo cáo đánh giá Validation & Test
- `docs/pipelines/deploy.md` — tài liệu triển khai (theo [`DEPLOY_MODEL.md`](DEPLOY_MODEL.md))

