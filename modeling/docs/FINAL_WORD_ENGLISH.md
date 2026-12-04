MINISTRY OF CONSTRUCTION  
HO CHI MINH CITY UNIVERSITY OF TRANSPORT

![Ho Chi Minh City University of Transport Logo](figures_en/00_uth_logo.png)

**Topic:** Object Detection  
**Team:** Group 8  
**Project Title:** Building a Football Match Analysis System from Broadcast Video Using Computer Vision; Minimum Requirement: Player and Ball Object Detection Model  
**Supervisor:** Ph.D. Nguyễn Thị Khánh Tiên

### Team Members

| Student Name | Student ID | Contribution (%) | Completion (%) |
| :--- | :---: | :---: | :---: |
| Lê Đức Huy | 075205009693 | 48 | 100 |
| Trần Nguyễn Minh Quân | 079206002578 | 15 | 90 |
| Võ Hoàng Kim Ngân | 077306006999 | 4 | 70 |
| Hồ Đại Dương | 080206002840 | 15 | 90 |
| Tô Minh Tú | 091206016791 | 6 | 100 |
| Trương Công Tài | 077206011468 | 6 | 80 |
| Quách Khả Duy | 079206025940 | 6 | 90 |

---

# Acknowledgments

During the course of completing this Deep Learning course report on the topic *"Building a Football Match Analysis System from Broadcast Video Using Computer Vision; Minimum Requirement: Player and Ball Object Detection Model"*, our group received invaluable guidance and support.

First and foremost, we would like to express our sincere gratitude to our instructor, Ph.D. Nguyễn Thị Khánh Tiên, for imparting foundational knowledge, guiding our research methodology, and providing numerous constructive comments that helped us refine this project.

We would also like to thank the Faculty of Information Technology, Ho Chi Minh City University of Transport (UTH), for providing a supportive learning and research environment throughout the course.

In addition, we thank the authors of the benchmark datasets and related studies for making valuable resources publicly available, which greatly supported our model design, training, and evaluation.

Given our limited time and research experience, this report may inevitably contain shortcomings. We warmly welcome feedback from our instructor so that we can continue improving this work in the future.

We sincerely thank you!

---

# Abstract

- **Context & Problem:** Manual football video analysis is highly time-consuming; the mandatory foundational step is accurately detecting players (`person`) and the ball (`ball`). Among these, the ball is extremely small (median `16.8 px`), subject to motion blur, and `47.3%` of ball instances have bounding-box overlap with players.
- **Data & Methodology:** Using the standard `SoccerNet_v3_H250` dataset (`19,786` images, `399` matches, split strictly by match with `0` leakage), we conducted an in-depth data audit and exploratory data analysis (EDA), removed `10` exact content-duplicate images from the training set (`14,358` images), and executed a controlled iterative training loop for the full `80` epochs on the **YOLO26n** architecture (`2.39M` parameters after batch-normalization fusion, NMS-free architecture, general-purpose pretraining on Objects365 and COCO, Small-Target-Aware Label Assignment STAL, MuSGD optimizer, nominal batch size `64`). After analyzing convergence and selecting **Checkpoint Milestone 50 (Epoch 51 in 1-based indexing)**, we evaluated 8 training-free inference-time optimization strategies on the Validation set (selecting **3-View Multi-Scale WBF TTA**), performed a label-conflict audit across `14,358` training images, and built a **temporal video tracking** prototype (ByteTrack + Kalman Filter & `1–5` frame interpolation) for video sequences.
- **Key Results:** The Held-Out Test set (`2,692` images) was completely isolated from every model-selection, checkpoint-selection, and threshold-selection decision (`0%` model-selection leakage).
  - *On the Validation set (`2,726` images):* The final locked configuration **E2 (Milestone 50 + 3-View WBF TTA)** achieves `Ball AP@0.5 = 0.6742`, `Ball COCO mAP = 0.3397`, and `Ball Center Recall (r = 5 px) = 77.78%` (`F1 = 0.8184`), substantially outperforming the zero-shot baseline **E0** (`0.1843` / `23.08%`) and the `640` fine-tuned model **E1** (`0.4816` / `57.14%`), with a modest trade-off in false-positive rate on ball-free images (`0.1985` vs. `0.1317` for E1, still within the `≤ 0.25` constraint).
  - *On the Held-Out Test set (`2,692` images, with the final configuration evaluated at the locked threshold `0.20` from Validation; Test was never used for model selection or threshold tuning):* Achieves **`Ball AP@0.5 = 0.6660`**, **`Ball AP11 = 0.6576`**, **`Ball COCO mAP = 0.3091`**, **`Ball Center Recall (r = 5 px) = 78.27%`** (`F1 = 81.50%`; at `r = 10 px`, `81.50%` Recall / `84.86%` F1), **`Person AP@0.5 = 0.9728`**, **`Person AP11 = 0.9058`**, **`Person COCO mAP = 0.7254`**, **`0-Ball FP/img = 0.1884`**, and **`Overall mAP@0.5 = 0.8194`** — surpassing the strongest **YOLOv8n** at `1200` benchmark of Moutselos & Maglogiannis (2023) [1] (`Ball AP11 = 0.5361`, `COCO mAP = 0.2362`, `Recall r = 5 px = 70.7%`, `Person COCO mAP = 0.7025`) across all `ball` metrics and `Person COCO mAP` (tying at the saturation ceiling `Person AP11 = 0.9058`; note that the final configuration uses 3-pass offline inference at `~93–100 ms/image` and Objects365 + COCO pretraining). Single-pass inference at `1408`/`1536` for the detector alone reaches **`~24–30 FPS`** (excluding tracking and video decoding overhead).

**Keywords:** *Object Detection, Football Analysis, Small Object Detection, YOLO26, Weighted Boxes Fusion, Test-Time Augmentation, ByteTrack, Kalman Filter, SoccerNet_v3_H250, Deep Learning.*

---

# List of Abbreviations

| Abbreviation | Full Term |
| :--- | :--- |
| AI / CV / DL | Artificial Intelligence / Computer Vision / Deep Learning |
| AP / AP11 / mAP | Average Precision / 11-point AP (IoU > 0.5) / mean Average Precision |
| AMP | Automatic Mixed Precision (FP16/FP32 mixed precision) |
| EDA | Exploratory Data Analysis |
| FPN | Feature Pyramid Network (feature levels P2, P3, P4, P5) |
| FPS | Frames Per Second |
| FN / FP / TP | False Negative / False Positive / True Positive |
| GT | Ground Truth |
| IoA / IoU | Intersection over Area / Intersection over Union |
| NBS | Nominal Batch Size (effective batch size of 64 for gradient accumulation) |
| NMS | Non-Maximum Suppression |
| SAHI | Slicing Aided Hyper Inference (overlapping-tile inference for high-resolution images) |
| STAL | Small-Target-Aware Label Assignment (in YOLO26) |
| TTA | Test-Time Augmentation (multi-view augmentation at inference time) |
| WBF | Weighted Boxes Fusion (confidence-weighted bounding box fusion) |

---

# CHAPTER 1: BUSINESS REQUIREMENT & PROBLEM DEFINITION

## 1.1 Business Requirement

### Concept and Role
Business Requirement is the process of gathering, analyzing, and validating stakeholder business needs in order to clearly understand the real-world problem before formulating it as an artificial intelligence problem.

### Business Context
Coaches and match analysts must break down match footage after each round to extract tactical insights; according to a real-world workflow study in the Finnish First Division [14], manual video breakdown and event tagging take many hours per match.

### Current Workflow
Match recording → manual clip cutting and tagging → tactical annotation drawing → team presentation (repeating on a weekly cycle).

### Target Users and Current Pain Points
- **Target Users:** Coaches, video analysts, players, and club management.
- **Pain Points:** Manual tagging is time-consuming; commercial solutions (Hudl, Catapult, Veo) are expensive; automated spatial coordinate data is lacking; existing tools are fragmented.
- **Core Priorities & Real-World Exceptions:** Knowing accurately who is where and where the ball is in every frame; practical exceptions include extremely small balls, fast ball trajectories, motion blur, player occlusion, tightly crowded players, varied camera angles (*live* broadcast vs. *replay*), and mixed resolutions (`720p`/`1080p`).

### Desired Outcome
Build a low-cost automated football match analysis assistance system (strictly supporting decision-making, not replacing coaches), using the provided `SoccerNet_v3_H250` dataset as input.

---

## 1.2 Problem Definition

### Project Title
Building a Football Match Analysis System from Broadcast Video Using Computer Vision; Minimum Requirement: Player and Ball Object Detection Model.

### Primary Research Direction
Automation (*offline processing* on broadcast videos/frames at maximum accuracy using 3-View WBF TTA at `~10.8 FPS`), paired with a lightweight single-pass inference profile (`1408`/`1536`) reaching **`~24–30 FPS` for the detector alone** (excluding tracking and video decoding/encoding overhead) as a foundation for near-real-time video tracking expansion.

### Problem Decomposition

| No. | Task | Input | Output | Requirement Level |
| :---: | :--- | :--- | :--- | :---: |
| 1 | Object detection | RGB image | Bounding boxes + class + confidence | Mandatory |
| 2 | Multi-object tracking | Frame sequence | Persistent player IDs & continuous ball trajectory | Extended *(scenario-verified prototype)* |
| 3 | Team assignment | Player image crops | Team labels | Extended |
| 4 | Pitch mapping | Frame + pitch keypoints | Coordinates on pitch map | Extended |
| 5 | Analytics | Coordinates + IDs + teams | Distance covered, speed, formations | Extended |

![Task progression workflow in the football analysis system](figures_en/ch1_fig1_task_flow.png)

*Figure 1.1: Task progression workflow from object detection (mandatory) to temporal tracking and tactical analytics (extended).*

- **Input:** RGB images / video frames at `1280×720` or `1920×1080` resolution.
- **Output:** Prediction set of the form $[x_1, y_1, x_2, y_2, c \in \{\text{ball}, \text{person}\}, s]$ (accompanied by track IDs and trajectory states when operating on video sequences).

### Objectives and Evaluation Criteria
- **Overall Objective:** Lay the foundation for an automated football match analysis system from broadcast video.
- **Minimum Mandatory Objective (Task 1):** Train a model that accurately detects both `ball` and `person`, with `ball` as the decisive class.
- **Quantitative Evaluation Criteria (strictly separated by dataset split):**
  1. *On the Validation set (`2,726` images):* Clearly outperform the zero-shot baseline E0 (`Ball AP@0.5 = 0.1843`, `Center r = 5 px Recall = 23.08%`, `Person AP@0.5 = 0.8607`) while controlling the false-positive rate on ball-free images (`0-ball FP/img ≤ 0.25`).
  2. *On the Held-Out Test set (`2,692` images):* Match or surpass the strongest benchmark of the reference paper Moutselos & Maglogiannis (2023) — `YOLOv8n` at `1200` resolution (`Ball AP11 ≥ 0.5361`, `Ball COCO mAP ≥ 0.2362`, `Ball Center r = 5 px Recall ≥ 0.707`, `Person COCO mAP ≥ 0.7025`).
  3. *Evaluation Discipline:* Strictly separate Validation and Held-Out Test (never using the Test set for model selection, checkpoint selection, or confidence threshold selection), supported by slice-based error analysis and reproducible inference visualizations.

### Scope of Implementation

| No. | Task | Scope | Status |
| :---: | :--- | :---: | :--- |
| 1 | Object detection (`ball`, `person`) | Mandatory | Completed full 80 epochs + inference optimization |
| 2 | Multi-object tracking (Video) | Extended | Built ByteTrack + Ball Kalman & 1–5 frame interpolation prototype *(MOT not yet evaluated on ID-labeled video dataset)* |
| 3 | Team assignment | Extended | Future work |
| 4 | Pitch mapping | Extended | Future work |
| 5 | Analytics | Extended | Future work |

### Deliverables
- Final locked E2 model weights (`YOLO26n` Milestone 50 / Epoch 51, `5.30 MB` size) along with inference configuration parameters for two operating profiles (maximum-accuracy offline mode and high-speed single-pass video mode).
- Standardized deep learning pipeline (data auditing and deduplication, controlled iterative training, ball-prioritized checkpoint selection, inference-time optimization, per-class evaluation, label-conflict auditing, and video temporal tracking prototype).
- Illustrative sample dataset accompanied by EDA figures, 80-epoch convergence monitoring plots, inference strategy comparisons, benchmark comparisons, and diagnostic galleries (*Error Gallery* + *Label Audit Gallery*).
- Comprehensive experimental analysis report, model evaluation documentation, and visual inference demonstrations on images and videos.

### Constraints and Risks
- **Constraints:** Use only publicly available general-purpose pretrained weights of the architecture (Objects365 + COCO for YOLO26; no third-party football-specific weights); do not tune hyperparameters or select thresholds on the Test set; comply with the `CC BY 4.0` dataset license; ensure feasible training and stable full inference on a consumer **`8 GB VRAM`** GPU (the later stage of E2 training from Epochs 48–80 was accelerated on a server `A100 40 GB` GPU with the identical effective batch size `64` to shorten experimental turnaround).
- **Key Risks and Mitigation Strategies:** Scope creep across too many tasks, severely downscaled balls at `640` resolution, match-level leakage across splits, saturation and mild localization overfitting during extended training (`> 65` epochs), annotation noise in the source dataset, merging distinct human roles into a single `person` class, and single-frame false positives on ball-free frames.

---

# CHAPTER 2: THEORETICAL BACKGROUND AND RELATED WORK

## 2.1 Object Detection Problem and Challenges

**Object Detection** simultaneously localizes and classifies every target object in an input RGB image as $[x_1, y_1, x_2, y_2, c, s]$, where $(x_1, y_1, x_2, y_2)$ denotes the bounding box, $c \in \{\text{ball}, \text{person}\}$ is the class label, and $s \in [0, 1]$ is the confidence score. Modern object detection comprises three primary architectural families: **Two-stage** detectors (such as Faster R-CNN, which separate region proposal from classification and incur higher latency), **One-stage CNN** detectors (the YOLO family, predicting directly in a single forward pass across three blocks: **Backbone**, **FPN/PAN Neck**, and **Detection Head**), and **Real-Time End-to-End Transformers** (such as RT-DETR [10] and RF-DETR [11], which employ object-query decoders to replace NMS).

**The Stride Bottleneck in Small Object Detection:** Standard detectors predict across three feature levels: `P3 (stride 8)`, `P4 (stride 16)`, and `P5 (stride 32)`. When the ball shrinks below **`8 px`** after aspect-ratio-preserving resizing (*letterbox resize*), the target becomes smaller than a single grid cell of `P3`, causing its visual features to blend into the grass background or players' boots — this is the direct motivation for increasing input resolution (`640 → 1280`) before considering adding a `P2 (stride 4)` head. For the training strategy, this project applies **Transfer Learning (Fine-tuning)** starting from general-purpose pretrained **YOLO26** weights (large-scale pretraining on **Objects365** followed by **COCO** fine-tuning [9], which already include `person` and `sports ball`) to bridge the *domain gap* to long-shot broadcast football frames rich in *motion blur* and occlusion.

---

## 2.2 YOLO26 Architecture, Inference Optimization, and Temporal Tracking

This project adopts **`YOLO26n`** [9] (`2.39M` parameters after batch-normalization fusion, `5.4 GFLOPs`) due to three mechanisms well-suited to player and ball detection (**Figure 2.1**):

- **End-to-End Inference Without Post-Processing NMS:** Traditional NMS depends on fixed overlap thresholds and introduces variable latency in crowded scenes. YOLO26 employs **Dual-Label Assignment**, combining two branches in the loss function: an auxiliary *one-to-many* training branch (selecting up to `10` candidates) to enrich gradient signals during training, and a *one-to-one* branch (selecting `1` candidate) that directly outputs a single box per object at inference time without post-processing NMS; it also removes DFL distribution regression and directly optimizes localization loss (CIoU + L1) and classification loss (BCE).
- **STAL (*Small-Target-Aware Label Assignment*) [9]:** To address the lack of positive candidates during dynamic label assignment for tiny targets (smaller than the base `8 px` stride of `P3`), the standard YOLO26 STAL implementation (3 stride levels `8, 16, 32`) temporarily raises any ground-truth box side smaller than `16 px` (or `8 px` when a `P2` head is present) to the corresponding floor threshold during positive candidate selection, while keeping the original ground-truth box unchanged for regression loss computation.
- **`MuSGD` Optimizer [9] & Gradient Accumulation:** `MuSGD` combines *Muon*-style orthogonalized updates (for 2D weight matrices) with *SGD*. When lowering the physical batch size at `1280` resolution under the `8 GB VRAM` constraint, fixing the effective batch size (*nominal batch size*) at `64` preserves consistent gradient update scale across all experiments.

To overcome remaining bottlenecks after single-frame convergence, the project introduces two sequential deep learning stages:
- **Training-Free Inference-Time Optimization:** Systematically evaluates higher inference resolutions (`1408`/`1536`), **TTA combined with class-wise Weighted Boxes Fusion (WBF)** [6] (fusing only boxes of the same label — `ball` with `ball`, `person` with `person` — across 3 views: original, horizontally flipped, and upscaled, while automatically down-weighting false positives that appear in only a single view), and **SAHI** [8] (slicing `1080p` frames into overlapping tiles combined with full-frame inference to preserve large objects).
- **Temporal Tracking for Video:** Combines **ByteTrack** [7] (two-stage association matching high-confidence detections first and low-confidence detections second for active tracks to preserve player IDs across occlusion) with a **2D Kalman Filter** [12] and short-horizon Hermite interpolation (`1–5` frames) for the ball to filter single-frame false positives and bridge brief occlusion gaps.

![Figure 2.1: One-Stage NMS-Free architecture of YOLO26n and the P3 stride (8 px) bottleneck between 640 and 1280.](figures_en/ch2_fig1_yolo26_stride_stal.png)

*Figure 2.1: (a) One-Stage NMS-Free architecture of YOLO26n combining STAL and Dual-Label Assignment; (b) The `P3 = 8 px` stride bottleneck at `640` versus `1280`.*

---

## 2.3 Evaluation Metrics

Because of the substantial scale disparity between `person` and `ball`, all metrics are computed **separately per class** under independent single-frame inference:

1. **IoU, Precision, Recall, F1, and AP:** With $\text{IoU} = |B_p \cap B_{gt}| / |B_p \cup B_{gt}|$, at a given confidence threshold:
   $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_1 = \frac{2PR}{P + R}$$
   The area under the Precision–Recall curve is measured under two standards: **`AP@0.5` / `AP@0.5:0.95` (COCO all-point interpolated integration)** to measure bounding-box tightness, and **`AP11` (11-point Recall average over $\{0.0, 0.1, \dots, 1.0\}$ at $\text{IoU} > 0.5$)** for metric-definition parity with the reference paper. Note an inherent mathematical property of `AP11`: for an easy class like `person` whose maximum Recall approaches but stays below `1.0` (around `0.96–0.98`), the 11th recall point at $r = 1.0$ always equals `0`, creating a **hard saturation ceiling of $10/11 \approx 0.9091$**; consequently, `Person AP11` saturates near `~0.906` — roughly `~0.067` lower than `Person AP@0.5` (`~0.973`) — whereas `ball` has a lower maximum Recall and therefore exhibits a much smaller gap between the two standards (`~0.008`).
2. **Ball-Specific Metrics (`Center-Distance` & `0-Ball FP/img`):** A ball prediction is counted as a match if the center distance satisfies $d = \sqrt{(x_p - x_{gt})^2 + (y_p - y_{gt})^2} \le r$ (with $r \in \{5, 10\}\text{ px}$). As illustrated in **Figure 2.2**, for small long-shot balls (`10–16 px`), `r = 5 px` closely reflects localization quality needed for *tracking*; conversely, for large close-up balls (`50–200 px`), `r = 5 px` can penalize boxes with `IoU > 0.80` and must therefore be reported alongside `AP`. In addition, **`0-Ball FP/img`** measures the average false-positive count across the `21.7%` ball-free frames to guard against ball hallucinations.
3. **Inference Efficiency:** Measures average GPU inference latency, end-to-end per-frame processing time (mean and 95th percentile), and throughput $\text{FPS} = 1000 / \text{total frame time (ms)}$.

![Figure 2.2: Comparison of IoU and center-distance (r = 5 px) criteria on a small long-shot ball and a large close-up ball.](figures_en/ch2_fig2_iou_vs_center_distance.png)

*Figure 2.2: (a) A small `12×12 px` ball shifted by `3.6 px` drops to `IoU = 0.45` yet still passes center matching `≤ 5 px`; (b) A large close-up `140×140 px` ball fits tightly (`IoU = 0.87`) yet misses `r = 5 px` due to a `7.2 px` center offset.*

---

## 2.4 Related Work

- **SoccerNet-v3 (Cioppa et al., 2022) [3]:** Source dataset comprising `33,986` multi-view frames (`1,324,732` bounding boxes across 7 human roles and in-play balls), manually annotated by 83 students.
- **SoccerNet-Tracking (Cioppa et al., 2022) [4]:** Extends the benchmark to multi-object tracking (`200` 30-second clips + one 45-minute half, `25 FPS`), identifying *motion blur* and *occlusion* as the primary bottlenecks for ball tracking.
- **Moutselos & Maglogiannis (2023) [1, 2] — Primary Reference Study:** Filters SoccerNet-v3 to long-shot frames (maximum person height `≤ 250 px`), merges all 7 human roles into `person` to release **`SoccerNet_v3_H250`** [2] (`19,786` images, match-split `14,368 / 2,726 / 2,692`, CC BY 4.0 license), and benchmarks **FootAndBall** (Komorowski et al., 2020) [5] (`0.20M` parameters, trained from scratch) against **YOLOv8n** (`3.01M` parameters, fine-tuned at `640` and `1200`) on an RTX 3080 under independent single-frame inference (**Table 2.1**).

**Table 2.1:** Original benchmark results (Table I) on the `SoccerNet_v3_H250` Test set from Moutselos & Maglogiannis (2023).

| Model (Test Set — `2,692` images) | Params | Person AP11 | Person COCO mAP | Ball AP11 | Ball COCO mAP | Ball Recall (`r=5px`) | Time (ms) |
| :--- |---:|---:|---:|---:|---:|---:|---:|
| FootAndBall original / retrained (`200` ep) | 0.20M | 0.3254 / 0.3905 | 0.0771 / 0.1045 | 0.0096 / 0.0165 | 0.0003 / 0.0029 | 0.022 / 0.678 | 9.5 / 9.4 |
| YOLOv8n COCO pretrained (`640`) | 3.01M | 0.7127 | 0.5195 | 0.1333 | 0.0370 | 0.118 | 7.2 / 9.0 |
| YOLOv8n fine-tuned (`640`) | 3.01M | 0.9052 | 0.6824 | 0.3093 | 0.1207 | 0.410 | 7.3 / 9.2 |
| **YOLOv8n fine-tuned (`1200`, Ep 56)** | **3.01M** | **0.9058** | **0.7025** | **0.5361** | **0.2362** | **0.707** | **7.4 / 10.2** |

*Note on the Time column (Table 2.1):* For the FootAndBall row, `/` separates *(original / retrained)*; for the YOLOv8n rows, `/` separates *(network inference time / total time including pre- and post-processing)* measured on an RTX 3080.

The reference paper clearly demonstrates the critical role of raising input resolution (`640 → 1200`) for the `ball` class (`COCO mAP` `0.1207 → 0.2362`, `Recall` `0.410 → 0.707`), although it simultaneously altered batch size and early-stopping points across the two settings. Moreover, the reference study did not investigate an NMS-free architecture with STAL (`YOLO26n`), ball-prioritized checkpoint selection, training-free inference optimization (WBF TTA / SAHI), false-positive rate on `0-ball` frames, or slice-based error analysis coupled with a temporal tracking layer (as seen in extended match-analysis pipelines such as Football-PitchVision [13]) — these are the experimental gaps this project addresses.

---

# CHAPTER 3: DATA AND DATA PROCESSING TECHNIQUES

## 3.1 Data Overview and Collection

- **Source, Scale & License:** Original `SoccerNet_v3_H250` v1.0 [2] published on Zenodo (DOI `10.5281/zenodo.7808511`, verified for data integrity, **CC BY 4.0** license).
- **Dataset Characteristics:**
  - `19,786` independent RGB 3-channel still images from `399` matches (`290` training / `55` validation / `54` test) across 6 European leagues during the 2014–2017 seasons.
  - `289,690` bounding boxes across **2 classes:** `ball` (`15,502` boxes) and `person` (`274,188` boxes, merging outfield players, goalkeepers, referees, and coaching staff).
  - Annotation rules: only in-play balls are labeled; spectators and security personnel are excluded; frames are classified into **Live (`60.8%`)** and **Replay (`39.2%`)** groups based on the original SoccerNet-v3 naming suffix convention (empirically verified via visual inspection of match-clock pairs and ball-size distributions: median `15.5 px` in live vs. `19.6 px` in replay, with `97.5%` of balls `> 60 px` belonging to replays), while recording an exception of exactly `11` pairs (`0.06%`) whose image contents are exact duplicates between an original frame and a replay-suffixed frame.

![Figure 3.1: Sample dataset images illustrating 6 typical scenarios in SoccerNet_v3_H250](figures_en/ch3_fig1_dataset_samples.jpg)

*Figure 3.1: Illustrative data samples — green boxes indicate `person`, red boxes with yellow borders indicate `ball` accompanied by a 4× zoomed inset of the ball region at the top-right. Six images illustrate representative scenarios: (1) standard wide-angle 1080p live view, (2) ultra-small `6×6 px` ball next to a white LED advertising board, (3) ball completely inside a player box (`IoA ≈ 1.0`), (4) crowded scene with 21 persons including a coach labeled in the technical area, (5) close-up replay behind the goal net (motion-blurred ball + diving goalkeeper), and (6) valid negative sample without a ball (`21.7%` of the dataset).*

---

## 3.2 Data Auditing and Cleaning

**Table 3.1:** Data quality audit results and cleaning decisions across all `19,786` images (`289,690` bounding boxes).

| Audit Criterion | Inspection Scope (Audit) | Actual Findings (`19,786` images / `289,690` boxes) | Handling Decision |
| :--- | :--- | :--- | :--- |
| Corrupted files | Verify readability and decoding of all images | `0` corrupted images, `100%` validly decoded | No action needed |
| Missing / orphan labels | Verify 1-to-1 correspondence between images and labels | `0` images missing labels, `0` orphan labels without images | No action needed |
| Malformed labels / duplicate boxes | Verify valid classes (`ball`/`person`), normalized coordinates in `[0, 1]`, positive dimensions, and duplicate boxes | `0` formatting errors, `0` out-of-bounds boxes; found `1` duplicate person-box pair (`IoU = 0.9514`) in 1 image from Liverpool vs. West Ham (training set) | Retained original data since it represents only `1 / 289,690` boxes with negligible impact |
| Duplicate samples & match leakage | Check exact content duplicates within and across splits; verify match-level leakage | `0` cross-split image duplicates across Train/Validation/Test; `0` match leakage across splits (`290 / 55 / 54`); found `10` intra-split duplicate pairs in Train, `1` pair in Validation, `0` in Test | Removed `10` redundant duplicates in the training set during preprocessing; kept Validation and Test untouched to preserve fair comparison with the reference paper |
| Empty annotations | Check samples containing zero bounding boxes | `0` empty-label samples; every image contains at least 1 object (`ball` or `person`) | No action needed |

**Data Cleaning Principles:** Remove `10` exact content duplicates from the training set (leaving `14,358` audited and deduplicated training images); **preserve Validation (`2,726` images) and Test (`2,692` images) untouched** to ensure fair comparison against the reference paper; **retain all `4,295` `0-ball` images (`21.71%`)** as valid negative examples teaching the model to suppress false positives, and never remove small ball annotations.

---

## 3.3 Exploratory Data Analysis (EDA)

### Dataset Split, Resolution, and League Distribution

![Figure 3.2: Distribution of dataset splits, resolutions, leagues, and frame types](figures_en/ch3_fig2_split_resolution_league.png)

*Figure 3.2: Dataset split distributions by image/match count (a), resolution (b), league share (c), and live/replay ratio (d).*

The dataset contains `19,786` images across `399` matches, partitioned strictly at the match level so no match appears in more than one split. Over `98%` of images have resolution `1280×720` (`67.90%`) or `1920×1080` (`30.87%`); the remaining rare dimensions appear exclusively in the training set. Data spans 6 European leagues.

**Analytical Observations:**
- Image resolutions, ball-presence rates, and replay proportions are broadly balanced across all three splits.
- League composition shifts noticeably across splits: Ligue 1 accounts for `10.48%` of Train but only `1.71%` of Test (`1` match, `46` images); Bundesliga accounts for `5.80%` of Train vs. `11.92%` of Test → necessitating a **League Shift Audit** on the Test set.
- The Test set contains `54` matches instead of the `55` in original SoccerNet-v3 because the `≤ 250 px` height filter excluded all frames of one match.
- Roughly `39%` of images are replay frames (the same moment captured from different camera angles), so the effective number of independent match moments is smaller than the nominal image count.

### Class Imbalance and Object Density

![Figure 3.3: Class imbalance distribution and per-image player/ball density](figures_en/ch3_fig3_class_balance_counts.png)

*Figure 3.3: Imbalance ratio between the player and ball classes alongside per-frame object density distributions.*

- The `person : ball = 17.69 : 1` ratio is not yet alarming in absolute sample volume: the `ball` class has `15,502` instances (`11,189` in Train), which is sufficient for modern detectors to learn well; aggressive oversampling is not immediately required, provided `ball` `AP` and `Recall` are monitored separately on Validation.
- `78.29%` of images contain at least `1` ball (`15,491` images) and `21.71%` contain no ball (`4,295` valid negatives). Exactly `11` images contain `2` ball boxes (`8` in Train, `3` in Validation, `0` in Test).
- Per-image person count is highly consistent across all three splits: median `14` persons/image (`25–75%` interquartile range: `11–17`, `95th` percentile: `21–22`, maximum `41` in Train).

### Bounding-Box Size Distribution and H250 Filter Verification

![Figure 3.4: Player and ball bounding-box size distributions across 4 resolution groups with the H250 filter threshold](figures_en/ch3_fig4_box_size_by_resolution.png)

*Figure 3.4: Pixel-size and normalized-size distributions of ball and player bounding boxes across 4 resolution groups (`1920×1080`, `1280×720`, `< 720p`, other) together with the H250 filter threshold (`250 px`).*

- **Inter-Class Scale Disparity:** The `ball` class has a raw median scale $\sqrt{w \times h}$ of only **`16.76 px`** (`14.89 px` on `720p`, `20.96 px` on `1080p`, roughly `~2.0%` of image height), whereas `person` is substantially larger with a median height of **`75.3 px`** on `720p` and **`113.7 px`** on `1080p` (`~10.5%` of image height).
- **Verification of the `H ≤ 250 px` Filter:** The entire dataset strictly obeys the per-frame maximum person height threshold (`max = 249.98 px` in Train, `249.74 px` in Validation, `249.15 px` in Test), while revealing three practical consequences of an absolute-pixel hard filter: (i) in the `< 720p` group, relative person height still reaches `51.9%` of frame height (compared to at most `23.1%` at `1080p`); (ii) `101` person-free images (`0.51%`, including `97` replays) pass the filter and carry very large close-up balls (up to `230×216 px`); and (iii) `622` horizontal player/goalkeeper boxes (`w/h ≥ 2.5`) still satisfy `h ≤ 250 px` even in close-up views.

### Simulation of `ball` Downscaling Under Letterbox Resize

![Figure 3.5: Simulation of ball size shrinkage after aspect-ratio-preserving resize at 640, 960, and 1280 inputs](figures_en/ch3_fig5_ball_scale_after_resize.png)

*Figure 3.5: Ball size distribution after aspect-ratio-preserving resize and the share of balls shrinking below all 4 thresholds (`< 4 px`, `< 8 px`, `< 12 px`, `< 16 px`) at `640`, `960`, and `1280` inputs.*

- At **`640`** input: **`2.5%` of balls are `< 4 px`**, **`59.5%` are `< 8 px`** (below the `P3` stride), **`86.4%` are `< 12 px`**, and **`93.9%` are `< 16 px`** → severe loss of spatial detail.
- At **`1280`** input: these shares drop sharply to **`0.0% < 4 px`**, only **`2.5% < 8 px`**, **`28.3% < 12 px`**, and **`59.5% < 16 px`** (doubling median size from `7.3 px` to `14.6 px`) → providing direct quantitative justification for prioritizing **E2 (`1280`)** as Experiment #1.

### Spatial Distribution, Ball–Player Overlap, and Aspect Ratios

![Figure 3.6: Spatial distribution heatmaps of ball centers and player centers](figures_en/ch3_fig6_spatial_heatmaps.png)

*Figure 3.6: Normalized spatial heatmaps of ball centers and player centers — both classes concentrate densely around the central horizontal band (ball-following broadcast camera), appearing rarely near frame edges (`~2.1%` in the `≤ 10%` border zone).*

![Figure 3.7: Ball–player overlap levels by IoA and aspect-ratio distributions](figures_en/ch3_fig7_occlusion_and_outliers.png)

*Figure 3.7: Distribution of ball–player overlap across 4 mutually exclusive bins (summing to `100%`, with cumulative thresholds in the subtitle) and log-scale aspect-ratio (`w / h`) distributions for `ball` and `person`.*

To quantify how closely the ball sits near or inside a player bounding box, we use **Intersection over Area (`IoA`)** computed over the ball box area:
$$\text{IoA} = \frac{|B_{\text{ball}} \cap B_{\text{person}}|}{|B_{\text{ball}}|}$$
where $B_{\text{ball}}$ is the ground-truth ball box and $B_{\text{person}}$ is the maximally overlapping player box. Across all `15,502` balls (**Figure 3.7**):
- **4 Mutually Exclusive Bins (summing to exactly `100.0%`):** Isolated balls `IoA = 0` represent **`52.7%`** (`8,167`); light contact `0 < IoA < 0.5` represents **`16.0%`** (`2,483`); heavy overlap `0.5 ≤ IoA < 0.95` represents **`15.4%`** (`2,382`); and nearly full containment `IoA ≥ 0.95` represents **`15.9%`** (`2,470`).
- **Nested Cumulative View (not additive across bins):** Overall, **`47.32%`** of balls touch a player box (`IoA > 0`), of which **`31.30%`** overlap by at least half their area (`IoA ≥ 0.5`) and **`15.93%`** lie almost entirely within a player box (`IoA ≥ 0.95`). Note that `IoA ≥ 0.5` measures 2D rectangular bounding-box overlap (covering both partially occluded balls and balls passing in front of a player's body) → making this the primary error-analysis axis during evaluation and motivating investigation of a temporal tracking layer.
- **Aspect Ratios (`w / h`):** Ball boxes have a median of `1.01` with a tail extending up to `3.43` due to *motion blur*; player boxes have a median of `0.46` with `622` instances having `w / h ≥ 2.5` (diving goalkeepers / sliding players).

---

# CHAPTER 4: PROPOSED METHOD AND SYSTEM DESIGN

## 4.1 System Architecture Overview

The end-to-end deep learning pipeline comprises **6 sequential stages** (**Figure 4.1**), connecting single-frame Object Detection (Task 1) directly into Video Temporal Tracking (Task 2):
1. **Input RGB Frame:** Match images or frame sequences at `1280×720` or `1920×1080` resolution, 3 color channels in `[0, 255]`.
2. **Aspect-Ratio-Preserving Preprocessing:** Letterbox resizing with padding to the target square resolution (`640×640` for E0/E1 or `1280×1280` for E2) and linear normalization `[0, 255] → [0, 1]` matching general-purpose pretrained weights.
3. **`YOLO26n` Network Inference (End-to-End):** Forward pass through Backbone → FPN/PAN Neck (`P3/P4/P5`) → Dual-Assignment Head outputting bounding-box candidates directly from the *one-to-one* branch without post-processing NMS.
4. **Inference-Time Optimization and Per-Class Thresholding:** Applies two operating profiles optimized on Validation: (i) **3-View Multi-Scale WBF TTA** (original `1280` + horizontally flipped `1280` + upscaled `1536`, **class-wise WBF fusion** so `ball` and `person` labels are never blended, ball confidence threshold `0.20`) for maximum-accuracy offline analysis; and (ii) **single-pass `1408`/`1536` inference** (ball confidence threshold `0.25`) achieving `~24–30 FPS` for the detector alone (excluding tracking and video decoding overhead). Both profiles keep the person threshold at `0.25`.
5. **Structured Bounding-Box Output:** Prediction set $[x_1, y_1, x_2, y_2, c \in \{\text{ball}, \text{person}\}, s]$ mapped back to original pixel coordinates.
6. **Video Temporal Tracking Layer (Task 2 — Prototype):** Feeds detections directly into **ByteTrack** [7] (maintaining stable player IDs) and a **Kalman Filter** [12] combined with `1–5` frame short-horizon Hermite interpolation for the ball to suppress single-frame false positives and bridge transient occlusions.

![Figure 4.1: Overall 6-stage deep learning pipeline architecture from object detection to video sequence tracking.](figures_en/ch4_fig1_pipeline_clean.png)

*Figure 4.1: Six-stage processing pipeline from input RGB frames to object detection, class-wise inference optimization, and the video temporal tracking prototype.*

---

## 4.2 Baseline Model (E0) and Rationale

We select the general-purpose pretrained **`YOLO26n` (Objects365 + COCO [9])** model (un-fine-tuned, `640` input, directly mapping `sports ball → ball` and `person → person` while discarding the other 78 classes) as **Baseline E0** for three methodological reasons:
- **Objective Floor Benchmark:** Accurately measures the *zero-shot* performance of a general-purpose detector on broadcast football frames, enabling clean attribution of net gains from *domain fine-tuning* (`E1`), *resolution scaling* (`E2`), and *training-free inference optimization*.
- **Compatibility with Constrained GPU Budget:** The *nano* variant has only `2.39M` fused parameters (`5.4 GFLOPs`), making iterative validation and `1280` training feasible on an `8 GB VRAM` GPU.
- **Architectural Alignment with Small Balls:** Integrates End-to-End NMS-free inference and Small-Target-Aware Label Assignment (**STAL**).

---

## 4.3 Model Details, Checkpoint Selection Criterion, and Training Setup

- **`YOLO26n` Architecture (2 Target Classes):** Comprises `260` layers during training (`2,504,580` parameters, `5.9 GFLOPs`) and `121` layers after batch-normalization fusion (`2,389,978` parameters, `5.4 GFLOPs`), with 3 feature levels `P3/P4/P5` (strides `8/16/32`). When fine-tuning from general-purpose pretrained weights (`80` COCO output classes, Objects365-pretrained) to `2` target classes (`ball`, `person`), the YOLO26 framework applies name-based weight remapping so the `person` classification row is inherited (matching class names between source and target despite changing class count and index order), whereas the `ball` classification row (whose name differs from `sports ball`) is freshly initialized and adapted on top of the pretrained backbone representations. No backbone layers are frozen so the full network adapts to pitch textures and motion blur.
- **Loss Function (Dual-Label Assignment + STAL):** Combines a *one-to-many* auxiliary training branch (top-10) and a *one-to-one* inference branch (top-1). Each branch optimizes a weighted sum of CIoU localization loss (weight `7.5`), BCE classification loss (weight `0.5`), and direct L1 box regression (without DFL). **STAL** [9] targets objects below the base stride (`8 px`) by temporarily flooring any ground-truth box side smaller than `16 px` (for 3-level `P3/P4/P5`, or `8 px` when `P2` is used) during positive candidate selection without altering the regression targets.
- **Optimizer & Learning Rate Schedule:** Explicitly locks **`MuSGD`** (initial learning rate `0.01`, momentum `0.9`, weight decay `0.0005`) across all primary experiments, avoiding automatic hidden switching between `MuSGD` (`> 10,000` steps) and `AdamW` (fewer steps) that would confound comparisons. The schedule uses a `3`-epoch linear warmup (warmup momentum `0.8`, bias learning rate `0.1`), followed by linear decay to `1%` of the initial value (`1e-4`) over the full `80` epochs. Standard augmentations are enabled only on Train (full *Mosaic* disabled during the final `10` epochs, scale jitter `±50%`, horizontal flip `50%`, random erasing disabled to avoid erasing small balls) and completely disabled on Validation and Test.
- **Checkpoint Saving Policy and Ball-Prioritized Ranking (`BallRank`):** Training maintains **3 parallel checkpoint types**: (i) periodic saves every `5` epochs using 0-based indexing (`0, 5, ..., 50, 55, 60, ..., 75`, where milestone `50` corresponds to the end of **Epoch `51`** and milestone `60` corresponds to the end of **Epoch `61`** in 1-based counting); (ii) automatic overwrite of the best checkpoint at any epoch achieving a new peak (producing non-multiples of 5 such as Ep `63`, `68` in E1 or Ep `61`, `62` in E2); and (iii) continuous last-epoch saving for pause/resume (producing the intermediate verification milestone Ep `28`). After training finishes, because the default criterion averages `mAP@0.5:0.95` across both classes and allows `person` (`17.7×` more frequent) to overshadow `ball`, we rank **every candidate checkpoint uniformly for both E1 and E2** on the Validation set using `BallRank` subject to a player guardrail ($\text{AP}_{50}^{\text{person}} \ge 0.80$):
  $$\text{BallRank} = 0.40\cdot R_{\text{center}, 5\text{px}}^{\text{ball}} + 0.35\cdot \text{AP}_{50}^{\text{ball}} + 0.15\cdot \text{AP}_{50:95}^{\text{ball}} + 0.10\cdot P_{\text{center}, 5\text{px}}^{\text{ball}} - 0.15\cdot \text{FP}_{0\text{-ball}}$$

---

## 4.4 Experiment Matrix and Decision Rationale (Executed vs. Deliberately Skipped)

Every experiment adheres to a **strict one-variable-at-a-time protocol**, fixing random seed `42`, optimizer `MuSGD`, learning rate `0.01 → 1e-4`, total `80` epochs, early-stopping patience `20` epochs, FP16/FP32 mixed precision, fixed effective batch size `64`, identical audited and deduplicated splits (`14,358 / 2,726 / 2,692`), and a unified evaluation protocol (**Table 4.1**).

**Table 4.1:** Controlled experiment matrix and scientific rationale for each executed or skipped decision.

| Stage / Run | Configuration & Changed Factor (1 variable / round) | Status | Research Question & Decision Rationale |
| :--- | :--- | :---: | :--- |
| **E0** | Pretrained `YOLO26n` @ `640` (zero-shot baseline) | Completed | Establish an objective performance floor before football domain adaptation. |
| **E1** | `YOLO26n` fine-tuned @ `640` (full `80/80` ep) | Completed | Isolate the net effect of *domain fine-tuning* at `640` resolution. |
| **E2** | `YOLO26n` fine-tuned @ `1280` (full `80/80` ep) | **Completed & Locked Milestone 50 (Ep 51)** | Resolve the ball downscaling bottleneck (`< 8 px`: `59.5% → 2.5%`). |
| **Inference Opt. (Phase 1)** | Tested `1408/1536`, default TTA, **3-View WBF TTA**, SAHI `1080p` on Val | **Completed & Selected 3-View WBF** | Harvest training-free gains evenly across both `720p` and `1080p`. |
| **Video Tracking (Task 2)** | ByteTrack (players) + Ball Kalman & `1–5` frame interpolation | **Scenario-verified prototype** | Target the `51.8%` heavy-overlap FNs (`IoA ≥ 0.5`) and single-frame FPs (MOT not yet evaluated on ID-labeled video). |
| **Train Label Audit** | Scan `> 0.60` confidence conflicts across `14,358` Train images | **Completed** | Estimate a lower bound on annotation discrepancies (`0.53%`) and rule out large-scale systematic labeling errors. |
| *Extended Training (`> 80` ep)* | Extend the number of epochs for E2 | **Deliberately skipped** | Already plateaued across **Ep 50–65**; Validation localization loss ticked slightly upward in Ep 71–80. |
| *E3 Full (`YOLO26n-P2`)* | Add `P2` detection head (stride 4) at `1280` (`2.66M`, `9.5 GFLOPs`) | **Deliberately skipped** | Passed short smoke verification (`5.04 GB` at physical batch `4`), but increases FLOPs by **`+61%`** (`9.5` vs. `5.9` training) and slows runtime (`118.4` vs. `99.7 s/ep`) while `< 8 px` balls at `1280` are down to `2.5%` and `P2` does not solve occlusion. |
| *E4 Full (`YOLO26s`)* | Scale model capacity to `~10M` parameters at `1280` | **Deliberately skipped** | Verified VRAM feasibility (`5.71 GB` at physical batch `4`), but multiplies parameter count by `~4×` over `YOLO26n`, eroding latency headroom while E2's residual bottleneck is physical occlusion. |
| *Automated HPO Sweep* | Multi-round hyperparameter optimization | **Deliberately skipped** | Standard error on the full Validation set (`2,205` balls) is `±0.9%` Recall, comparable to or larger than expected per-round gains. |
| *RT-DETR / RF-DETR* | Switch to Real-Time Transformer architectures [10, 11] | **Deliberately out of scope** | Maintain tight experimental control within one lightweight architecture family (`2.39M` params) suited to local 8 GB VRAM; no superiority claim is made without cross-family trials. |
| *E5 Pilot (Light Augmentation)* | Reduce scale jitter (`0.25`), lower Mosaic (`0.5`), add *Motion Blur* (`20` ep) | **Contingency expansion** | Run a short pilot only if additional GPU budget is available to target ball shrinkage and motion blur. |

---

# CHAPTER 5: EXPERIMENTS, EVALUATION, AND ERROR ANALYSIS

## 5.1 Hardware Environment and Pre-Training Verification

- **Compute Hardware & Training Time:**
  - Pre-training verification, full **E1** training (`80` epochs), Stage 1 of **E2** (`Epoch 1 → 47`, physical batch `8`, effective batch `64`, peak VRAM `6.03 / 8.00 GB`, total **`7.36 hours`**, `564.1 s/epoch`), and all inference latency benchmarks were executed on an **NVIDIA GeForce RTX 4060 Laptop (`8.00 GB VRAM`)**.
  - Stage 2 of **E2** (`Epoch 48 → 80`, seamlessly resumed with identical seed and learning-rate schedule) ran on an **NVIDIA A100 (`40 GB VRAM`)** with physical batch `32` (`2×` gradient accumulation, preserving effective batch `64`) in **`1.23 hours`** (`133.9 s/epoch`), bringing **total 80/80-epoch E2 training time to `8.59 hours`**. All training and inference used FP16/FP32 mixed precision.
- **Two-Tier Pre-Training Verification:**
  1. **Pipeline Logic Integrity Verification:** Fully verified all evaluation metric implementations (`AP11`, `COCO AP`, center-distance `r = 5 px`), deduplicated data auditing/preparation, ball-prioritized checkpoint ranking, and Test-set isolation against model-selection leakage.
  2. **Short Subset Smoke Verification (`1.5%` data, `2` epochs) with Pause/Resume Check:** Achieved `100%` stability (`0` out-of-memory failures) on an `8 GB` GPU with architecture-adjusted physical batch sizes (keeping effective batch fixed at `64`): `E1 (640, batch 32)` = `4.77 GB`, `E2 (1280, batch 8)` = `5.79 GB`, `E3 P2 (1280, batch 4)` = `5.04 GB` (verifying `100%` Backbone weight inheritance from pretrained weights), and `E4 YOLO26s (1280, batch 4)` = `5.71 GB` (halving the physical batch size explains why E3/E4 used less peak VRAM than E2 at `batch 8`).

---

## 5.2 Iterative Training Analysis (`E0 → E1 → Full 80/80-Epoch E2`) and Checkpoint Selection Decision

Training followed a **Controlled Iterative Training Loop**: after each round, we analyzed convergence curves and 7 error slices on the Validation set (`2,726` images) to make an evidence-based **Stop vs. Continue** decision rather than blindly sweeping configurations.

### Round 0 — Baseline E0 (Zero-Shot Pretrained `YOLO26n` @ `640`)
- **Setup:** Direct inference using general-purpose pretrained weights (`Objects365 + COCO`, mapping `sports ball → ball` and `person → person`, independent single-frame FP16 inference, End-to-End NMS-free architecture) on `2,726` Validation images to establish the floor.
- **Results & Decision:** `Person AP@0.5 = 0.8607` establishes a solid baseline, but **`Ball AP@0.5 = 0.1843`**, `Ball AP11 = 0.2159`, and `Ball Center r = 5 px Recall = 23.08%`; in particular, heavily overlapping balls collapse to **`3.19%` Recall**, and `1920×1080` frames drop to `AP@0.5 = 0.1454`. → **Decision: Insufficient; proceed to Round 1 (E1) to isolate the impact of *Domain Fine-Tuning* at the same `640` resolution.**

### Round 1 — E1 (`YOLO26n` Fine-Tuned @ `640`, Full `80 / 80` Epochs)
- **Setup & Execution:** Full-network fine-tuning on `14,358` deduplicated training images (physical batch `32`, effective batch `64`, `MuSGD` optimizer with learning rate `0.01`). Completed all **`80 / 80` epochs in `3.46 hours` total** (`12,447 s`, including initialization and final summary validation; average per-epoch loop time alone was `154.7 s/epoch` × 80 = `3.44 hours`), peak VRAM `5.30 / 8.00 GB`. Under the **same post-training `BallRank` criterion**, the checkpoint at **Epoch `68`** ranked #1 (`BallRank = 0.48935`, `0-ball FP/img = 0.1317`), slightly ahead of the intermediate monitor checkpoint at Epoch `63` (`0.48710`, `0-ball FP/img = 0.1374`) — ensuring **both E1 and E2 were selected uniformly under the exact same `BallRank` formula**.
- **Curve Analysis & Evidence of the `640` Resolution Ceiling (Figures 5.1 and 5.2):**
  - Domain fine-tuning produces a major leap on Validation: `Ball AP@0.5` rises **`2.6×`** (`0.1843 → 0.4816`), `Ball AP11 = 0.4903` (cited purely as a cross-split reference relative to the reference paper's Test `YOLOv8n @ 640` score of `0.3093`; E1 was not evaluated on Test), `Center r = 5 px Recall` climbs **`23.08% → 57.14%`**, `0-ball FP/img` drops to **`0.1317`**, and `Person AP@0.5 = 0.9564`.
  - However, **Figure 5.1** shows that Validation localization loss (`~1.021`), `mAP@0.5`, and `mAP@0.5:0.95` **plateau flat across Epochs 55–80** (even after disabling *Mosaic* at Epoch 70 — no overfitting, yet no further gains). In **Figure 5.2**, the `ball` Precision–Recall curve (`0.478`, measured at the strict `IoU = 0.5` criterion for small targets) approaches a Recall ceiling around `~0.65`, consistent with the EDA finding that most balls suffer severe detail loss at `640` input. Heavy-overlap balls reach only `29.2%` Recall and `1080p` frames (`51.4%`) lag `720p` (`59.5%`) by `-8.1 percentage points`.
- **Decision After Round 1:** **Not sufficient to stop**, as performance remains below the `YOLOv8n @ 1200` reference target and is bottlenecked by resolution → **Proceed to Round 2 (E2 at `1280` resolution).**

![Figure 5.1: Loss and accuracy curves across 80 epochs for E1 (YOLO26n @ 640).](figures_en/ch5_fig1_e1_results.png)

*Figure 5.1: E1 (`640`) does not overfit but plateaus flat on Validation across Epochs 55–80 due to hitting the resolution ceiling.*

![Figure 5.2: Precision–Recall curves of E1 on Validation for the ball and person classes.](figures_en/ch5_fig2_e1_pr_curve.png)

*Figure 5.2: E1 Precision–Recall curves (at `IoU = 0.5`) show `person` (`0.976`) approaching saturation while `ball` (`0.478`) approaches a Recall ceiling near `0.65`.*

### Round 2 — E2 (`YOLO26n` Fine-Tuned @ `1280`, Full `80 / 80` Epochs) and Checkpoint Selection Decision
- **Setup & Comparison with EDA Forecast:** Keeping all hyperparameters identical to E1 while changing **only the single resolution variable `640 → 1280`** (effective batch `64`, cutting `< 8 px` balls from `59.5%` to `2.5%`). As shown in **Figure 5.4b**, **at Epoch 1 alone**, E2 (`1280`) already reaches `Ball AP@0.5 = 0.4804` — **matching the entire 80-epoch E1 (`640`) run (`0.4818` internal monitor)**.
- **Full `80 / 80`-Epoch Convergence Dynamics (Figures 5.3 and 5.4):**
  *(Metric source distinction: curve values in this subsection come from **in-training internal monitoring** evaluated on aspect-ratio-preserving rectangular batches; consequently, internal overall `mAP@0.5` around `0.811–0.814` sits roughly `~0.006` higher than post-training standardized fixed-square evaluation in Tables 5.1–5.3.)*
  1. *Rapid Convergence Phase (Epochs 1 → 45):* Localization and classification losses decrease smoothly on both Train and Validation; Validation localization loss reaches its global minimum at **Epoch 45 (`0.9392`)**.
  2. *Stable Saturation Phase (Epochs 50 → 65):* Internal overall `mAP@0.5` (`0.8110 → 0.8144`) and internal `mAP@0.5:0.95` (`0.5340 → 0.5345`, peaking at **Epoch `61`**) remain virtually flat; Validation localization loss stays within a narrow band of `0.9397–0.9408`.
  3. *Post-Mosaic-Off Phase (Epochs 71 → 80):* When *Mosaic* augmentation turns off for the final 10 epochs, Train localization loss drops sharply (`0.9607 → 0.9059`) primarily because un-mosaicked training frames become easier; simultaneously, however, **Validation localization loss ticks slightly upward (`0.9419 → 0.9442`)** and internal `mAP@0.5:0.95` eases slightly (`0.5335 → 0.5327`, `-0.0008`). This indicates the model has saturated and begun exhibiting mild localization overfitting → **a sound basis to STOP training at 80 epochs without extending further.**

![Figure 5.3: Full 80/80-epoch loss and accuracy curves of E2 (YOLO26n @ 1280).](figures_en/ch5_fig3_e2_results.png)

*Figure 5.3: Full 80-epoch convergence of E2 (`1280`): Validation localization loss bottoms at Epoch 45, plateaus through Epochs 50–65, and edges upward during the final 10 epochs after Mosaic is disabled.*

![Figure 5.4: Direct comparison of full 80-epoch training dynamics between E1 (640) and E2 (1280).](figures_en/ch5_fig4_e1_vs_e2_80ep.png)

*Figure 5.4: Full 80-epoch training dynamics comparing E1 (`640`) and E2 (`1280`) across 4 views: (a) Validation localization loss (minimum at Ep 45, locked Milestone 50 / Epoch 51, and post-Mosaic-off phase Ep 71–80); (b) internal overall `mAP@0.5` (annotating the Epoch 1 jump and Ep 50–65 plateau); (c) internal `mAP@0.5:0.95` (peak Ep 61 = `0.5345` vs. Ep 80 = `0.5327`); (d) zoomed Ep 40–80 view of E2 separating the Mosaic-off Train loss drop from the slight Validation loss uptick.*

- **Decision Analysis for Selecting Checkpoint `Milestone 50 (Epoch 51)` Over `Milestone 60 (Epoch 61 — default best)` and `Epoch 80 (last)` (Table 5.1):**
  All candidate checkpoints across the convergence window were evaluated together on the Validation set (`2,726` images) under single-pass `1280` inference (executed on the A100 GPU immediately after completing the 80-epoch run). Note that periodic checkpoints use 0-based indexing, so periodic milestone `50` corresponds to the end of **Epoch 51** and milestone `60` corresponds to the end of **Epoch 61** — matching the default `best` checkpoint at the Epoch 61 peak `mAP@0.5:0.95 = 0.5345`:

**Table 5.1:** Ranking of E2 candidate checkpoints (`1280`, single-pass inference on A100) on the Validation set (`2,726` images).

| Candidate Checkpoint *(0-based tag / 1-based Epoch)* | Ball Priority Score (`BallRank`) | Ball AP@0.5 | Ball AP11 | Ball COCO mAP | Center R (`r=5px`) | Center P (`r=5px`) | **Center F1 (`r=5px`)** | Optimal Ball Threshold | **0-Ball FP/img** | Person AP@0.5 |
| :--- |---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Milestone 50 (Epoch 51) ★ (Locked)** | **0.63000** | 0.6430 | 0.6412 | 0.3142 | 0.7451 | **0.8611** | **0.7989** | `0.25` | **0.1756** (`83.6%` clean) | 0.9665 |
| Milestone 60 (Epoch 61 — default `best`) | 0.62971 | 0.6463 | 0.6455 | **0.3159** | 0.7438 | 0.8582 | 0.7969 | `0.25` | 0.1813 | 0.9665 |
| Milestone 75 (Epoch 76) | 0.62904 | **0.6481** | **0.6468** | 0.3142 | 0.7442 | 0.8601 | 0.7980 | `0.25` | 0.1908 | 0.9665 |
| Milestone 70 (Epoch 71) | 0.62898 | 0.6449 | 0.6436 | 0.3143 | 0.7460 | 0.8577 | 0.7980 | `0.25` | 0.1870 | 0.9666 |
| Milestone 65 (Epoch 66) | 0.62822 | 0.6458 | 0.6445 | 0.3145 | **0.7646** | 0.8351 | 0.7983 | `0.20` | 0.2290 | 0.9665 |
| Epoch 80 (`last`) | 0.62653 | 0.6446 | 0.6428 | 0.3127 | 0.7410 | 0.8596 | 0.7959 | `0.25` | 0.1889 | 0.9665 |

*Note on selection rationale and sampling noise:* On a sample size of `2,205` Validation balls (standard error around `±0.9%` Recall), **all 6 candidates across Ep 51 → Ep 80 perform very closely** (`BallRank` from `0.6265` to `0.6300`, a total spread of only `0.0035`, well within sampling uncertainty). Although **Milestone 50 (Epoch 51)** has the lowest `Ball AP@0.5` (`0.6430`) among the 6 candidates, we locked Milestone 50 in strict accordance with the pre-specified `BallRank` formula because it: (1) achieves **#1 `BallRank` (`0.63000`)**, **#1 Center F1 (`0.7989`)**, **highest Precision (`86.11%`)**, and **lowest false-positive rate on ball-free images (`0.1756 FP/img`, `83.6%` clean)**; and (2) sits at the beginning of the stable plateau (prior to the Ep 71–80 post-Mosaic-off phase). Note that when re-evaluating the identical Milestone 50 checkpoint locally on the **RTX 4060 Laptop GPU** in Table 5.2, FP16 rounding differences across the two GPU architectures yield a tiny `~0.001` variance (differing by exactly `2` boundary detections out of `6,493` ball predictions: `Ball AP@0.5 = 0.6443`, `Ball COCO mAP = 0.3146`, `R = 0.7456`, `0-ball FP/img = 0.1775`); from Table 5.2 onward, all Validation comparisons consistently use the local RTX 4060 evaluation.

---

## 5.3 Training-Free Inference Optimization on Validation and Threshold Sweep

After locking **`E2 Milestone 50 (Epoch 51)`**, Validation slice analysis (local RTX 4060 evaluation) showed that `1920×1080` frames (`N = 850`, `675` balls) still lagged `1280×720` by `-3.90%` Recall (`71.85%` vs. `75.75%`) due to downscaling at `1280`. Rather than retraining a heavier architecture with diminishing marginal returns, we evaluated **8 training-free inference-time optimization strategies** across all `2,726` Validation images on the same RTX 4060 Laptop GPU (**Figure 5.5** and **Table 5.2**).

![Figure 5.5: Comparison of 8 training-free inference optimization strategies and the accuracy–speed trade-off curve on Validation.](figures_en/ch5_fig5_inference_tweaks_val.png)

*Figure 5.5: (a) Ball AP@0.5 and Center Recall `r = 5 px` across 8 inference strategies; (b) Accuracy–Speed trade-off separating the two operating profiles (maximum-accuracy offline vs. high-speed single-pass detector).*

**Table 5.2:** Comparison of 8 inference-time optimization strategies on `E2 Milestone 50 (Epoch 51)` (Validation set, `2,726` images, measured on RTX 4060 Laptop).

| Rank | Inference Strategy | BallRank | **Ball AP@0.5** | Ball AP11 | **Ball COCO mAP** | **Center R (`r=5px`)** | Center P (`r=5px`) | **Center F1 (`r=5px`)** | Optimal Ball Threshold | 0-Ball FP/img | `1080p` R (`r=5px`) | Person AP@0.5 | Total Time (ms/img) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **3-View WBF TTA (`1280` + Flip + `1536`) ★** | **0.65460** | **0.6742** (`+2.98%`) | **0.6623** | **0.3397** (`+2.51%`) | **0.7778** (`+3.22%`) | **0.8635** | **0.8184** (`+1.92%`) | `0.20` | 0.1985 *(highest)* | 0.7496 (`+3.11%`) | **0.9756** | `92.9 ms` (`~10.8 FPS`) |
| #2 | 2-View WBF TTA (`1280` + Flip) | 0.64458 | 0.6586 (`+1.43%`) | 0.6523 | 0.3268 | 0.7701 (`+2.45%`) | 0.8593 | 0.8123 | `0.20` | 0.1927 | 0.7526 (`+3.41%`) | 0.9752 | `50.5 ms` (`~19.8 FPS`) |
| #3 | Single-pass upscaled `1536` | 0.64273 | 0.6630 (`+1.86%`) | 0.6556 | 0.3273 | 0.7628 (`+1.72%`) | 0.8569 | 0.8071 | `0.25` | 0.1947 | 0.7304 | 0.9745 | `41.7 ms` (`~24.0 FPS`) |
| #4 | Single-pass upscaled `1408` | 0.64136 | 0.6587 (`+1.44%`) | 0.6525 | 0.3217 | 0.7615 (`+1.59%`) | 0.8632 | 0.8092 | `0.25` | 0.1889 | 0.7244 | 0.9666 | **`33.4 ms` (`~30.0 FPS`)** |
| #5 | Single-pass baseline `1280` (Milestone 50) | 0.63043 | 0.6443 | 0.6431 | 0.3146 | 0.7456 | 0.8612 | 0.7992 | `0.25` | 0.1775 | 0.7185 | 0.9665 | `35.7 ms`* (`~28.0 FPS`) |
| #6 | SAHI `1080p` (hybrid: ball-only slicing) | 0.63029 | 0.6448 | 0.6393 | 0.3197 | 0.7433 | 0.8568 | 0.7960 | `0.30` | **0.1756** | 0.7600 (`+4.15%`) | 0.9662 | `57.7 ms` |
| #7 | SAHI `1080p` (full 2-class + NMM) | 0.62945 | 0.6455 | 0.6394 | 0.3184 | 0.7460 | 0.8484 | 0.7939 | `0.30` | 0.1832 | **0.7689** (`+5.04%`) | 0.9644 | `58.5 ms` |
| #8 | Default TTA (downscaled `1.0 / 0.83 / 0.67`) | 0.62596 | 0.6398 (`-0.45%`) | 0.6331 | 0.3053 (`-0.92%`) | 0.7456 | 0.8461 | 0.7927 | `0.30` | 0.1775 | 0.7170 | 0.9742 | `89.2 ms` |

*\*Notes on latency and thresholds (Table 5.2):* (i) Threshold-dependent metrics (`Center R/P/F1`, `0-ball FP/img`) are reported at each strategy's own optimal F1 threshold (`0.20 / 0.25 / 0.30`); `AP` metrics are threshold-independent. (ii) In the sequential benchmark run on the RTX 4060 Laptop, the `1280` baseline ran first and experienced cold-start clock/thermal variance, recording `35.7 ms` (slightly above `1408` at `33.4 ms`); when measured independently in steady state on the same RTX 4060, single-pass `1280` achieves `~29.9 ms` total (`17.9 ms` network inference), and on an A100 achieves `20.7 ms` total (`10.9 ms` inference). Reported FPS figures are for the **detector alone**, excluding tracking and video encoding.

**Analysis of 4 Scientific Decisions Drawn from Table 5.2:**
1. **Why Does Default TTA Degrade Accuracy (`-0.45%` Ball AP@0.5, `-0.92%` Ball COCO mAP)?** Standard TTA incorporates downscaled views (`0.83×` and `0.67×`), pushing small balls back below the `8 px` stride threshold. This demonstrates that inference-time strategies must be tailored specifically to small objects.
2. **Effectiveness and Trade-Offs of 3-View Multi-Scale WBF TTA:** Combining original `1280` + horizontally flipped `1280` (enforcing horizontal symmetry invariance) + upscaled `1536` with class-wise **Weighted Boxes Fusion (WBF)** refines ball center localization and substantially improves **all threshold-independent metrics as well as `Center R/P/F1`** without retraining: **`+2.98%` Ball AP@0.5**, **`+2.51%` Ball COCO mAP**, **`+3.22%` Center r = 5 px Recall**, **`+1.92%` F1**, and **`+0.91%` Person AP@0.5**. However, this strategy incurs **two explicit trade-offs**: the **highest `0-ball FP/img` among all 8 strategies (`0.1985` at threshold `0.20`**, though still within the `≤ 0.25` target ceiling) and the **highest latency (`92.9 ms/image`)**.
3. **Why Was SAHI `1080p` Not Selected as the Overall Configuration?** On the `1920×1080` slice alone, overlapping `2×2` SAHI tiling boosts Recall by **`+5.04%`** (`0.7185 → 0.7689`), confirming resolution as the main bottleneck for `1080p`. However, the 4 tiles generate additional tile-border false positives, forcing the global threshold up to `0.30` and reducing `720p` Recall (`0.7575 → 0.7360`). In contrast, **3-View WBF TTA lifts both `720p` (`+3.27%`) and `1080p` (`+3.11%`) uniformly**.
4. **Decision to Split Into Two Operating Profiles:** Lock **3-View WBF TTA** as the maximum-accuracy offline profile (`~10.8 FPS`), and designate **single-pass `1408` (`~30 FPS` detector, `+1.44%` AP@0.5) / `1536` (`~24 FPS` detector, `+1.86%` AP@0.5)** as the high-throughput video foundation.

**Table 5.3:** Summary of per-stage ablation contributions on the Validation set (`2,726` images, unified post-training standardized evaluation on RTX 4060).

| Pipeline Stage | Incremental Contribution | Ball AP@0.5 | Ball AP11 | Ball COCO mAP | Ball Center R (`r=5px`) | Ball Center F1 (`r=5px`) | **0-Ball FP/img** | Person AP@0.5 | Overall mAP@0.5 |
| :--- | :--- |---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** (Pretrained `YOLO26n` @ `640`) | Zero-shot baseline | 0.1843 | 0.2159 | 0.0816 | 23.08% | 0.3123 | 0.1927 | 0.8607 | 0.5225 |
| **E1** (`YOLO26n` @ `640`, Ep 68 — #1 `BallRank`) | + Domain fine-tuning (`80` ep) | 0.4816 (`+0.297`) | 0.4903 | 0.2094 | 57.14% (`+34.1`) | 0.6686 | **0.1317** | 0.9564 | 0.7190 |
| **E2** (`YOLO26n` @ `1280`, Milestone 50 single-pass) | + Resolution scaling `640 → 1280` | 0.6443 (`+0.163`) | 0.6431 | 0.3146 | 74.56% (`+17.4`) | 0.7992 | 0.1775 | 0.9665 | 0.8054 |
| **E2 Final** (`Milestone 50 + 3-View WBF TTA`) ★ | + Training-free inference opt. | **0.6742** (`+0.030`) | **0.6623** | **0.3397** | **77.78%** (`+3.2`) | **0.8184** | 0.1985 | **0.9756** | **0.8249** |

*Transparent note on the `0-ball FP/img` trade-off across rounds:* While `Ball AP@0.5` rises continuously (`0.1843 → 0.4816 → 0.6443 → 0.6742`) and `Recall` gains `+20.64 percentage points` from E1 to the final configuration (`57.14% → 77.78%`), the false-positive rate on ball-free images rises slightly from **`0.1317` (E1)** to **`0.1775` (single-pass E2)** and **`0.1985` (3-View WBF TTA)**. This remains within the `≤ 0.25` design constraint, and if minimizing false positives on Validation is prioritized, raising the threshold from `0.20` to `0.25` (Table 5.4) lowers `0-ball FP/img` to **`0.1584`** (`84.54%` clean images) at a cost of only `0.0016` in `F1` (`0.8184 → 0.8168`).

**Ball Confidence Threshold Sweep for the Final Configuration on Validation (Table 5.4):** The optimal center `r = 5 px` F1 operating point (satisfying `0-ball FP/img ≤ 0.25`) is **`0.20`** (`F1 = 0.8184`, `Recall = 77.78%`, `Precision = 86.35%`, `r = 10 px Recall = 80.68%`). This **`0.20`** threshold was strictly locked prior to Held-Out Test evaluation.

**Table 5.4:** Ball-class confidence threshold sweep for the final configuration (`E2 Milestone 50 + 3-View WBF TTA`) on the Validation set (`2,726` images).

| Ball Confidence Threshold | TP (`r=5px`) | FP | FN | Precision (`r=5px`) | Recall (`r=5px`) | **F1 (`r=5px`)** | Recall (`r=10px`) | 0-Ball FP (`N=524`) | **0-Ball FP/img** | % Clean 0-Ball Images |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.05` | 1,847 | 1,364 | 358 | 0.5752 | 0.8376 | 0.6821 | 0.8730 | 334 | 0.6374 | 53.44% |
| `0.10` | 1,801 | 574 | 404 | 0.7583 | 0.8168 | 0.7865 | 0.8490 | 187 | 0.3569 | 69.27% |
| `0.15` | 1,754 | 368 | 451 | 0.8266 | 0.7955 | 0.8107 | 0.8268 | 135 | 0.2576 | 75.76% |
| **`0.20` ★ (Locked)** | **1,715** | **271** | **490** | **0.8635** | **0.7778** | **0.8184** | **0.8068** | **104** | **0.1985** | **80.92%** |
| `0.25` | 1,672 | 217 | 533 | 0.8851 | 0.7583 | 0.8168 | 0.7873 | 83 | **0.1584** | **84.54%** |
| `0.30` | 1,610 | 173 | 595 | 0.9030 | 0.7302 | 0.8074 | 0.7583 | 65 | 0.1240 | 87.98% |
| `0.40` | 1,440 | 108 | 765 | 0.9302 | 0.6531 | 0.7674 | 0.6757 | 38 | 0.0725 | 92.94% |
| `0.50` | 980 | 51 | 1,225 | 0.9505 | 0.4444 | 0.6057 | 0.4571 | 18 | 0.0344 | 96.56% |

---

## 5.4 Official Held-Out Test Results and Comparison with the Baseline Paper

**Test Isolation Protocol:** Throughout development, the Held-Out Test set (`2,692` images across `54` independent matches, `2,108` GT balls, `38,004` GT persons, `584` `0-ball` images) was **never used for model selection, checkpoint selection, or threshold tuning**. Historically, Test was evaluated once for the intermediate single-pass verification milestone `E2 Ep 28` prior to extending training to the full 80 epochs (retained in Table 5.5 as a historical single-pass reference); after completing all 80 epochs and conducting inference optimization strictly on Validation, the final locked configuration (**`E2 Milestone 50 + 3-View Multi-Scale WBF TTA`**, **hard-locked at confidence threshold `0.20` from Validation**) was evaluated **once** on Test. **Figure 5.6** strictly separates the Validation ablation progression (a) from the Held-Out Test benchmark comparison (b), without mixing splits.

![Figure 5.6: Separated Validation ablation progression (a) and Held-Out Test comparison against the reference paper (b).](figures_en/ch5_fig6_ablation_ep50_vs_paper.png)

*Figure 5.6: (a) Progression `E0 → E1 → E2 Milestone 50 single-pass → E2 Final 3-View WBF` on the same Validation set (`2,726` images); (b) Comparison on the same Held-Out Test set (`2,692` images) across the reference paper (`YOLOv8n @ 640 / 1200`), the single-pass reference milestone (`E2 Ep 28`), and the final configuration (`E2 Milestone 50 + 3-View WBF TTA`).*

**Table 5.5:** Comparison on the identical `SoccerNet_v3_H250` Held-Out Test set (`2,692` images) against the reference study (Moutselos & Maglogiannis 2023, Table I).

| Model (Test Set — `2,692` images) | Passes / Params | Person AP11 | Person COCO mAP | **Ball AP11** | **Ball AP@0.5** | **Ball COCO mAP** | **Ball Center R (`r=5px`)** | Ball Center F1 (`r=5px`) | 0-Ball FP/img (`N=584`) |
| :--- | :---: |---:|---:|---:|---:|---:|---:|---:|---:|
| FootAndBall retrained *(Moutselos 2023)* | 1 pass / 0.20M | 0.3905 | 0.1045 | 0.0165 | — | 0.0029 | 0.6780 | — | — |
| YOLOv8n COCO pretrained @ `640` *(Moutselos 2023)* | 1 pass / 3.01M | 0.7127 | 0.5195 | 0.1333 | — | 0.0370 | 0.1180 | — | — |
| YOLOv8n fine-tuned @ `640` *(Moutselos 2023)* | 1 pass / 3.01M | 0.9052 | 0.6824 | 0.3093 | — | 0.1207 | 0.4100 | — | — |
| **YOLOv8n fine-tuned @ `1200`, Ep 56 *(Moutselos 2023)*** | **1 pass / 3.01M** | **0.9058** | **0.7025** | **0.5361** | — | **0.2362** | **0.7070** | — | — |
| *E2 single-pass — YOLO26n @ `1280` (Ep 28, single-pass ref.)* | *1 pass / 2.39M* | *0.9054* | *0.7123* | *0.6301* | *0.6305* | *0.2745* | *0.7467* | *0.7848* | *0.1849* |
| **E2 Final — YOLO26n Milestone 50 + 3-View WBF TTA ★** | **3 passes / 2.39M** | **0.9058** *(tied at AP11 ceiling; AP@0.5: 0.9728)* | **0.7254** *(+0.0229)* | **0.6576** *(+0.1215)* | **0.6660** | **0.3091** *(+0.0729)* | **0.7827** *(+7.57 pts)* | **0.8150** *(P=85.0%)* | **0.1884** *(82.0% clean)* |

- **Primary Held-Out Test Results (at locked threshold `0.20`):** The final model achieves **`Ball AP@0.5 = 0.6660`**, **`Ball AP11 = 0.6576`** (`+0.1215` over `0.5361`), **`Ball COCO mAP = 0.3091`** (`+0.0729` over `0.2362`), **`Ball Center r = 5 px Recall = 78.27%`** (`+7.57 percentage points` over `70.70%`, `Precision = 85.01%`, **`F1 = 81.50%`**), **`Person COCO mAP = 0.7254`** (`+0.0229` over `0.7025`, `Person AP@0.5 = 0.9728`), **`0-Ball FP/img = 0.1884`** (`82.0%` clean images), and **Overall mAP@0.5 = `0.8194`**. At radius `r = 10 px`, Recall reaches **`81.50%`** with `Precision = 88.51%` and `F1 = 84.86%` *(note that `81.50%` appearing for both F1 at `r = 5 px` and Recall at `r = 10 px` is an exact mathematical coincidence between two independent quantities verified from the TP/FP/FN counts)*. For **`Person AP11 = 0.9058`**, our model **ties (does not exceed)** the reference paper's `0.9058` — an expected consequence of the `10/11 ≈ 0.9091` mathematical ceiling of 11-point AP whenever max Recall `< 1.0` (Section 2.3), not a transcription error.
- **Fairness Assessment When Comparing with the Reference Paper:** When interpreting gains over `YOLOv8n @ 1200` (Table I), four experimental differences must be disclosed transparently: (1) our final configuration executes **3 inference passes (3-View WBF TTA, `~93–100 ms/image`)** to maximize offline accuracy rather than 1 pass — under a **fairer single-pass comparison**, the single-pass `E2 Ep 28` milestone (`1280`, with `20.5%` fewer parameters) still surpasses the paper baseline (`Ball AP11 +0.094`, `Ball COCO mAP +0.038`, `Recall +4.0 pts`, `Person COCO mAP +0.010`); (2) `1280` input is slightly larger than `1200`; (3) official YOLO26 pretrained weights use **Objects365 + COCO** whereas YOLOv8n used COCO; and (4) evaluation hardware (`RTX 4060 Laptop` / `A100` vs. `RTX 3080`) and our independent metric evaluator were not directly calibrated against the paper's raw prediction outputs. Because multiple factors vary simultaneously across the two model families, we do not attribute the gain solely to STAL or MuSGD, but rather view it as the combined benefit of the entire pipeline.
- **Generalization Audit (`Validation vs. Test`) & Cross-League Stability (Table 5.6):** The Validation-to-Test gap is very small — `Ball AP@0.5` shifts by `-0.0082` (`0.6742 → 0.6660`), `Ball Center r = 5 px Recall` rises slightly (`77.78% → 78.27%`), `0-ball FP/img` edges down (`0.1985 → 0.1884`), and the `1920×1080` slice achieves `77.06%` Recall (close to `1280×720` at `79.00%`). Across the **5 leagues with substantial Test sample sizes (`321–773` images) out of 6 leagues in Test** (Ligue 1 has only `1` match / `46` images and is separated out rather than used for generalization claims), `Ball AP@0.5` remains stable in the `0.636–0.706` range and Recall within `74.3%–81.6%` despite marked Train-to-Test share shifts (e.g., Bundesliga doubles from `5.8%` to `11.9%` while maintaining `AP@0.5 = 0.6358`, and La Liga shifts from `20.2%` to `28.7%` at `0.6741`).

**Table 5.6:** Cross-league stability audit (*League Shift Audit*) of the final configuration on the Held-Out Test set (`2,692` images) with Train vs. Test share.

| League in Test Set | Train / Test Share (%) | Test Images (`N`) | GT Balls | Ball AP@0.5 | Ball COCO mAP | Center R (`r=5px`) | Center F1 (`r=5px`) |
| :--- | :---: |---:|---:|---:|---:|---:|---:|
| English Premier League (EPL) | `23.9%` / `17.9%` | 483 | 366 | **0.7060** | 0.3206 | 79.78% | 0.8343 |
| La Liga (Spain) | `20.2%` / `28.7%` | 773 | 634 | **0.6741** | 0.3192 | 74.45% | 0.7913 |
| UEFA Champions League | `23.9%` / `23.0%` | 619 | 490 | **0.6661** | 0.2968 | **81.63%** | **0.8439** |
| Serie A (Italy) | `15.7%` / `16.7%` | 450 | 322 | **0.6469** | 0.3018 | 80.75% | 0.8176 |
| Bundesliga (Germany) | `5.8%` / `11.9%` | 321 | 257 | **0.6358** | 0.3142 | 74.32% | 0.7733 |
| *Ligue 1 (France — `1` match only, separated)* | *`10.5%` / `1.7%`* | *46* | *39* | *0.8946* | *0.4985* | *89.74%* | *89.74%* |

---

## 5.5 Qualitative Inference Demonstration (Before / After Fine-Tuning)

**Figure 5.7** displays qualitative inference comparisons on **4 frames drawn from the Validation set** (no Test frames are used), directly comparing **Baseline E0** (`@ 640`) against single-pass fine-tuned **E2** (`@ 1280`, intermediate milestone Ep 28):
1. **Ultra-small ball in `1080p` live view (Real Madrid vs. Napoli):** E0 misses the ball and detects only `8` players; E2 accurately detects the ball and all `16` players.
2. **Heavily overlapping ball at a player's feet (Chelsea vs. Swansea, `IoA ≥ 0.5`):** E0 misses completely; E2 cleanly separates both the player and the ball beside the foot via high-resolution `1280` features on the End-to-End NMS-free architecture.
3. **High-speed *motion-blur* ball + diving goalkeeper (Villarreal vs. Real Madrid):** E0 misses both the streaked ball and the horizontal goalkeeper (`0` balls, `10` persons); E2 accurately detects the blurred ball, the diving goalkeeper, and all `19` persons.
4. **Negative `0-ball` frame (Arsenal vs. Southampton):** E0 falsely flags the white penalty spot on the grass as a ball (confidence `0.42`); E2 produces a completely clean output (`0` balls, `8` persons).

![Figure 5.7: Qualitative inference demonstration on the Validation set comparing Baseline E0 (left) and single-pass E2 (right) across 4 real-world scenarios.](figures_en/ch5_fig7_demo_e0_vs_e2.jpg)

*Figure 5.7: Qualitative comparison on 4 Validation frames between Baseline E0 and single-pass E2 (`1280`, Ep 28): tiny 1080p ball, ball at player's feet, motion-blurred ball, and negative 0-ball image.*

---

## 5.6 7-Axis Slice Error Analysis, Train Label Audit, and Video Tracking Prototype

### 7-Axis Slice Error Analysis and Error Gallery
Linking Validation predictions (unified RTX 4060 evaluation) to EDA scenario tags, **Figure 5.8** and **Table 5.7** decompose ball detection performance across **7 slice axes** from E0 → E1 (Ep 68) → E2 Milestone 50 single-pass → E2 Final 3-View WBF TTA. Statistical reliability is stratified into three explicit tiers: `N < 20` (*insufficient sample — no conclusion*), `20 ≤ N < 100` (*small sample — ~`±6–7 percentage-point` uncertainty, directional reference only*, applicable to the frame-edge slice `N = 46`), and `N ≥ 100` (*adequate sample for analysis*).

![Figure 5.8: Ball detection Recall gains across pipeline stages on key Validation slices.](figures_en/ch5_fig7_slice_improvement_80ep.png)

*Figure 5.8: Ball detection Recall gains across the hardest Validation slices — heavily overlapping balls improve 20.2× over E0 (`3.2% → 64.7%`), and 1080p images climb from `20.4% → 71.9% → 75.0%`.*

**Table 5.7:** Per-slice `ball` detection performance across 7 axes on the Validation set (`2,726` images, unified RTX 4060 evaluation). *(Note: the Size axis is grouped by **raw pre-resize pixel size**.)*

| Slice Axis | Slice Value | Images (`N`) | GT Balls | Sample Reliability | **E0** AP@0.5 / R@5px | **E1 (Ep 68)** AP@0.5 / R@5px | **E2 Milestone 50 (`1280`)** AP@0.5 / R@5px | **E2 Final (3-View TTA)** AP@0.5 / R@5px | **E2 Final** F1 (`r=5px`) | Gain `E0→Final` |
| :--- | :--- |---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| **Overlap** | Isolated ball (`IoA = 0`) | 1,117 | 1,118 | Adequate | `0.357` / `40.2%` | `0.657` / `73.7%` | `0.767` / `82.5%` | **`0.783` / `85.1%`** | **0.882** | **+44.9 pts** |
| | Light player contact | 366 | 367 | Adequate | `0.075` / `10.1%` | `0.440` / `60.8%` | `0.627` / `76.6%` | **`0.647` / `81.2%`** | **0.855** | **+71.1 pts** |
| | **Heavy overlap (`IoA ≥ 0.5`)** | **719** | **720** | Adequate | `0.022` / `3.2%` | `0.233` / `29.2%` | `0.494` / `61.3%` | **`0.546` / `64.7%`** | **0.756** | **+61.5 pts (20.2×)** |
| | No ball *(FP/img)* | 524 | 0 | Adequate | `0.1927` | **`0.1317`** | `0.1775` | `0.1985` *(0.158@0.25)* | — | — |
| **Raw Size** | Tiny (`< 10 px`) | 418 | 418 | Adequate | `0.184` / `19.9%` | `0.542` / `58.9%` | `0.711` / `76.3%` | **`0.748` / `78.9%`** | **0.865** | **+59.0 pts** |
| | Small (`10–16 px`) | 999 | 1,001 | Adequate | `0.210` / `21.9%` | `0.522` / `58.0%` | `0.725` / `76.9%` | **`0.754` / `79.6%`** | **0.868** | **+57.7 pts** |
| | Medium (`16–32 px`) | 589 | 589 | Adequate | `0.170` / `25.3%` | `0.432` / `56.7%` | `0.559` / `74.0%` | **`0.587` / `78.4%`** | **0.842** | **+53.1 pts** |
| | Large close-up (`≥ 32 px`) | 196 | 197 | Adequate | `0.258` / `29.4%` | `0.489` / `48.7%` | `0.567` / `60.4%` | **`0.579` / `64.0%`** | **0.648** | **+34.6 pts** |
| **Resolution** | `1280×720` | 1,876 | 1,530 | Adequate | `0.204` / `24.2%` | `0.493` / `59.5%` | `0.646` / `75.8%` | **`0.679` / `79.0%`** | **0.831** | **+54.8 pts** |
| | **`1920×1080`** | **850** | **675** | Adequate | `0.145` / `20.4%` | `0.452` / `51.4%` | `0.641` / `71.9%` | **`0.669` / `75.0%`** | **0.791** | **+54.6 pts** |
| **Frame Type** | Wide-angle live (`live`) | 1,699 | 1,358 | Adequate | `0.142` / `19.2%` | `0.436` / `55.2%` | `0.613` / `74.5%` | **`0.644` / `78.0%`** | **0.829** | **+58.8 pts** |
| | Close-up replay (`replay`) | 1,027 | 847 | Adequate | `0.255` / `29.3%` | `0.546` / `59.9%` | `0.693` / `74.6%` | **`0.722` / `77.5%`** | **0.801** | **+48.2 pts** |
| **Position** | Center / Edge (`≤ 10%`) | 2,156 / 46 | 2,158 / 47 | Adequate / **Small** *(±6–7 pts)* | `22.9%` / `31.9%` | `57.0%` / `55.3%` | `74.8%` / `63.8%` | **`77.9%` / `70.2%`** | `0.841` / `0.776` | **+55.0 / +38.3** |
| **Density** | Crowded (`> 18`) / Medium / Sparse | 412 / 1,647 / 652 | 338 / 1,299 / 553 | Adequate | `15.7%` / `21.0%` / `31.3%` | `56.2%` / `54.2%` / `63.7%` | `75.4%` / `73.5%` / `76.5%` | **`78.4%` / `77.0%` / `79.4%`** | `0.820` / `0.819` / `0.818` | **+62.7 / +56.0 / +48.1** |
| | `0 persons` | 15 | 15 | `N < 20` *(inconclusive)* | `0.845` / `66.7%` | `0.991` / `73.3%` | `1.000` / `73.3%` | `1.000` / `73.3%` | `0.710` | *(inconclusive)* |

*Note on the resolution mechanism (`E1 → E2`) along the Raw Size axis:* Recall gains occur evenly across all three small and medium ball bins (`+17.4 pts` for `< 10 px`, `+18.9 pts` for `10–16 px`, and `+17.3 pts` for `16–32 px`). This indicates that scaling input from `640 → 1280` does not act solely on the `< 8 px` threshold, but broadly raises pixel density along ball boundaries and reduces quantization error (noting also that raw `16–24 px` balls in `1080p` frames scaled by `1/3` down to `640` still shrink to `5.3–8.0 px`).

Visual inspection of representative failure cases in the diagnostic gallery (**Figure 5.9**) identifies **4 root-cause error categories**:
1. **Heavy ball–player overlap (`IoA ≥ 0.5`):** Although Recall rose **`20.2×`** over E0 (`3.2% → 64.7%`), this group still accounts for **`254 / 490` (`51.8%`) of all remaining FNs** of the final configuration on Validation (`65.9%` of FNs involve player proximity when light contact is included).
2. **Domain-specific white/round pitch confounders (True FPs — Figures 5.9b, 5.9c):** Primarily **white goalkeeper gloves during dives** (Dortmund vs. Darmstadt) and **blurred hands near the turf** in close-up replays (Elche vs. Real Madrid).
3. **Limitation of the `r = 5 px` criterion on large close-up balls (`≥ 32 px` — Figure 5.9a):** In many cases (e.g., Villarreal vs. Real Madrid, Toulouse vs. Paris SG, Lille vs. Paris SG), the detector localizes the ball tightly (`IoU > 0.70`), yet because `50–200 px` balls have loose ground-truth boxes, a `6–8 px` center offset fails `r = 5 px` (relaxing to `r = 10 px` raises Held-Out Test Recall to **`81.50%`**).
4. **Ground Truth annotation noise in `SoccerNet_v3_H250` (Figure 5.9d):** Frames labeled `0-ball` that actually contain a visible ball missed by annotators (Paris SG vs. Nantes), or ground-truth boxes drawn substantially wider than the actual ball (Southampton vs. Chelsea).

![Figure 5.9: Error Gallery excerpts (with 4× zoom insets) illustrating the 4 error root-cause categories on Validation.](figures_en/ch5_fig_e2_error_gallery_2x2.jpg)

*Figure 5.9: Visual Error Gallery analysis: (a) limitation of the `r = 5 px` radius on a large motion-blurred ball; (b, c) True FPs caused by white goalkeeper gloves / hands near the grass; (d) GT label noise omitting a real ball.*

### Label-Conflict Audit on the Training Set (`14,358` Images)
To investigate whether large-scale systematic labeling errors exist in the training set, we ran `E2 Milestone 50` across all **`14,358` Train images** (read-only, without modifying the source dataset) to flag all high-confidence **`> 0.60`** ball predictions conflicting with ground-truth annotations:
- Identified **`76 / 14,358` images (`0.53%`)** with high-confidence (`> 0.60`) ball conflicts, grouped into 3 visually verified categories:
  1. **`45` cases of loose or shifted GT boxes (`IoU < 0.30` despite center distance `≤ 15 px`):** For example, *Manchester City vs. Leicester* (confidence `0.806`), where the prediction hugs the ball tightly while the GT box is ~3× wider (`IoU = 0.10`).
  2. **`26` cases of missed ball labels on `0-ball` frames:** For example, *Ath. Bilbao vs. Barcelona* (confidence `0.820`), where a white ball is clearly visible mid-air yet the frame is labeled ball-free.
  3. **`5` cases of distant mislabeling (`> 15 px`, `IoU = 0`):** For example, *Napoli vs. Pescara* (confidence `0.802`), where the annotator labeled a player's orange boot as the ball while the real ball lay `133 px` away.
- **Proper Interpretation and Pipeline Decision:** Because the auditing model was itself trained on this Train split (and may have memorized part of the label noise), `0.53%` must be interpreted strictly as a **lower bound on high-confidence label conflicts**, rather than implying that the training set is "99.5% clean." Nevertheless, the result rules out large-scale systematic annotation failure → manual relabeling of `76` samples for immediate retraining is unnecessary. Furthermore, the large gap between `Ball COCO mAP` (`0.3091`) and `Center Recall r = 5 px` (`78.27%`) on Validation/Test **stems primarily from the extreme sensitivity of IoU at `0.75–0.95` thresholds on small `~16 px` objects (Figure 2.2)**; the `45` loose-box cases in Train serve only as auxiliary evidence of box-tightness inconsistency rather than a direct explanation of the Validation/Test `AP@0.5:0.95` ceiling.

### Video Temporal Tracking Layer Prototype (Task 2 — ByteTrack & Ball Kalman)
Because over half of the remaining FNs of the final configuration (`51.8%`) fall into the heavy ball–player overlap slice (`IoA ≥ 0.5` — noting that 2D box overlap does not always equate to full optical occlusion) and many FPs are transient single-frame white distractors, single-frame detection approaches its structural limit. We built a **Video Temporal Tracking Layer prototype** combining three mechanisms:
1. **Single-Frame False-Positive Filtering:** Combines a velocity-gated Kalman spatial gate [12] with multi-frame confirmation for medium-confidence detections to reject single-frame transient false positives far from the trajectory (such as goalkeeper gloves).
2. **Short-Horizon Ball Gap Interpolation (`1–5` Frames):** When the ball disappears for `1` to `5` consecutive frames between two kinematically plausible anchor detections (excluding shot cuts), the Kalman filter paired with **smooth Hermite interpolation** reconstructs ball position and velocity; if the gap exceeds `5` frames, bridging stops to prevent fabricated trajectories.
3. **Player Tracking via ByteTrack [7]:** Two-stage association matching high-confidence detections first and leveraging low-confidence detections for active tracks to maintain consistent player IDs across crowded duels.

**Verification Scope and Limitations:** Because `SoccerNet_v3_H250` consists of **independent still images** (rather than continuous ID-labeled video sequences), the tracking prototype has so far only undergone **mechanical verification on controlled synthetic scenarios and short test video clips**: confirming rejection of off-trajectory single-frame FPs, bridging of a short occlusion gap (3 consecutive frames in the test scenario), non-interpolation across a long `8`-frame outage, and stable player ID retention during temporary confidence dips. These checks are **insufficient for quantitative claims of real-world tracking accuracy**; benchmark evaluation using standard MOT metrics (`MOTA`, `IDF1`, `HOTA`) on an ID-labeled video dataset such as *SoccerNet-Tracking* [4] is designated as the mandatory next validation step.

---

## 5.7 Limitations of the Current System

1. **Lack of Quantitative MOT Evaluation on Standard Video Sequences and `> 5`-Frame Occlusion Limit:** The Task 2 tracking prototype has only been mechanically verified on synthetic scenarios and short test clips (not yet benchmarked with `MOTA`, `IDF1`, `HOTA` on *SoccerNet-Tracking*); occlusions exceeding `5` frames or balls leaving the camera view require longer-horizon nonlinear trajectory prediction models.
2. **Trade-Off Between Maximum Accuracy, False-Positive Rate, and End-to-End Speed:** The **3-View WBF TTA** profile maximizes offline accuracy (`~10.8 FPS`), but slightly raises `0-ball FP/img` to `0.1985` on Validation (vs. `0.1317` for E1). Single-pass `1408`/`1536` mode reaches `~24–30 FPS` for the **detector alone** (trading off `~1.1–1.5%` Ball AP@0.5 relative to 3-View TTA and excluding tracking plus video decoding/encoding overhead).
3. **Domain Scope and Player Role Aggregation:** Data originates from professional European broadcasts during 2014–2017 (not yet tested on amateur camera angles or artificial turf); the `person` class currently aggregates both teams' outfield players, goalkeepers, referees, and coaching staff.

---

# CHAPTER 6: CONCLUSION AND FUTURE WORK

## 6.1 Conclusion

This project has completed the mandatory objective (**Task 1: Player and Ball Detection**) and built an extended prototype (**Task 2: Multi-Object & Ball Trajectory Tracking for Video**) backed by five quantitative findings:
1. **Controlled Deep Learning Pipeline with Strict Model-Selection Isolation:** Audited `19,786` images (`0` match leakage), removed `10` exact content duplicates from Train, executed the controlled loop `E0 → E1 (80 ep) → E2 (full 80 ep)`, and completely isolated the Held-Out Test set from all model, checkpoint, and threshold decisions.
2. **Empirical Results Strongly Align with the EDA Resolution Hypothesis and Unified `BallRank` Checkpoint Selection:** Raising resolution `640 → 1280` (reducing `< 8 px` balls from `59.5%` to `2.5%`) lifts Validation `Ball AP@0.5` from `0.4816 → 0.6443` and yields uniform Recall gains across small and medium ball groups; 80-epoch convergence analysis shows saturation across Ep 50–65 and mild localization overfitting in Ep 71–80, locking **Checkpoint Milestone 50 (Epoch 51)** (#1 `BallRank`, highest Center F1, and lowest `0-ball FP/img` at `0.1756` among candidates).
3. **Training-Free Accuracy Gains via Small-Object-Aware Inference Optimization:** Designing **3-View Multi-Scale WBF TTA** (`1280` + horizontal flip + `1536`, class-wise WBF fusion) adds **`+2.98%` Ball AP@0.5 (`0.6742`)** and **`+3.22%` Recall (`77.78%`)** on Validation (trading off `92.9 ms` latency and `0-ball FP/img = 0.1985`, still within `≤ 0.25`), while clarifying why standard downscaling TTA degrades small-object performance.
4. **Held-Out Test (`2,692` Images) Surpasses the Reference Paper Across All `ball` Metrics and `Person COCO mAP`:** At the locked Validation threshold `0.20`, the final configuration **E2 (Milestone 50 + 3-View WBF TTA)** achieves **`Ball AP@0.5 = 0.6660`**, **`Ball AP11 = 0.6576`** (`+0.1215` over `0.5361`), **`Ball COCO mAP = 0.3091`** (`+0.0729`), **`Ball Center r = 5 px Recall = 78.27%`** (`+7.57 pts`, `F1 = 81.50%`, `r = 10 px Recall = 81.50%`), **`Person COCO mAP = 0.7254`** (`+0.0229`, `Person AP@0.5 = 0.9728`), and ties at the saturation ceiling **`Person AP11 = 0.9058`** (transparently noting the 3-pass inference setup and Objects365 + COCO pretraining; meanwhile, the single-pass reference `E2 Ep 28` with `20.5%` fewer parameters still surpasses the paper baseline on the target metrics).
5. **Closed-Loop 7-Slice Error Analysis → Train Label-Conflict Audit → Video Tracking Prototype:** Auditing `14,358` Train images established a `0.53%` (`76` cases) lower bound on high-confidence label conflicts (ruling out large-scale systematic errors), while building and mechanically verifying the **ByteTrack + Ball Kalman & `1–5` frame interpolation** prototype ready for formal MOT evaluation next.

---

## 6.2 Future Work

1. **Quantitative MOT Evaluation for Task 2 on Standard Video Benchmarks:** Evaluate the ByteTrack + Ball Kalman prototype on *SoccerNet-Tracking* [4] using `MOTA`, `IDF1`, and `HOTA`, while measuring full end-to-end throughput including video decoding, detection, and tracking.
2. **Short Motion-Blur Mitigation Pilot (`E5 Pilot`):** Given additional GPU budget for Task 1, execute a `20`-epoch pilot reducing aggressive scale jitter (`0.25`, lowering Mosaic to `0.5`) paired with *Motion Blur* augmentation; scale up to a full run only if it clearly outperforms E2 on Validation.
3. **High-Throughput Quantized Inference Optimization:** Optimize inference computation graphs at lower numerical precision to accelerate high-resolution long-video throughput.
4. **Complete the Automated Tactical Analytics Chain (Task 3 → Task 5):** Following reference pitch-analysis architectures such as Football-PitchVision [13], connect Detection + Tracking outputs directly into **Team Assignment** (separating both teams, goalkeepers, and referees via jersey colors / visual embeddings) → **Pitch Keypoint Mapping** (Homography projection onto a 2D pitch template) → **Automated Tactical Statistics** (distance covered, player speed, possession share, and team formations).

---

# REFERENCES

1. Moutselos, K., & Maglogiannis, I. (2023). *Setting a Baseline for long-shot real-time Player and Ball detection*. arXiv preprint arXiv:2311.06892. https://arxiv.org/pdf/2311.06892
2. Moutselos, K., & Maglogiannis, I. (2023). *SoccerNet_v3_H250 (Version 1.0)* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.7808511 (CC BY 4.0).
3. Cioppa, A., Deliège, A., Giancola, S., Ghanem, B., & Van Droogenbroeck, M. (2022). *Scaling up SoccerNet with multi-view spatial localization and re-identification (SoccerNet-v3)*. In *Proceedings of the IEEE/CVF CVPR Workshops (CVPRW)*, 2022. https://pmc.ncbi.nlm.nih.gov/articles/PMC9210334
4. Cioppa, A., Giancola, S., Deliège, A., Kang, L., Zhou, X., Cheng, Z., Ghanem, B., & Van Droogenbroeck, M. (2022). *SoccerNet-Tracking: Multiple Object Tracking Dataset and Benchmark in Soccer Videos*. In *CVPRW 2022* (arXiv:2204.06918). https://arxiv.org/pdf/2204.06918
5. Komorowski, J., Kurzejamski, G., & Sarwas, G. (2020). *FootAndBall: Integrated player and ball detector*. In *Proceedings of VISIGRAPP / VISAPP 2020*.
6. Solovyev, R., Wang, W., & Gabruseva, T. (2021). *Weighted Boxes Fusion: Ensembling boxes from different object detection models*. *Image and Vision Computing*, 107, 104117.
7. Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., Luo, P., Liu, W., & Wang, X. (2022). *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*. In *ECCV 2022*.
8. Akyon, F. C., Altinuc, S. O., & Temizel, A. (2022). *Slicing Aided Hyper Inference and Fine-Tuning for Small Object Detection (SAHI)*. In *IEEE ICIP 2022*.
9. Jocher, G., Qiu, J., Liu, M., Lyu, S., Akyon, F. C., & Kalfaoglu, M. E. (2026). *Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models*. arXiv preprint arXiv:2606.03748. https://arxiv.org/abs/2606.03748
10. Zhao, Y., Lv, W., Xu, S., Wei, J., Wang, G., Dang, Q., Liu, Y., & Chen, J. (2024). *DETRs Beat YOLOs on Real-Time Object Detection*. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2024)*.
11. Robinson, I., Robicheaux, P., Popov, M., Ramanan, D., & Peri, N. (2026). *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*. In *International Conference on Learning Representations (ICLR 2026)* (arXiv:2511.09554). https://arxiv.org/abs/2511.09554
12. Kalman, R. E. (1960). *A New Approach to Linear Filtering and Prediction Problems*. *Journal of Basic Engineering*, 82(1), 35–45.
13. Football-PitchVision Open-Source Pipeline Reference. https://github.com/DesusLove/Football-PitchVision
14. Football video analysis workflow study (Finnish First Division). https://jyx.jyu.fi/bitstreams/c64e12c2-5cf7-4c72-93fa-419eb01bcf97/download
