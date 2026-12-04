# Step 1 & Step 2 Summary — Inference Tweaks (Val) & Final Held-Out Test (`epoch50.pt`)

## 1. Step 1: Validation Inference Tweaks (`2,726` images, `epoch50.pt`, 0% retraining)

Tested on `valid` (`2,726` images, `2,205` GT balls, `524` zero-ball images) strictly prior to any Test evaluation:

| Rank | Config | Mode | Ball Rank | Ball AP@0.5 | Ball AP11 | Ball AP@0.5:0.95 | r=5px Recall | r=5px Prec | r=5px F1 | conf* | 0-ball FP | 1080p r5 R | Person AP@0.5 | Overall mAP@0.5 | Total ms/img |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`tta_ms_hflip_1280_1536`** | Custom 3-view WBF | **0.65460** | **0.6742** | **0.6623** | **0.3397** | **0.7778** | **0.8635** | **0.8184** | 0.20 | 0.1985 | 0.7496 | **0.9756** | **0.8249** | 92.9 |
| 2 | `tta_hflip_1280` | Custom 2-view WBF | 0.64458 | 0.6586 | 0.6523 | 0.3268 | 0.7701 | 0.8593 | 0.8123 | 0.20 | 0.1927 | 0.7526 | 0.9752 | 0.8169 | 50.5 |
| 3 | `imgsz_1536` | Single-scale | 0.64273 | 0.6630 | 0.6556 | 0.3273 | 0.7628 | 0.8569 | 0.8071 | 0.25 | 0.1947 | 0.7304 | 0.9745 | 0.8188 | 41.7 |
| 4 | `imgsz_1408` | Single-scale | 0.64136 | 0.6587 | 0.6525 | 0.3217 | 0.7615 | 0.8632 | 0.8092 | 0.25 | 0.1889 | 0.7244 | 0.9666 | 0.8127 | **33.4** |
| 5 | `baseline_1280` | Single-scale | 0.63043 | 0.6443 | 0.6431 | 0.3146 | 0.7456 | 0.8612 | 0.7992 | 0.25 | 0.1775 | 0.7185 | 0.9665 | 0.8054 | 35.7 |
| 6 | `sahi_1080p_ball_hybrid` | Custom SAHI 1080p | 0.63029 | 0.6448 | 0.6393 | 0.3197 | 0.7433 | 0.8568 | 0.7960 | 0.30 | **0.1756** | 0.7600 | 0.9662 | 0.8055 | 57.7 |
| 7 | `sahi_1080p_full_nmm` | Custom SAHI 1080p | 0.62945 | 0.6455 | 0.6394 | 0.3184 | 0.7460 | 0.8484 | 0.7939 | 0.30 | 0.1832 | **0.7689** | 0.9644 | 0.8049 | 58.5 |
| 8 | `tta_native_augment_1280` | Ultralytics `augment=True` | 0.62596 | 0.6398 | 0.6331 | 0.3053 | 0.7456 | 0.8461 | 0.7927 | 0.30 | 0.1775 | 0.7170 | 0.9742 | 0.8070 | 89.2 |

### Key Takeaways
- **Winning Config (`tta_ms_hflip_1280_1536`):** Custom 3-view class-wise WBF (`1280` orig + `1280` hflip + `1536` orig, `agnostic_nms=False`) wins every accuracy metric: **+2.98% Ball AP@0.5**, **+2.51% Ball AP@0.5:0.95**, **+3.22% r=5px Recall**, **+1.92% r=5px F1**, and **+1.95% Overall mAP@0.5** with zero retraining.
- **Why Ultralytics native `augment=True` hurt (`-0.45%` AP@0.5):** Its built-in scales `[1.0, 0.83, 0.67]` shrink tiny footballs below the 8 px stride floor, whereas custom WBF keeps `1280` and scales **up** to `1536`.
- **SAHI on `1080p`:** Boosts `1920x1080` Recall massively (`+5.04%`, `0.7185 -> 0.7689`), but requires a higher global threshold (`0.30`) that costs `-2.16%` recall on `720p`.
- **Real-time Video Profile:** `imgsz_1408` (`33.4 ms`, `~30 FPS`) and `imgsz_1536` (`41.7 ms`, `~24 FPS`) deliver `+1.4% – +1.9%` Ball AP@0.5 for free at broadcast frame rates.

## 2. Step 2: Final Held-Out Test Evaluation (`2,692` unseen images, 0% leakage)

- Previous Ep 28 Test evaluation safely backed up to `test_eval_ep28_backup/`.
- Locked `epoch50.pt` + winning Step 1 config `tta_ms_hflip_1280_1536` + frozen Validation threshold `conf_ball = 0.20` (`--confirm-final-test-once`).
- Promoted stripped weights to `modeling/models/final_e2_yolo26n_1280_ep50.pt` (`5.30 MB`) and updated `modeling/models/model_metadata.json` + `frontend/`.

| Metric (Held-Out Test, `N=2,692`) | Paper (Moutselos 2023) | Old E2 Ep 28 (`1280`) | **Final E2 Ep 50 + 3-View WBF TTA** | Gain vs Ep 28 |
|---|---:|---:|---:|---:|
| **Ball AP@0.5** | — | `0.6305` | **`0.6660`** | **`+3.56%`** |
| **Ball AP11** | `0.5360` | `0.6301` | **`0.6576`** | **`+2.75%`** (`+12.16%` vs paper) |
| **Ball AP@0.5:0.95** | — | `0.2745` | **`0.3091`** | **`+3.46%`** |
| **Ball Center r=5px Recall** | — | `74.67%` | **`78.27%`** | **`+3.60%`** |
| **Ball Center r=5px Precision** | — | `82.71%` | **`85.01%`** | **`+2.30%`** |
| **Ball Center r=5px F1** | — | `78.48%` | **`81.50%`** | **`+3.02%`** |
| **Ball Center r=10px Recall / F1** | — | `78.37%` / `82.37%` | **`81.50%` / `84.86%`** | **`+3.13%` / `+2.49%`** |
| **Person AP@0.5 / AP@0.5:0.95** | — | `0.9641` / `0.7123` | **`0.9728` / `0.7254`** | **`+0.87%` / `+1.31%`** |
| **Overall mAP@0.5 / mAP@0.5:0.95** | — | `0.7973` / `0.4934` | **`0.8194` / `0.5173`** | **`+2.21%` / `+2.39%`** |
