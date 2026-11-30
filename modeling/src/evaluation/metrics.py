"""Ball-priority evaluation metrics and unified inference runner.

Implements consistent, library-independent metrics across all runs (E0–E5):
    - Per-class AP@0.5, AP@0.5:0.95 (COCO 101-point), AP11 (11-point IoU>0.5 matching Moutselos 2023)
    - Per-class Precision, Recall, F1 at explicit confidence thresholds
    - Ball Center-Distance Precision / Recall (r = 5 px matching paper Table I, plus r = 10 px)
    - Ball False Positives per zero-ball negative image (`fp_per_zero_ball_img`)
    - Validation-only confidence sweep for separate `conf_ball*` vs `conf_person`
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from tqdm import tqdm


@dataclass
class ImageEvalRecord:
    """Ground-truth and predicted boxes in pixel xyxy format for one image."""

    stem: str
    image_path: Path
    width: int
    height: int
    gt_boxes: np.ndarray      # shape [M, 4] xyxy float32
    gt_classes: np.ndarray    # shape [M] int64
    pred_boxes: np.ndarray    # shape [N, 4] xyxy float32
    pred_scores: np.ndarray   # shape [N] float32
    pred_classes: np.ndarray  # shape [N] int64
    infer_ms: float = 0.0
    total_ms: float = 0.0


def load_gt_boxes_px(label_path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Read YOLO normalized .txt label file and convert to pixel xyxy arrays."""
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    boxes = []
    classes = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        cid = int(float(parts[0]))
        xc, yc, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        x1 = (xc - w / 2.0) * width
        y1 = (yc - h / 2.0) * height
        x2 = (xc + w / 2.0) * width
        y2 = (yc + h / 2.0) * height
        boxes.append([x1, y1, x2, y2])
        classes.append(cid)

    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.asarray(boxes, dtype=np.float32), np.asarray(classes, dtype=np.int64)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape [len(boxes_a), len(boxes_b)] for xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ix1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    iy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    ix2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    iy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def compute_ap_coco101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute exact COCO 101-point interpolated Average Precision (matches pycocotools)."""
    if len(recalls) == 0:
        return 0.0
    mpre = np.flip(np.maximum.accumulate(np.flip(precisions)))
    x = np.linspace(0.0, 1.0, 101)
    inds = np.searchsorted(recalls, x, side="left")
    vals = np.where(inds < len(mpre), mpre[np.minimum(inds, len(mpre) - 1)], 0.0)
    return float(np.mean(vals))


def compute_ap11(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute 11-point interpolated AP (matches FootAndBall & Moutselos 2023 AP11)."""
    if len(recalls) == 0:
        return 0.0
    ap = 0.0
    for thr in np.linspace(0.0, 1.0, 11):
        mask = recalls >= thr
        ap += float(np.max(precisions[mask])) if np.any(mask) else 0.0
    return ap / 11.0


def evaluate_class_iou_metrics(
    records: list[ImageEvalRecord],
    class_id: int,
    conf_thr: float = 0.25,
) -> dict[str, Any]:
    """Compute AP11, AP@0.5, AP@0.5:0.95, and P/R/F1 at `conf_thr` for a single class."""
    iou_thresholds = np.round(np.arange(0.50, 0.96, 0.05), 2)

    gt_by_img: dict[str, np.ndarray] = {}
    all_preds: list[tuple[float, str, np.ndarray]] = []
    total_gt = 0

    for rec in records:
        gt_mask = rec.gt_classes == class_id
        gt_b = rec.gt_boxes[gt_mask]
        gt_by_img[rec.stem] = gt_b
        total_gt += len(gt_b)

        pred_mask = rec.pred_classes == class_id
        p_boxes = rec.pred_boxes[pred_mask]
        p_scores = rec.pred_scores[pred_mask]
        for sc, box in zip(p_scores, p_boxes):
            all_preds.append((float(sc), rec.stem, box))

    if total_gt == 0:
        return {
            "num_gt": 0,
            "num_pred_all": len(all_preds),
            "ap11": 0.0,
            "ap50": 0.0,
            "ap50_95": 0.0,
            "conf_thr": conf_thr,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }

    # Sort all predictions globally by descending score
    all_preds.sort(key=lambda item: item[0], reverse=True)
    n_pred = len(all_preds)
    if n_pred == 0:
        return {
            "num_gt": total_gt,
            "num_pred_all": 0,
            "ap11": 0.0,
            "ap50": 0.0,
            "ap50_95": 0.0,
            "conf_thr": conf_thr,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": total_gt,
        }

    # Pre-group predictions per image for fast vectorized IoU lookup
    tp_matrix = np.zeros((n_pred, len(iou_thresholds)), dtype=np.float32)
    matched_flags: dict[tuple[str, int], np.ndarray] = {}
    for stem, gt_b in gt_by_img.items():
        if len(gt_b) > 0:
            for t_idx in range(len(iou_thresholds)):
                matched_flags[(stem, t_idx)] = np.zeros(len(gt_b), dtype=bool)

    scores_arr = np.empty(n_pred, dtype=np.float32)
    for pred_i, (score, stem, pbox) in enumerate(all_preds):
        scores_arr[pred_i] = score
        gt_b = gt_by_img[stem]
        if len(gt_b) == 0:
            continue
        ious = compute_iou_matrix(pbox[None, :], gt_b)[0]
        order = np.argsort(-ious)
        for t_idx, iou_thr in enumerate(iou_thresholds):
            used = matched_flags[(stem, t_idx)]
            for gt_idx in order:
                if ious[gt_idx] < iou_thr:
                    break
                if not used[gt_idx]:
                    used[gt_idx] = True
                    tp_matrix[pred_i, t_idx] = 1.0
                    break

    ap_per_thr = []
    ap11_50 = 0.0
    for t_idx in range(len(iou_thresholds)):
        tp_cum = np.cumsum(tp_matrix[:, t_idx])
        fp_cum = np.cumsum(1.0 - tp_matrix[:, t_idx])
        recalls = tp_cum / float(total_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        ap_per_thr.append(compute_ap_coco101(recalls, precisions))
        if t_idx == 0:
            ap11_50 = compute_ap11(recalls, precisions)

    # Operating point P/R/F1 at IoU=0.50 and score >= conf_thr
    keep = scores_arr >= conf_thr
    tp_op = int(np.sum(tp_matrix[keep, 0]))
    fp_op = int(np.sum(keep)) - tp_op
    fn_op = total_gt - tp_op
    prec_op = tp_op / (tp_op + fp_op) if (tp_op + fp_op) > 0 else 0.0
    rec_op = tp_op / total_gt if total_gt > 0 else 0.0
    f1_op = 2.0 * prec_op * rec_op / (prec_op + rec_op) if (prec_op + rec_op) > 0 else 0.0

    return {
        "num_gt": total_gt,
        "num_pred_all": n_pred,
        "ap11": round(float(ap11_50), 5),
        "ap50": round(float(ap_per_thr[0]), 5),
        "ap50_95": round(float(np.mean(ap_per_thr)), 5),
        "conf_thr": float(conf_thr),
        "precision": round(float(prec_op), 5),
        "recall": round(float(rec_op), 5),
        "f1": round(float(f1_op), 5),
        "tp": tp_op,
        "fp": fp_op,
        "fn": fn_op,
    }


def match_ball_center_distance_single(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    radius_px: float,
    conf_thr: float,
) -> tuple[int, int, int, list[int], list[int]]:
    """Greedy center-distance matching for ball boxes within `radius_px`.

    Returns (tp, fp, fn, unmatched_gt_indices, fp_pred_indices_filtered).
    """
    keep = pred_scores >= conf_thr
    p_boxes = pred_boxes[keep]
    p_scores = pred_scores[keep]
    orig_indices = np.flatnonzero(keep)

    if len(p_scores) > 0:
        order = np.argsort(-p_scores)
        p_boxes = p_boxes[order]
        orig_indices = orig_indices[order]

    n_gt = len(gt_boxes)
    n_pred = len(p_boxes)
    if n_gt == 0:
        return 0, n_pred, 0, [], [int(i) for i in orig_indices]
    if n_pred == 0:
        return 0, 0, n_gt, list(range(n_gt)), []

    gt_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) * 0.5
    gt_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) * 0.5
    p_cx = (p_boxes[:, 0] + p_boxes[:, 2]) * 0.5
    p_cy = (p_boxes[:, 1] + p_boxes[:, 3]) * 0.5

    used_gt = np.zeros(n_gt, dtype=bool)
    tp = 0
    fp_indices: list[int] = []

    for pi in range(n_pred):
        dists = np.hypot(p_cx[pi] - gt_cx, p_cy[pi] - gt_cy)
        dists_masked = np.where(used_gt, np.inf, dists)
        best_gi = int(np.argmin(dists_masked))
        if dists_masked[best_gi] <= radius_px:
            used_gt[best_gi] = True
            tp += 1
        else:
            fp_indices.append(int(orig_indices[pi]))

    unmatched_gt = [int(i) for i in np.flatnonzero(~used_gt)]
    return tp, len(fp_indices), len(unmatched_gt), unmatched_gt, fp_indices


def evaluate_ball_center_sweep(
    records: list[ImageEvalRecord],
    radius_px: float = 5.0,
    conf_thresholds: list[float] | None = None,
    ball_class_id: int = 0,
) -> list[dict[str, Any]]:
    """Evaluate ball center-distance Precision/Recall & 0-ball FP rate across confidence thresholds."""
    if conf_thresholds is None:
        conf_thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]

    rows: list[dict[str, Any]] = []
    for conf_thr in conf_thresholds:
        tot_tp = tot_fp = tot_fn = 0
        zero_ball_imgs = 0
        fp_on_zero_ball = 0
        clean_zero_ball_imgs = 0
        correct_frames = 0

        for rec in records:
            gt_b = rec.gt_boxes[rec.gt_classes == ball_class_id]
            pmask = rec.pred_classes == ball_class_id
            p_b = rec.pred_boxes[pmask]
            p_s = rec.pred_scores[pmask]

            tp, fp, fn, _ug, _fpi = match_ball_center_distance_single(
                gt_boxes=gt_b,
                pred_boxes=p_b,
                pred_scores=p_s,
                radius_px=radius_px,
                conf_thr=conf_thr,
            )
            tot_tp += tp
            tot_fp += fp
            tot_fn += fn

            if len(gt_b) == 0:
                zero_ball_imgs += 1
                fp_on_zero_ball += fp
                if fp == 0:
                    clean_zero_ball_imgs += 1
                    correct_frames += 1
            else:
                if fn == 0 and fp == 0:
                    correct_frames += 1

        prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
        rec_v = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
        f1 = 2.0 * prec * rec_v / (prec + rec_v) if (prec + rec_v) > 0 else 0.0
        fp_per_neg = fp_on_zero_ball / zero_ball_imgs if zero_ball_imgs > 0 else 0.0
        pct_clean_neg = 100.0 * clean_zero_ball_imgs / zero_ball_imgs if zero_ball_imgs > 0 else 0.0
        pct_correct_frames = 100.0 * correct_frames / max(1, len(records))

        rows.append(
            {
                "radius_px": float(radius_px),
                "conf_ball": float(conf_thr),
                "tp": tot_tp,
                "fp": tot_fp,
                "fn": tot_fn,
                "precision": round(prec, 5),
                "recall": round(rec_v, 5),
                "f1": round(f1, 5),
                "zero_ball_imgs": zero_ball_imgs,
                "fp_on_zero_ball_imgs": fp_on_zero_ball,
                "fp_per_zero_ball_img": round(fp_per_neg, 4),
                "pct_zero_ball_clean": round(pct_clean_neg, 2),
                "pct_correct_ball_frames": round(pct_correct_frames, 2),
            }
        )
    return rows


def select_best_ball_conf(sweep_rows: list[dict[str, Any]], max_fp_per_neg: float = 0.25) -> dict[str, Any]:
    """Select best Validation `conf_ball*` prioritizing F1 / Recall while capping 0-ball false positives."""
    if not sweep_rows:
        return {}
    feasible = [r for r in sweep_rows if r["fp_per_zero_ball_img"] <= max_fp_per_neg]
    pool = feasible if feasible else sweep_rows
    return max(pool, key=lambda r: (r["f1"], r["recall"], -r["fp_per_zero_ball_img"]))


def run_inference_on_split(
    checkpoint_path: Path,
    images_dir: Path,
    labels_dir: Path,
    imgsz: int = 640,
    device: int | str = 0,
    half: bool = True,
    conf_infer: float = 0.01,
    agnostic_nms: bool = False,
    max_det: int = 300,
    coco_remap: dict[int, int] | None = None,
    limit: int | None = None,
    show_progress: bool = True,
) -> list[ImageEvalRecord]:
    """Run batch=1 inference across a split with tqdm progress bar and explicit class remap."""
    from ultralytics import YOLO

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = YOLO(str(checkpoint_path))
    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if limit is not None:
        image_files = image_files[:limit]

    from ultralytics.cfg import DEFAULT_CFG

    remap_int = {int(k): int(v) for k, v in coco_remap.items()} if coco_remap else None
    filter_classes = sorted(remap_int.keys()) if remap_int else None
    use_half = bool(half) and torch.cuda.is_available() and str(device) != "cpu"
    fp16_kwargs: dict[str, Any] = (
        {"quantize": 16} if (use_half and hasattr(DEFAULT_CFG, "quantize")) else ({"half": use_half} if not hasattr(DEFAULT_CFG, "quantize") else {})
    )

    records: list[ImageEvalRecord] = []
    desc = f"Eval [{checkpoint_path.name} @ {imgsz}]"
    for img_path in tqdm(image_files, desc=desc, unit="img", disable=not show_progress):
        t0 = time.perf_counter()
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        gt_boxes, gt_classes = load_gt_boxes_px(labels_dir / f"{img_path.stem}.txt", width=w, height=h)

        results = model.predict(
            source=img_bgr,
            imgsz=imgsz,
            conf=conf_infer,
            device=device,
            agnostic_nms=agnostic_nms,
            max_det=max_det,
            classes=filter_classes,
            verbose=False,
            **fp16_kwargs,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        res = results[0]
        speed = getattr(res, "speed", {}) or {}
        infer_ms = float(speed.get("inference", total_ms))

        boxes_obj = res.boxes
        if boxes_obj is not None and len(boxes_obj) > 0:
            xyxy = boxes_obj.xyxy.detach().cpu().numpy().astype(np.float32)
            scores = boxes_obj.conf.detach().cpu().numpy().astype(np.float32)
            cls_raw = boxes_obj.cls.detach().cpu().numpy().astype(np.int64)
            if remap_int is not None:
                keep_idx = [i for i, c in enumerate(cls_raw) if int(c) in remap_int]
                if keep_idx:
                    xyxy = xyxy[keep_idx]
                    scores = scores[keep_idx]
                    cls_mapped = np.array([remap_int[int(cls_raw[i])] for i in keep_idx], dtype=np.int64)
                else:
                    xyxy = np.zeros((0, 4), dtype=np.float32)
                    scores = np.zeros((0,), dtype=np.float32)
                    cls_mapped = np.zeros((0,), dtype=np.int64)
            else:
                cls_mapped = cls_raw
        else:
            xyxy = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
            cls_mapped = np.zeros((0,), dtype=np.int64)

        records.append(
            ImageEvalRecord(
                stem=img_path.stem,
                image_path=img_path,
                width=w,
                height=h,
                gt_boxes=gt_boxes,
                gt_classes=gt_classes,
                pred_boxes=xyxy,
                pred_scores=scores,
                pred_classes=cls_mapped,
                infer_ms=infer_ms,
                total_ms=total_ms,
            )
        )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return records


def summarize_evaluation(
    records: list[ImageEvalRecord],
    eval_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute complete per-class, center-distance, 0-ball FP, and latency metrics."""
    radii = [float(r) for r in eval_cfg.get("ball_center_radii_px", [5.0, 10.0])]
    conf_sweep = [float(c) for c in eval_cfg.get("conf_sweep_ball", [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50])]
    default_conf_person = float(eval_cfg.get("default_conf_person", 0.25))

    center_sweeps: dict[str, list[dict[str, Any]]] = {}
    for r_px in radii:
        center_sweeps[f"r{int(r_px)}px"] = evaluate_ball_center_sweep(
            records=records,
            radius_px=r_px,
            conf_thresholds=conf_sweep,
            ball_class_id=0,
        )

    primary_key = f"r{int(radii[0])}px"
    best_ball_op = select_best_ball_conf(center_sweeps[primary_key])
    best_conf_ball = float(best_ball_op.get("conf_ball", 0.25))

    ball_iou = evaluate_class_iou_metrics(records, class_id=0, conf_thr=best_conf_ball)
    person_iou = evaluate_class_iou_metrics(records, class_id=1, conf_thr=default_conf_person)

    infer_times = [r.infer_ms for r in records]
    total_times = [r.total_ms for r in records]
    # Skip first 5 warmup frames when computing mean latency if enough frames
    warm = 5 if len(infer_times) > 20 else 0

    return {
        "num_images": len(records),
        "ball_iou": ball_iou,
        "person_iou": person_iou,
        "overall_mAP50": round((ball_iou["ap50"] + person_iou["ap50"]) / 2.0, 5),
        "overall_mAP50_95": round((ball_iou["ap50_95"] + person_iou["ap50_95"]) / 2.0, 5),
        "best_ball_operating_point": best_ball_op,
        "recommended_conf_ball": best_conf_ball,
        "recommended_conf_person": default_conf_person,
        "ball_center_sweeps": center_sweeps,
        "latency_ms": {
            "mean_infer_ms": round(float(np.mean(infer_times[warm:])), 2) if infer_times else 0.0,
            "mean_total_ms": round(float(np.mean(total_times[warm:])), 2) if total_times else 0.0,
            "p95_total_ms": round(float(np.percentile(total_times[warm:], 95)), 2) if total_times else 0.0,
        },
    }
