"""Slice Error Analysis (joined with `image_tags.csv`) & Visual Error Gallery.

Breaks down Validation ball detection quality across the 5 EDA-motivated slices:
    1. ball_size_bin (tiny / small / medium / large)
    2. ball_person_overlap (isolated / touching_light / heavy_or_inside)
    3. frame_type (live / replay)
    4. position_zone (center / border <= 10% from frame edge)
    5. resolution (1280x720 / 1920x1080) and league

Always reports exact sample count `N` and flags slices with `N < min_slice_n`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    ImageEvalRecord,
    compute_iou_matrix,
    evaluate_class_iou_metrics,
    match_ball_center_distance_single,
)


def _compute_ball_position_zone(rec: ImageEvalRecord, border_margin: float = 0.10) -> str:
    """Classify an image's GT ball position into `no_ball`, `border`, or `center`."""
    gt_b = rec.gt_boxes[rec.gt_classes == 0]
    if len(gt_b) == 0:
        return "no_ball"
    for box in gt_b:
        xc = ((box[0] + box[2]) * 0.5) / max(1, rec.width)
        yc = ((box[1] + box[3]) * 0.5) / max(1, rec.height)
        if xc < border_margin or xc > (1.0 - border_margin) or yc < border_margin or yc > (1.0 - border_margin):
            return "border"
    return "center"


def run_slice_error_analysis(
    records: list[ImageEvalRecord],
    image_tags_csv: Path,
    split: str,
    conf_ball: float,
    radius_px: float = 5.0,
    min_slice_n: int = 20,
) -> pd.DataFrame:
    """Compute per-slice ball & person evaluation metrics joined against `image_tags.csv`."""
    tags_df = pd.read_csv(image_tags_csv)
    split_norm = "valid" if split in ("val", "valid") else split
    sp_tags = tags_df[tags_df["split"] == split_norm].set_index("stem")

    rec_by_stem = {r.stem: r for r in records}
    meta_rows = []
    for rec in records:
        if rec.stem in sp_tags.index:
            t = sp_tags.loc[rec.stem]
            if isinstance(t, pd.DataFrame):
                t = t.iloc[0]
            ov = bool(t["ball_overlaps_person"])
            hv = bool(t["ball_heavy_overlap"])
            has_ball = bool(t["has_ball"])
            if not has_ball:
                overlap_slice = "no_ball"
            elif hv:
                overlap_slice = "heavy_or_inside_person"
            elif ov:
                overlap_slice = "touching_light_person"
            else:
                overlap_slice = "isolated_ball"

            meta_rows.append(
                {
                    "stem": rec.stem,
                    "ball_size_bin": str(t["ball_size_bin"]),
                    "overlap_slice": overlap_slice,
                    "frame_type": "replay" if bool(t["is_replay"]) else "live",
                    "position_zone": _compute_ball_position_zone(rec, border_margin=0.10),
                    "resolution": str(t["resolution"]),
                    "league": str(t["league"]),
                    "person_count_bin": str(t["person_count_bin"]),
                }
            )
        else:
            meta_rows.append(
                {
                    "stem": rec.stem,
                    "ball_size_bin": "unknown",
                    "overlap_slice": "unknown",
                    "frame_type": "unknown",
                    "position_zone": _compute_ball_position_zone(rec, border_margin=0.10),
                    "resolution": f"{rec.width}x{rec.height}",
                    "league": "unknown",
                    "person_count_bin": "unknown",
                }
            )

    meta_df = pd.DataFrame(meta_rows)
    slice_axes = [
        "ball_size_bin",
        "overlap_slice",
        "frame_type",
        "position_zone",
        "resolution",
        "person_count_bin",
        "league",
    ]

    out_rows: list[dict[str, Any]] = []
    for axis in slice_axes:
        for val, grp in meta_df.groupby(axis, sort=True):
            sub_records = [rec_by_stem[st] for st in grp["stem"]]
            n_imgs = len(sub_records)
            tot_tp = tot_fp = tot_fn = 0
            for r in sub_records:
                gt_b = r.gt_boxes[r.gt_classes == 0]
                pmask = r.pred_classes == 0
                tp, fp, fn, _ug, _fpi = match_ball_center_distance_single(
                    gt_boxes=gt_b,
                    pred_boxes=r.pred_boxes[pmask],
                    pred_scores=r.pred_scores[pmask],
                    radius_px=radius_px,
                    conf_thr=conf_ball,
                )
                tot_tp += tp
                tot_fp += fp
                tot_fn += fn

            n_gt_ball = tot_tp + tot_fn
            prec_c = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
            rec_c = tot_tp / n_gt_ball if n_gt_ball > 0 else 0.0
            f1_c = 2.0 * prec_c * rec_c / (prec_c + rec_c) if (prec_c + rec_c) > 0 else 0.0
            ball_iou = evaluate_class_iou_metrics(sub_records, class_id=0, conf_thr=conf_ball)
            fp_per_img = tot_fp / max(1, n_imgs)

            out_rows.append(
                {
                    "slice_axis": axis,
                    "slice_value": str(val),
                    "num_images": n_imgs,
                    "num_gt_balls": n_gt_ball,
                    "reliable_n": n_imgs >= min_slice_n,
                    "ball_ap50": ball_iou["ap50"],
                    "ball_ap50_95": ball_iou["ap50_95"],
                    f"ball_center_r{int(radius_px)}_recall": round(rec_c, 5),
                    f"ball_center_r{int(radius_px)}_precision": round(prec_c, 5),
                    f"ball_center_r{int(radius_px)}_f1": round(f1_c, 5),
                    "ball_tp": tot_tp,
                    "ball_fp": tot_fp,
                    "ball_fn": tot_fn,
                    "ball_fp_per_img": round(fp_per_img, 4),
                }
            )

    return pd.DataFrame(out_rows)


def _draw_zoom_inset(
    canvas: np.ndarray,
    raw_img: np.ndarray,
    box_xyxy: np.ndarray,
    box_color: tuple[int, int, int],
    title: str,
    zoom: int = 4,
    context_px: int = 36,
) -> None:
    h_img, w_img = canvas.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    cx1, cy1 = max(0, cx - context_px), max(0, cy - context_px)
    cx2, cy2 = min(w_img, cx + context_px), min(h_img, cy + context_px)
    if cx2 <= cx1 or cy2 <= cy1:
        return

    crop = raw_img[cy1:cy2, cx1:cx2].copy()
    cv2.rectangle(crop, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1), box_color, 1)
    iw = min(w_img // 3, crop.shape[1] * zoom)
    ih = min(h_img // 3, crop.shape[0] * zoom)
    inset = cv2.resize(crop, (iw, ih), interpolation=cv2.INTER_NEAREST)
    ix1, iy1 = w_img - iw - 12, 12
    canvas[iy1 : iy1 + ih, ix1 : ix1 + iw] = inset
    cv2.rectangle(canvas, (ix1, iy1), (ix1 + iw, iy1 + ih), box_color, 2)
    cv2.putText(canvas, title, (ix1 + 4, iy1 + ih + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2, cv2.LINE_AA)


def export_ball_error_gallery(
    records: list[ImageEvalRecord],
    gallery_dir: Path,
    conf_ball: float,
    radius_px: float = 5.0,
    top_k: int = 20,
) -> dict[str, int]:
    """Export top-K False Negative (missed ball) and False Positive (hallucinated ball) visuals."""
    fn_dir = gallery_dir / "false_negatives_ball"
    fp_dir = gallery_dir / "false_positives_ball"
    fn_dir.mkdir(parents=True, exist_ok=True)
    fp_dir.mkdir(parents=True, exist_ok=True)

    for d in (fn_dir, fp_dir):
        for old in d.glob("*.jpg"):
            old.unlink()

    fn_cases: list[tuple[float, ImageEvalRecord, np.ndarray]] = []
    fp_cases: list[tuple[float, ImageEvalRecord, np.ndarray]] = []

    for rec in records:
        gt_b = rec.gt_boxes[rec.gt_classes == 0]
        pmask = rec.pred_classes == 0
        p_b = rec.pred_boxes[pmask]
        p_s = rec.pred_scores[pmask]

        _tp, _fp, _fn, unmatched_gt, fp_indices = match_ball_center_distance_single(
            gt_boxes=gt_b,
            pred_boxes=p_b,
            pred_scores=p_s,
            radius_px=radius_px,
            conf_thr=conf_ball,
        )
        for gi in unmatched_gt:
            box = gt_b[gi]
            area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
            # Prioritize missed balls that are relatively visible (larger area) first, or tiny hardest cases
            fn_cases.append((float(area), rec, box))

        iou_mat = compute_iou_matrix(p_b, gt_b) if (len(p_b) > 0 and len(gt_b) > 0) else np.zeros((len(p_b), 0), dtype=np.float32)
        for pi in fp_indices:
            # Skip near-hits on large close-up balls (IoU >= 0.30) so FP gallery highlights true hallucinations
            max_iou = float(np.max(iou_mat[pi])) if iou_mat.shape[1] > 0 else 0.0
            if max_iou >= 0.30:
                continue
            fp_cases.append((float(p_s[pi]), rec, p_b[pi]))

    # Sort FPs by highest confidence (most confident mistakes first); FNs by largest missed ball first
    fn_cases.sort(key=lambda item: item[0], reverse=True)
    fp_cases.sort(key=lambda item: item[0], reverse=True)

    exported_fn = 0
    seen_fn_stems: set[str] = set()
    for area, rec, gt_box in fn_cases:
        if exported_fn >= top_k:
            break
        if rec.stem in seen_fn_stems:
            continue
        seen_fn_stems.add(rec.stem)
        img = cv2.imread(str(rec.image_path))
        if img is None:
            continue
        raw = img.copy()
        # Draw all predicted balls in cyan, missed GT ball in bright green + zoom inset
        pmask = (rec.pred_classes == 0) & (rec.pred_scores >= conf_ball)
        for pb, ps in zip(rec.pred_boxes[pmask], rec.pred_scores[pmask]):
            cv2.rectangle(img, (int(pb[0]), int(pb[1])), (int(pb[2]), int(pb[3])), (255, 220, 0), 2)
            cv2.putText(img, f"pred {ps:.2f}", (int(pb[0]), max(16, int(pb[1]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 0), 1)
        x1, y1, x2, y2 = [int(round(v)) for v in gt_box]
        cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 255, 0), 2)
        _draw_zoom_inset(img, raw, gt_box, (0, 255, 0), f"MISSED GT ({x2-x1}x{y2-y1}px)")
        exported_fn += 1
        cv2.imwrite(str(fn_dir / f"{exported_fn:02d}_fn_{rec.stem}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    exported_fp = 0
    seen_fp_stems: set[str] = set()
    for conf_val, rec, fp_box in fp_cases:
        if exported_fp >= top_k:
            break
        if rec.stem in seen_fp_stems:
            continue
        seen_fp_stems.add(rec.stem)
        img = cv2.imread(str(rec.image_path))
        if img is None:
            continue
        raw = img.copy()
        # Draw GT balls (if any) in green, FP ball in bright red + zoom inset
        for gb in rec.gt_boxes[rec.gt_classes == 0]:
            cv2.rectangle(img, (int(gb[0]), int(gb[1])), (int(gb[2]), int(gb[3])), (0, 255, 0), 2)
        x1, y1, x2, y2 = [int(round(v)) for v in fp_box]
        cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 0, 255), 2)
        _draw_zoom_inset(img, raw, fp_box, (0, 0, 255), f"FALSE POS (conf={conf_val:.2f})")
        exported_fp += 1
        cv2.imwrite(str(fp_dir / f"{exported_fp:02d}_fp_{conf_val:.2f}_{rec.stem}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    return {"exported_fn": exported_fn, "exported_fp": exported_fp}
