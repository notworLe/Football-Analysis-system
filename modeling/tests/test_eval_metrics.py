"""Unit tests for ball-priority evaluation metrics, center-distance matching & slice analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.error_analysis import run_slice_error_analysis
from src.evaluation.metrics import (
    ImageEvalRecord,
    compute_ap11,
    compute_ap_coco101,
    evaluate_ball_center_sweep,
    evaluate_class_iou_metrics,
    match_ball_center_distance_single,
)


def _make_record(
    stem: str,
    gt_boxes: list[list[float]],
    gt_cls: list[int],
    pred_boxes: list[list[float]],
    pred_scores: list[float],
    pred_cls: list[int],
) -> ImageEvalRecord:
    return ImageEvalRecord(
        stem=stem,
        image_path=Path(f"{stem}.jpg"),
        width=1280,
        height=720,
        gt_boxes=np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4),
        gt_classes=np.asarray(gt_cls, dtype=np.int64),
        pred_boxes=np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4),
        pred_scores=np.asarray(pred_scores, dtype=np.float32),
        pred_classes=np.asarray(pred_cls, dtype=np.int64),
    )


def test_perfect_and_partial_ap_and_center_distance() -> None:
    # Image 1: exact ball match (center dist = 0) + exact person match
    r1 = _make_record(
        "img1",
        gt_boxes=[[100, 100, 120, 120], [300, 200, 350, 300]],
        gt_cls=[0, 1],
        pred_boxes=[[100, 100, 120, 120], [300, 200, 350, 300]],
        pred_scores=[0.90, 0.95],
        pred_cls=[0, 1],
    )
    # Image 2: ball center within 3px (TP for center r=5px, slightly shifted IoU > 0.5)
    r2 = _make_record(
        "img2",
        gt_boxes=[[200, 200, 216, 216]],
        gt_cls=[0],
        pred_boxes=[[203, 200, 219, 216]],
        pred_scores=[0.60],
        pred_cls=[0],
    )
    # Image 3: 0-ball negative image with 1 false positive ball at conf=0.20
    r3 = _make_record(
        "img3",
        gt_boxes=[[400, 200, 440, 290]],
        gt_cls=[1],
        pred_boxes=[[50, 50, 65, 65], [400, 200, 440, 290]],
        pred_scores=[0.20, 0.85],
        pred_cls=[0, 1],
    )

    ball_iou = evaluate_class_iou_metrics([r1, r2, r3], class_id=0, conf_thr=0.25)
    assert ball_iou["ap50"] > 0.99
    assert ball_iou["ap11"] > 0.99
    assert ball_iou["tp"] == 2 and ball_iou["fp"] == 0 and ball_iou["fn"] == 0

    sweep = evaluate_ball_center_sweep([r1, r2, r3], radius_px=5.0, conf_thresholds=[0.10, 0.25])
    # At conf=0.10: r3 triggers 1 FP on 1 zero-ball image -> fp_per_zero_ball_img = 1.0
    assert sweep[0]["fp_on_zero_ball_imgs"] == 1
    assert sweep[0]["fp_per_zero_ball_img"] == 1.0
    # At conf=0.25: FP filtered out -> 100% recall, 100% precision, 0 FP/neg img
    assert sweep[1]["recall"] == 1.0
    assert sweep[1]["precision"] == 1.0
    assert sweep[1]["fp_per_zero_ball_img"] == 0.0
    assert sweep[1]["pct_correct_ball_frames"] == 100.0


def test_center_distance_radius_boundary() -> None:
    gt = np.array([[100.0, 100.0, 110.0, 110.0]], dtype=np.float32)  # center (105, 105)
    pred_far = np.array([[106.0, 100.0, 116.0, 110.0]], dtype=np.float32)  # center (111, 105) -> dist=6 > 5
    tp, fp, fn, ugt, fpi = match_ball_center_distance_single(
        gt_boxes=gt, pred_boxes=pred_far, pred_scores=np.array([0.8]), radius_px=5.0, conf_thr=0.2
    )
    assert (tp, fp, fn) == (0, 1, 1)
    assert ugt == [0] and fpi == [0]


def test_slice_error_analysis_joins_image_tags(tmp_path: Path) -> None:
    r1 = _make_record("s1", [[600, 350, 610, 360]], [0], [[600, 350, 610, 360]], [0.8], [0])
    r2 = _make_record("s2", [[10, 10, 25, 25]], [0], [], [], [])  # border missed ball

    tags_csv = tmp_path / "image_tags.csv"
    pd.DataFrame(
        [
            {
                "split": "valid", "stem": "s1", "league": "england_epl", "season": "2015-2016",
                "match_id": "m1", "is_replay": False, "width": 1280, "height": 720,
                "resolution": "1280x720", "resolution_group": "1280x720", "has_ball": True,
                "ball_count": 1, "ball_min_sqrt_area_px": 10.0, "ball_size_bin": "tiny",
                "person_count": 14, "person_count_bin": "normal", "max_person_height_px": 100.0,
                "ball_overlaps_person": False, "ball_heavy_overlap": False, "has_outlier": False,
            },
            {
                "split": "valid", "stem": "s2", "league": "spain_laliga", "season": "2015-2016",
                "match_id": "m2", "is_replay": True, "width": 1280, "height": 720,
                "resolution": "1280x720", "resolution_group": "1280x720", "has_ball": True,
                "ball_count": 1, "ball_min_sqrt_area_px": 15.0, "ball_size_bin": "small",
                "person_count": 14, "person_count_bin": "normal", "max_person_height_px": 100.0,
                "ball_overlaps_person": True, "ball_heavy_overlap": True, "has_outlier": False,
            },
        ]
    ).to_csv(tags_csv, index=False)

    df = run_slice_error_analysis([r1, r2], tags_csv, split="valid", conf_ball=0.25, radius_px=5.0, min_slice_n=2)
    pos_border = df[(df["slice_axis"] == "position_zone") & (df["slice_value"] == "border")].iloc[0]
    assert pos_border["ball_center_r5_recall"] == 0.0
    assert bool(pos_border["reliable_n"]) is False  # N=1 < min_slice_n=2

    pos_center = df[(df["slice_axis"] == "position_zone") & (df["slice_value"] == "center")].iloc[0]
    assert pos_center["ball_center_r5_recall"] == 1.0
    assert compute_ap11(np.array([0.5, 1.0]), np.array([1.0, 1.0])) == 1.0
    assert compute_ap_coco101(np.array([0.5, 1.0]), np.array([1.0, 1.0])) == 1.0
