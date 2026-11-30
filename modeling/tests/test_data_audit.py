"""Unit tests for Layer 6.2 Data Cleaning Audit & Layer 6.3 EDA utilities."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.audit import (
    find_duplicate_boxes_in_image,
    parse_filename_metadata,
    parse_yolo_label_file,
    run_dataset_audit,
)
from src.data.eda import compute_ball_person_overlap, compute_letterbox_box_sizes, run_eda


FILENAME_REGEX = re.compile(
    r"^(?P<league>.+?)_(?P<season>\d{4}-\d{4})_(?P<match>.+?)_(?P<frame>\d+(?:_\d+)?)$"
)


def _save_dummy_jpg(path: Path, size: tuple[int, int] = (1280, 720), color: tuple[int, int, int] = (30, 120, 40)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="JPEG")


def test_parse_filename_metadata_live_and_replay() -> None:
    live = parse_filename_metadata(
        "england_epl_2014-2015_2015-02-21-18-00Chelsea1-1Burnley_12",
        FILENAME_REGEX,
    )
    assert live["parsed_filename"] is True
    assert live["league"] == "england_epl"
    assert live["season"] == "2014-2015"
    assert live["match_id"] == "england_epl_2014-2015_2015-02-21-18-00Chelsea1-1Burnley"
    assert live["is_replay"] is False

    replay = parse_filename_metadata(
        "europe_uefa-champions-league_2015-2016_2016-04-12Match_0_0",
        FILENAME_REGEX,
    )
    assert replay["parsed_filename"] is True
    assert replay["league"] == "europe_uefa-champions-league"
    assert replay["is_replay"] is True

    bad = parse_filename_metadata("random_unexpected_name", FILENAME_REGEX)
    assert bad["parsed_filename"] is False
    assert bad["match_id"] is None


def test_parse_yolo_label_file_catches_all_error_types(tmp_path: Path) -> None:
    lbl = tmp_path / "sample.txt"
    lbl.write_text(
        "\n".join(
            [
                "0 0.5 0.5 0.02 0.02",          # valid ball
                "1 0.99 0.5 0.05 0.10",         # valid person but clipped past x2=1.0
                "2 0.5 0.5 0.1 0.1",            # invalid class
                "0 1.2 0.5 0.02 0.02",          # center out of bounds
                "1 0.5 0.5 -0.1 0.1",           # non-positive size
                "0 0.5 0.5 nan 0.02",           # nan
                "0 0.5 0.5",                    # malformed (< 5 cols)
            ]
        ),
        encoding="utf-8",
    )

    boxes, issues = parse_yolo_label_file(lbl, valid_classes={0, 1})
    assert len(boxes) == 2
    assert boxes[0]["clipped"] is False
    assert boxes[1]["clipped"] is True

    issue_types = {i["issue_type"] for i in issues}
    assert issue_types == {
        "invalid_class",
        "center_out_of_bounds",
        "non_positive_size",
        "nan_or_inf",
        "malformed_line",
    }


def test_find_duplicate_boxes_same_class_only() -> None:
    boxes = [
        {"line_idx": 1, "class_id": 0, "x1": 0.4, "y1": 0.4, "x2": 0.5, "y2": 0.5},
        {"line_idx": 2, "class_id": 0, "x1": 0.4, "y1": 0.4, "x2": 0.5, "y2": 0.5},
        {"line_idx": 3, "class_id": 1, "x1": 0.4, "y1": 0.4, "x2": 0.5, "y2": 0.5},
    ]
    dups = find_duplicate_boxes_in_image(boxes, iou_threshold=0.95)
    assert len(dups) == 1
    assert dups[0]["line_a"] == 1 and dups[0]["line_b"] == 2


def test_letterbox_ball_scale_math() -> None:
    # 1920x1080 image with a 15x15 px ball resized to imgsz=640 -> scale = 640/1920 = 1/3 -> 5x5 px
    res = compute_letterbox_box_sizes(
        w_px=np.array([15.0]),
        h_px=np.array([15.0]),
        img_w=np.array([1920.0]),
        img_h=np.array([1080.0]),
        target_imgsz=640,
    )
    assert np.isclose(res["scale"][0], 640.0 / 1920.0)
    assert np.isclose(res["sqrt_area_px"][0], 5.0)
    assert np.isclose(res["min_side_px"][0], 5.0)


def test_end_to_end_synthetic_audit_and_eda(tmp_path: Path) -> None:
    ds_root = tmp_path / "SoccerNet_v3_H250"
    interim_dir = tmp_path / "interim"
    eda_dir = tmp_path / "eda"

    for sp in ("train", "valid", "test"):
        (ds_root / sp / "images").mkdir(parents=True)
        (ds_root / sp / "labels").mkdir(parents=True)

    # 1. Valid train image with ball inside person (occlusion = 1.0)
    stem_a = "england_epl_2014-2015_2015-02-21MatchA_0"
    _save_dummy_jpg(ds_root / "train" / "images" / f"{stem_a}.jpg", (1280, 720), color=(10, 100, 10))
    (ds_root / "train" / "labels" / f"{stem_a}.txt").write_text(
        "0 0.50 0.50 0.01 0.02\n1 0.50 0.50 0.05 0.20\n",
        encoding="utf-8",
    )

    # 2. Exact MD5 duplicate inside train (copy of stem_a bytes)
    stem_a_dup = "england_epl_2014-2015_2015-02-21MatchA_1"
    (ds_root / "train" / "images" / f"{stem_a_dup}.jpg").write_bytes(
        (ds_root / "train" / "images" / f"{stem_a}.jpg").read_bytes()
    )
    (ds_root / "train" / "labels" / f"{stem_a_dup}.txt").write_text("", encoding="utf-8")

    # 3. Corrupted image in train + missing label
    stem_corrupt = "unparsed_corrupt_img"
    (ds_root / "train" / "images" / f"{stem_corrupt}.jpg").write_bytes(b"not-a-valid-jpeg")

    # 4. Valid image leaking MatchA into valid split
    stem_leak = "england_epl_2014-2015_2015-02-21MatchA_2_0"
    _save_dummy_jpg(ds_root / "valid" / "images" / f"{stem_leak}.jpg", (1920, 1080), color=(20, 90, 20))
    (ds_root / "valid" / "labels" / f"{stem_leak}.txt").write_text("1 0.3 0.4 0.03 0.10\n", encoding="utf-8")

    # 5. Clean test image + orphan label in test
    stem_test = "spain_laliga_2015-2016_2016-01-01MatchB_0"
    _save_dummy_jpg(ds_root / "test" / "images" / f"{stem_test}.jpg", (1920, 1080), color=(40, 80, 40))
    (ds_root / "test" / "labels" / f"{stem_test}.txt").write_text("0 0.2 0.3 0.01 0.015\n", encoding="utf-8")
    (ds_root / "test" / "labels" / "orphan_only.txt").write_text("1 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    cfg = {
        "dataset": {
            "name": "SyntheticTest",
            "splits": ["train", "valid", "test"],
            "images_subdir": "images",
            "labels_subdir": "labels",
            "image_extensions": [".jpg"],
            "classes": {0: "ball", 1: "person"},
            "filename_regex": FILENAME_REGEX.pattern,
        },
        "audit": {
            "verify_image_decode": True,
            "compute_md5": True,
            "num_workers": 2,
            "coord_min": 0.0,
            "coord_max": 1.0,
            "boundary_eps": 1e-6,
            "dup_box_iou_threshold": 0.95,
            "exclude_splits_for_train_dups": ["train"],
        },
        "eda": {
            "target_imgsz": [640, 1280],
            "stride_thresholds_px": [4, 8, 12, 16],
            "quantiles": [0.05, 0.5, 0.95],
            "ball_size_bins_px": {"tiny_max": 12.0, "small_max": 20.0, "medium_max": 32.0},
            "person_count_bins": {"sparse_max": 10, "normal_max": 18},
            "outliers": {
                "tiny_ball_px": 5.0,
                "large_ball_px": 60.0,
                "max_ball_aspect_ratio": 2.5,
                "min_ball_aspect_ratio": 0.4,
                "max_person_height_px": 250.0,
                "min_person_height_px": 15.0,
                "min_person_aspect_ratio": 0.12,
                "max_person_aspect_ratio": 2.5,
            },
            "occlusion": {"touch_ioa_threshold": 0.0, "heavy_ioa_threshold": 0.5},
        },
    }

    audit_res = run_dataset_audit(ds_root, cfg, interim_dir=interim_dir)
    counts = audit_res.problems["counts"]

    assert counts["total_images"] == 5
    assert counts["corrupted_images"] == 1
    assert counts["missing_labels"] == 1
    assert counts["empty_labels"] == 1
    assert counts["orphan_labels"] == 1
    assert counts["unparsed_filenames"] == 1
    assert counts["within_split_md5_dup_groups"]["train"] == 1
    assert counts["cross_split_match_leakage"] == 1
    assert (interim_dir / "exclude_list.txt").exists()

    summary, image_tags_df, boxes_df, match_splits_df = run_eda(audit_res, cfg, eda_dir=eda_dir)
    assert summary["overall"]["total_images"] == 5
    assert summary["ball_person_occlusion"]["balls_inside_person_ge95_count"] == 1
    assert len(image_tags_df) == 5
    assert (eda_dir / "summary.json").exists()
    assert (eda_dir / "image_tags.csv").exists()
    assert (eda_dir / "match_splits.csv").exists()
    assert len(match_splits_df) == 3  # MatchA in train, MatchA in valid, MatchB in test

    # Verify overlap helper directly
    annotated_boxes = compute_ball_person_overlap(audit_res.boxes_df)
    ball_in_train = annotated_boxes[(annotated_boxes["split"] == "train") & (annotated_boxes["class_id"] == 0)]
    assert float(ball_in_train["max_person_ioa"].iloc[0]) >= 0.99
