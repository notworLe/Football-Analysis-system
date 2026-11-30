"""Layer 6.2 — Data Cleaning Audit for YOLO-format object detection datasets.

Strictly read-only on `data/raw/`. Produces structured diagnostics under `data/interim/`:
    - cleaning_log.csv
    - problems.json
    - exclude_list.txt (only if recommended exclusions exist)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.utils.paths import to_posix_rel


@dataclass
class AuditResult:
    """In-memory structured output from dataset cleaning audit."""

    images_df: pd.DataFrame
    boxes_df: pd.DataFrame
    cleaning_log_df: pd.DataFrame
    problems: dict[str, Any]
    exclude_list: list[dict[str, str]]


def parse_filename_metadata(stem: str, pattern: re.Pattern[str]) -> dict[str, Any]:
    """Parse SoccerNet_v3_H250 filename stem into league, season, match_id, frame, replay flag."""
    match = pattern.match(stem)
    if not match:
        return {
            "parsed_filename": False,
            "league": None,
            "season": None,
            "match_name": None,
            "match_id": None,
            "frame": None,
            "is_replay": False,
        }

    league = match.group("league")
    season = match.group("season")
    match_name = match.group("match")
    frame = match.group("frame")
    return {
        "parsed_filename": True,
        "league": league,
        "season": season,
        "match_name": match_name,
        "match_id": f"{league}_{season}_{match_name}",
        "frame": frame,
        "is_replay": "_" in frame,
    }


def compute_file_md5(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute hexadecimal MD5 digest of a file without loading it fully into memory."""
    digest = hashlib.md5()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_image_file(
    image_path: Path,
    verify_decode: bool = True,
) -> tuple[bool, int | None, int | None, str | None]:
    """Verify an image file can be opened (and structurally decoded) and return (ok, W, H, err)."""
    try:
        with Image.open(image_path) as img:
            width, height = img.size
            if verify_decode:
                img.verify()
        if width <= 0 or height <= 0:
            return False, None, None, f"Non-positive image size: ({width}, {height})"
        return True, int(width), int(height), None
    except Exception as exc:  # noqa: BLE001 - catch any PIL/OS decode failure
        return False, None, None, f"{type(exc).__name__}: {exc}"


def parse_yolo_label_file(
    label_path: Path,
    valid_classes: set[int],
    coord_min: float = 0.0,
    coord_max: float = 1.0,
    boundary_eps: float = 1e-6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse a YOLO .txt label file and separate valid boxes from detected issues."""
    boxes: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    try:
        text = label_path.read_text(encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        issues.append({"issue_type": "label_read_error", "line_idx": 0, "detail": str(exc)})
        return boxes, issues

    for line_idx, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        parts = stripped.split()
        if len(parts) != 5:
            issues.append(
                {
                    "issue_type": "malformed_line",
                    "line_idx": line_idx,
                    "detail": f"Expected 5 columns, got {len(parts)}: {stripped!r}",
                }
            )
            continue

        try:
            cls_float = float(parts[0])
            xc = float(parts[1])
            yc = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
        except ValueError:
            issues.append(
                {
                    "issue_type": "non_numeric_value",
                    "line_idx": line_idx,
                    "detail": f"Non-numeric tokens: {stripped!r}",
                }
            )
            continue

        values = (cls_float, xc, yc, w, h)
        if any(math.isnan(v) or math.isinf(v) for v in values):
            issues.append(
                {
                    "issue_type": "nan_or_inf",
                    "line_idx": line_idx,
                    "detail": f"NaN/Inf detected: {stripped!r}",
                }
            )
            continue

        if not cls_float.is_integer() or int(cls_float) not in valid_classes:
            issues.append(
                {
                    "issue_type": "invalid_class",
                    "line_idx": line_idx,
                    "detail": f"Class {parts[0]!r} not in {sorted(valid_classes)}",
                }
            )
            continue

        class_id = int(cls_float)
        if w <= 0.0 or h <= 0.0:
            issues.append(
                {
                    "issue_type": "non_positive_size",
                    "line_idx": line_idx,
                    "detail": f"w={w}, h={h}",
                }
            )
            continue

        if not (coord_min <= xc <= coord_max and coord_min <= yc <= coord_max):
            issues.append(
                {
                    "issue_type": "center_out_of_bounds",
                    "line_idx": line_idx,
                    "detail": f"xc={xc}, yc={yc}",
                }
            )
            continue

        if w > coord_max + boundary_eps or h > coord_max + boundary_eps:
            issues.append(
                {
                    "issue_type": "size_out_of_bounds",
                    "line_idx": line_idx,
                    "detail": f"w={w}, h={h}",
                }
            )
            continue

        x1 = xc - w / 2.0
        y1 = yc - h / 2.0
        x2 = xc + w / 2.0
        y2 = yc + h / 2.0
        clipped = (
            x1 < coord_min - boundary_eps
            or y1 < coord_min - boundary_eps
            or x2 > coord_max + boundary_eps
            or y2 > coord_max + boundary_eps
        )

        boxes.append(
            {
                "line_idx": line_idx,
                "class_id": class_id,
                "xc": xc,
                "yc": yc,
                "w_norm": w,
                "h_norm": h,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "clipped": clipped,
            }
        )

    return boxes, issues


def compute_box_iou(b1: dict[str, Any], b2: dict[str, Any]) -> float:
    """Compute IoU between two normalized box dictionaries containing x1, y1, x2, y2."""
    ix1 = max(b1["x1"], b2["x1"])
    iy1 = max(b1["y1"], b2["y1"])
    ix2 = min(b1["x2"], b2["x2"])
    iy2 = min(b1["y2"], b2["y2"])
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area1 = max(0.0, b1["x2"] - b1["x1"]) * max(0.0, b1["y2"] - b1["y1"])
    area2 = max(0.0, b2["x2"] - b2["x1"]) * max(0.0, b2["y2"] - b2["y1"])
    union = area1 + area2 - inter_area
    return inter_area / union if union > 0.0 else 0.0


def find_duplicate_boxes_in_image(
    boxes: list[dict[str, Any]],
    iou_threshold: float = 0.95,
) -> list[dict[str, Any]]:
    """Detect near-identical boxes of the same class within a single image."""
    duplicates: list[dict[str, Any]] = []
    n = len(boxes)
    for i in range(n):
        for j in range(i + 1, n):
            if boxes[i]["class_id"] != boxes[j]["class_id"]:
                continue
            iou = compute_box_iou(boxes[i], boxes[j])
            if iou >= iou_threshold:
                duplicates.append(
                    {
                        "class_id": boxes[i]["class_id"],
                        "line_a": boxes[i]["line_idx"],
                        "line_b": boxes[j]["line_idx"],
                        "iou": round(iou, 6),
                    }
                )
    return duplicates


def _audit_single_item(args: tuple[Any, ...]) -> dict[str, Any]:
    """Worker routine auditing a single image and its paired YOLO label file."""
    (
        split,
        image_path,
        label_path,
        dataset_root,
        valid_classes,
        class_names,
        pattern,
        verify_decode,
        compute_md5,
        coord_min,
        coord_max,
        boundary_eps,
        dup_iou_thr,
    ) = args

    stem = image_path.stem
    meta = parse_filename_metadata(stem, pattern)
    ok, width, height, img_err = verify_image_file(image_path, verify_decode=verify_decode)
    md5_hash = compute_file_md5(image_path) if (ok and compute_md5) else None

    missing_label = not label_path.exists()
    empty_label = False
    valid_boxes: list[dict[str, Any]] = []
    label_issues: list[dict[str, Any]] = []
    dup_boxes: list[dict[str, Any]] = []

    if not missing_label:
        valid_boxes, label_issues = parse_yolo_label_file(
            label_path=label_path,
            valid_classes=valid_classes,
            coord_min=coord_min,
            coord_max=coord_max,
            boundary_eps=boundary_eps,
        )
        if not valid_boxes and not label_issues:
            empty_label = True
        if len(valid_boxes) > 1:
            dup_boxes = find_duplicate_boxes_in_image(valid_boxes, iou_threshold=dup_iou_thr)

    box_rows: list[dict[str, Any]] = []
    num_ball = 0
    num_person = 0
    num_clipped = 0

    for box in valid_boxes:
        cid = box["class_id"]
        if cid == 0:
            num_ball += 1
        elif cid == 1:
            num_person += 1
        if box["clipped"]:
            num_clipped += 1

        if ok and width is not None and height is not None:
            w_px = box["w_norm"] * width
            h_px = box["h_norm"] * height
            area_px = w_px * h_px
            sqrt_area_px = math.sqrt(area_px)
            min_side_px = min(w_px, h_px)
            aspect_ratio = w_px / h_px if h_px > 0 else float("nan")
        else:
            w_px = h_px = area_px = sqrt_area_px = min_side_px = aspect_ratio = float("nan")

        box_rows.append(
            {
                "split": split,
                "stem": stem,
                "image_width": width,
                "image_height": height,
                "line_idx": box["line_idx"],
                "class_id": cid,
                "class_name": class_names.get(cid, str(cid)),
                "xc": box["xc"],
                "yc": box["yc"],
                "w_norm": box["w_norm"],
                "h_norm": box["h_norm"],
                "x1": box["x1"],
                "y1": box["y1"],
                "x2": box["x2"],
                "y2": box["y2"],
                "w_px": w_px,
                "h_px": h_px,
                "area_px": area_px,
                "sqrt_area_px": sqrt_area_px,
                "min_side_px": min_side_px,
                "aspect_ratio": aspect_ratio,
                "clipped": box["clipped"],
            }
        )

    image_row = {
        "split": split,
        "stem": stem,
        "image_rel": to_posix_rel(image_path, dataset_root),
        "label_rel": to_posix_rel(label_path, dataset_root) if not missing_label else "",
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}" if (width and height) else "corrupted",
        "md5": md5_hash,
        "corrupted": not ok,
        "image_error": img_err or "",
        "missing_label": missing_label,
        "empty_label": empty_label,
        "parsed_filename": meta["parsed_filename"],
        "league": meta["league"] or "",
        "season": meta["season"] or "",
        "match_name": meta["match_name"] or "",
        "match_id": meta["match_id"] or "",
        "frame": meta["frame"] or "",
        "is_replay": meta["is_replay"],
        "num_boxes": len(valid_boxes),
        "num_ball": num_ball,
        "num_person": num_person,
        "num_label_errors": len(label_issues),
        "num_clipped_boxes": num_clipped,
        "num_dup_boxes": len(dup_boxes),
    }

    return {
        "image_row": image_row,
        "box_rows": box_rows,
        "label_issues": [
            {"split": split, "stem": stem, **issue} for issue in label_issues
        ],
        "dup_boxes": [
            {"split": split, "stem": stem, **dup} for dup in dup_boxes
        ],
    }


def run_dataset_audit(
    dataset_root: Path,
    cfg: dict[str, Any],
    interim_dir: Path,
    limit_per_split: int | None = None,
    skip_md5: bool = False,
) -> AuditResult:
    """Run full Layer 6.2 audit across all configured splits and write reports to `interim_dir`."""
    ds_cfg = cfg["dataset"]
    audit_cfg = cfg["audit"]

    splits: list[str] = list(ds_cfg["splits"])
    images_subdir: str = ds_cfg["images_subdir"]
    labels_subdir: str = ds_cfg["labels_subdir"]
    image_exts: set[str] = {ext.lower() for ext in ds_cfg["image_extensions"]}
    class_names: dict[int, str] = {int(k): str(v) for k, v in ds_cfg["classes"].items()}
    valid_classes: set[int] = set(class_names.keys())
    pattern = re.compile(ds_cfg["filename_regex"])

    verify_decode = bool(audit_cfg.get("verify_image_decode", True))
    compute_md5 = bool(audit_cfg.get("compute_md5", True)) and not skip_md5
    num_workers = max(1, int(audit_cfg.get("num_workers", 8)))
    coord_min = float(audit_cfg.get("coord_min", 0.0))
    coord_max = float(audit_cfg.get("coord_max", 1.0))
    boundary_eps = float(audit_cfg.get("boundary_eps", 1e-6))
    dup_iou_thr = float(audit_cfg.get("dup_box_iou_threshold", 0.95))
    exclude_dup_splits = set(audit_cfg.get("exclude_splits_for_train_dups", ["train"]))

    all_image_rows: list[dict[str, Any]] = []
    all_box_rows: list[dict[str, Any]] = []
    all_label_issues: list[dict[str, Any]] = []
    all_dup_boxes: list[dict[str, Any]] = []
    orphan_labels: dict[str, list[str]] = {}
    preexisting_cache_files: list[str] = []

    for split in splits:
        split_dir = dataset_root / split
        images_dir = split_dir / images_subdir
        labels_dir = split_dir / labels_subdir

        if not images_dir.exists():
            raise FileNotFoundError(f"Split images directory not found: {images_dir}")
        if not labels_dir.exists():
            raise FileNotFoundError(f"Split labels directory not found: {labels_dir}")

        for cache_file in sorted(split_dir.glob("*.cache")):
            preexisting_cache_files.append(to_posix_rel(cache_file, dataset_root))

        image_files = sorted(
            p for p in images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in image_exts
        )
        full_image_stems = {p.stem for p in image_files}

        if limit_per_split is not None:
            image_files = image_files[:limit_per_split]

        # Check orphan labels against full split images when not limited
        if limit_per_split is None:
            label_files = sorted(
                p for p in labels_dir.iterdir()
                if p.is_file() and p.suffix.lower() == ".txt"
            )
            orphans = [
                to_posix_rel(p, dataset_root)
                for p in label_files
                if p.stem not in full_image_stems
            ]
        else:
            orphans = []
        orphan_labels[split] = orphans

        tasks = [
            (
                split,
                img_path,
                labels_dir / f"{img_path.stem}.txt",
                dataset_root,
                valid_classes,
                class_names,
                pattern,
                verify_decode,
                compute_md5,
                coord_min,
                coord_max,
                boundary_eps,
                dup_iou_thr,
            )
            for img_path in image_files
        ]

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            for item_res in tqdm(
                executor.map(_audit_single_item, tasks),
                total=len(tasks),
                desc=f"Audit [{split}]",
                unit="img",
            ):
                all_image_rows.append(item_res["image_row"])
                all_box_rows.extend(item_res["box_rows"])
                all_label_issues.extend(item_res["label_issues"])
                all_dup_boxes.extend(item_res["dup_boxes"])

    images_df = pd.DataFrame(all_image_rows)
    boxes_df = pd.DataFrame(all_box_rows) if all_box_rows else pd.DataFrame(
        columns=[
            "split", "stem", "image_width", "image_height", "line_idx",
            "class_id", "class_name", "xc", "yc", "w_norm", "h_norm",
            "x1", "y1", "x2", "y2", "w_px", "h_px", "area_px",
            "sqrt_area_px", "min_side_px", "aspect_ratio", "clipped",
        ]
    )

    # Duplicate MD5 analysis (within split & cross split)
    within_split_dups: dict[str, list[dict[str, Any]]] = {s: [] for s in splits}
    cross_split_dups: list[dict[str, Any]] = []
    if compute_md5 and not images_df.empty:
        valid_md5_df = images_df[images_df["md5"].notna() & (images_df["md5"] != "")]
        md5_groups: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for row in valid_md5_df.itertuples(index=False):
            md5_groups[str(row.md5)].append((str(row.split), str(row.stem), str(row.image_rel)))

        for md5_val, entries in sorted(md5_groups.items()):
            if len(entries) <= 1:
                continue
            by_split: dict[str, list[dict[str, str]]] = defaultdict(list)
            for sp, st, rel in entries:
                by_split[sp].append({"stem": st, "image_rel": rel})

            if len(by_split) > 1:
                cross_split_dups.append(
                    {
                        "md5": md5_val,
                        "splits": sorted(by_split.keys()),
                        "count": len(entries),
                        "files": [{"split": sp, "stem": st, "image_rel": rel} for sp, st, rel in entries],
                    }
                )
            for sp, sp_files in by_split.items():
                if len(sp_files) > 1:
                    within_split_dups[sp].append(
                        {
                            "md5": md5_val,
                            "count": len(sp_files),
                            "files": sp_files,
                        }
                    )

    # Match-level split leakage analysis
    cross_split_matches: list[dict[str, Any]] = []
    unparsed_filenames: list[dict[str, str]] = []
    if not images_df.empty:
        unparsed_df = images_df[~images_df["parsed_filename"]]
        unparsed_filenames = [
            {"split": str(r.split), "stem": str(r.stem), "image_rel": str(r.image_rel)}
            for r in unparsed_df.itertuples(index=False)
        ]

        parsed_df = images_df[images_df["parsed_filename"]]
        match_to_splits: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for r in parsed_df.itertuples(index=False):
            match_to_splits[str(r.match_id)][str(r.split)] += 1

        for match_id, sp_counts in sorted(match_to_splits.items()):
            if len(sp_counts) > 1:
                cross_split_matches.append(
                    {
                        "match_id": match_id,
                        "splits": dict(sorted(sp_counts.items())),
                    }
                )

    # Build conservative exclude list (corrupted images + extra copies of within-train MD5 duplicates)
    exclude_list: list[dict[str, str]] = []
    if not images_df.empty:
        for r in images_df[images_df["corrupted"]].itertuples(index=False):
            exclude_list.append(
                {
                    "split": str(r.split),
                    "image_rel": str(r.image_rel),
                    "reason": f"corrupted_image: {r.image_error}",
                }
            )
    for sp in splits:
        if sp not in exclude_dup_splits:
            continue
        for grp in within_split_dups[sp]:
            # Keep first occurrence, recommend excluding subsequent copies
            for extra in grp["files"][1:]:
                exclude_list.append(
                    {
                        "split": sp,
                        "image_rel": extra["image_rel"],
                        "reason": f"within_split_md5_duplicate: {grp['md5']}",
                    }
                )

    # Build cleaning_log.csv summary table
    log_rows: list[dict[str, Any]] = []
    for sp in splits:
        sp_df = images_df[images_df["split"] == sp] if not images_df.empty else pd.DataFrame()
        sp_within_dup_extra = sum(g["count"] - 1 for g in within_split_dups[sp])
        log_rows.append(
            {
                "split": sp,
                "total_images": int(len(sp_df)),
                "corrupted_images": int(sp_df["corrupted"].sum()) if len(sp_df) else 0,
                "missing_labels": int(sp_df["missing_label"].sum()) if len(sp_df) else 0,
                "orphan_labels": int(len(orphan_labels[sp])),
                "empty_labels": int(sp_df["empty_label"].sum()) if len(sp_df) else 0,
                "images_with_label_errors": int((sp_df["num_label_errors"] > 0).sum()) if len(sp_df) else 0,
                "total_label_errors": int(sp_df["num_label_errors"].sum()) if len(sp_df) else 0,
                "clipped_boxes": int(sp_df["num_clipped_boxes"].sum()) if len(sp_df) else 0,
                "duplicate_box_pairs": int(sp_df["num_dup_boxes"].sum()) if len(sp_df) else 0,
                "within_split_md5_dup_groups": int(len(within_split_dups[sp])),
                "within_split_md5_dup_extra_files": int(sp_within_dup_extra),
                "unparsed_filenames": int((~sp_df["parsed_filename"]).sum()) if len(sp_df) else 0,
                "unique_matches": int(sp_df.loc[sp_df["parsed_filename"], "match_id"].nunique()) if len(sp_df) else 0,
                "recommended_exclusions": int(sum(1 for e in exclude_list if e["split"] == sp)),
            }
        )
    cleaning_log_df = pd.DataFrame(log_rows)

    problems: dict[str, Any] = {
        "dataset": ds_cfg["name"],
        "limited_run": limit_per_split is not None,
        "limit_per_split": limit_per_split,
        "md5_computed": compute_md5,
        "interim_equals_raw": len(exclude_list) == 0,
        "preexisting_cache_files": preexisting_cache_files,
        "counts": {
            "total_images": int(len(images_df)),
            "total_valid_boxes": int(len(boxes_df)),
            "corrupted_images": int(images_df["corrupted"].sum()) if len(images_df) else 0,
            "missing_labels": int(images_df["missing_label"].sum()) if len(images_df) else 0,
            "orphan_labels": int(sum(len(v) for v in orphan_labels.values())),
            "empty_labels": int(images_df["empty_label"].sum()) if len(images_df) else 0,
            "total_label_errors": int(len(all_label_issues)),
            "clipped_boxes": int(images_df["num_clipped_boxes"].sum()) if len(images_df) else 0,
            "duplicate_box_pairs": int(len(all_dup_boxes)),
            "within_split_md5_dup_groups": {sp: len(within_split_dups[sp]) for sp in splits},
            "cross_split_md5_dup_groups": len(cross_split_dups),
            "cross_split_match_leakage": len(cross_split_matches),
            "unparsed_filenames": len(unparsed_filenames),
            "recommended_exclusions": len(exclude_list),
        },
        "corrupted_images": [
            {"split": str(r.split), "image_rel": str(r.image_rel), "error": str(r.image_error)}
            for r in images_df[images_df["corrupted"]].itertuples(index=False)
        ] if len(images_df) else [],
        "missing_labels": [
            {"split": str(r.split), "image_rel": str(r.image_rel)}
            for r in images_df[images_df["missing_label"]].itertuples(index=False)
        ] if len(images_df) else [],
        "orphan_labels": orphan_labels,
        "empty_labels_sample": [
            {"split": str(r.split), "image_rel": str(r.image_rel)}
            for r in images_df[images_df["empty_label"]].head(50).itertuples(index=False)
        ] if len(images_df) else [],
        "label_issues": all_label_issues[:200],
        "duplicate_box_pairs": all_dup_boxes[:200],
        "within_split_md5_duplicates": within_split_dups,
        "cross_split_md5_duplicates": cross_split_dups,
        "cross_split_match_leakage": cross_split_matches,
        "unparsed_filenames": unparsed_filenames[:200],
        "recommended_exclusions": exclude_list,
    }

    # Write outputs to interim_dir
    interim_dir.mkdir(parents=True, exist_ok=True)
    cleaning_log_df.to_csv(interim_dir / "cleaning_log.csv", index=False)
    (interim_dir / "problems.json").write_text(
        json.dumps(problems, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    exclude_path = interim_dir / "exclude_list.txt"
    if exclude_list:
        lines = [f"{item['split']}\t{item['image_rel']}\t{item['reason']}" for item in exclude_list]
        exclude_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif exclude_path.exists():
        exclude_path.unlink()

    return AuditResult(
        images_df=images_df,
        boxes_df=boxes_df,
        cleaning_log_df=cleaning_log_df,
        problems=problems,
        exclude_list=exclude_list,
    )
