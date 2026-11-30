"""Layer 6.3 — Exploratory Data Analysis (EDA) for Football Object Detection.

Produces quantitative statistics tailored to Layer 6.4 (Preprocessing) and
Layer 7.1 (Model Selection), including resolution-stratified box geometry,
letterbox ball-scale degradation at multiple `imgsz`, ball-person occlusion,
outliers, and per-image slice tags (`image_tags.csv`) for future Error Analysis.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.audit import AuditResult


def compute_letterbox_box_sizes(
    w_px: np.ndarray,
    h_px: np.ndarray,
    img_w: np.ndarray,
    img_h: np.ndarray,
    target_imgsz: int,
) -> dict[str, np.ndarray]:
    """Simulate aspect-ratio-preserving letterbox resize to `target_imgsz` square input."""
    scale = np.minimum(target_imgsz / img_w, target_imgsz / img_h)
    scaled_w = w_px * scale
    scaled_h = h_px * scale
    scaled_sqrt_area = np.sqrt(scaled_w * scaled_h)
    scaled_min_side = np.minimum(scaled_w, scaled_h)
    return {
        "scale": scale,
        "w_px": scaled_w,
        "h_px": scaled_h,
        "sqrt_area_px": scaled_sqrt_area,
        "min_side_px": scaled_min_side,
    }


def _summarize_series(series: pd.Series, quantiles: list[float]) -> dict[str, float | int]:
    """Compute clean summary statistics & quantiles for a numeric series."""
    clean = series.dropna().astype(float)
    if clean.empty:
        return {"count": 0}

    stats: dict[str, float | int] = {
        "count": int(len(clean)),
        "mean": round(float(clean.mean()), 4),
        "std": round(float(clean.std(ddof=0)), 4),
        "min": round(float(clean.min()), 4),
    }
    q_vals = np.quantile(clean.to_numpy(), quantiles)
    for q, val in zip(quantiles, q_vals):
        key = f"p{int(round(q * 100)):02d}"
        stats[key] = round(float(val), 4)
    stats["max"] = round(float(clean.max()), 4)
    return stats


def compute_ball_person_overlap(
    boxes_df: pd.DataFrame,
    touch_thr: float = 0.0,
    heavy_thr: float = 0.5,
) -> pd.DataFrame:
    """Annotate `boxes_df` with max ball-to-person IoA (Intersection over Ball Area) and IoU."""
    df = boxes_df.copy()
    df["max_person_ioa"] = np.nan
    df["max_person_iou"] = np.nan
    df["overlaps_person"] = False
    df["heavy_overlap_person"] = False

    if df.empty:
        return df

    ball_mask = df["class_id"] == 0
    if not ball_mask.any():
        return df

    # Group by (split, stem) only for images containing at least one ball
    ball_keys = set(zip(df.loc[ball_mask, "split"], df.loc[ball_mask, "stem"]))
    key_index = pd.MultiIndex.from_arrays([df["split"], df["stem"]])
    relevant = df[key_index.isin(ball_keys)]

    max_ioa_map: dict[int, float] = {}
    max_iou_map: dict[int, float] = {}

    for (_split, _stem), grp in relevant.groupby(["split", "stem"], sort=False):
        balls = grp[grp["class_id"] == 0]
        persons = grp[grp["class_id"] == 1]

        if persons.empty:
            for idx in balls.index:
                max_ioa_map[idx] = 0.0
                max_iou_map[idx] = 0.0
            continue

        px1 = persons["x1"].to_numpy()
        py1 = persons["y1"].to_numpy()
        px2 = persons["x2"].to_numpy()
        py2 = persons["y2"].to_numpy()
        p_area = np.maximum(0.0, px2 - px1) * np.maximum(0.0, py2 - py1)

        for idx, b in balls.iterrows():
            bx1, by1, bx2, by2 = b["x1"], b["y1"], b["x2"], b["y2"]
            b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            if b_area <= 0.0:
                max_ioa_map[idx] = 0.0
                max_iou_map[idx] = 0.0
                continue

            ix1 = np.maximum(bx1, px1)
            iy1 = np.maximum(by1, py1)
            ix2 = np.minimum(bx2, px2)
            iy2 = np.minimum(by2, py2)
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)

            ioa = inter / b_area
            union = b_area + p_area - inter
            iou = np.where(union > 0.0, inter / union, 0.0)
            max_ioa_map[idx] = float(np.max(ioa))
            max_iou_map[idx] = float(np.max(iou))

    if max_ioa_map:
        idxs = list(max_ioa_map.keys())
        ioa_vals = np.array([max_ioa_map[i] for i in idxs], dtype=float)
        iou_vals = np.array([max_iou_map[i] for i in idxs], dtype=float)
        df.loc[idxs, "max_person_ioa"] = ioa_vals
        df.loc[idxs, "max_person_iou"] = iou_vals
        df.loc[idxs, "overlaps_person"] = ioa_vals > touch_thr
        df.loc[idxs, "heavy_overlap_person"] = ioa_vals >= heavy_thr

    return df


def _classify_resolution_group(resolution: str) -> str:
    """Group resolutions into 1920x1080, 1280x720, <720p, or other."""
    if resolution in ("1920x1080", "1280x720"):
        return resolution
    if "x" in resolution:
        try:
            _w, h = resolution.split("x")
            if int(h) < 720:
                return "<720p"
            return "other"
        except ValueError:
            return "corrupted"
    return "corrupted"


def _assign_ball_size_bin(min_sqrt_area: float, bins_cfg: dict[str, float]) -> str:
    if math.isnan(min_sqrt_area):
        return "no_ball"
    if min_sqrt_area < bins_cfg["tiny_max"]:
        return "tiny"
    if min_sqrt_area < bins_cfg["small_max"]:
        return "small"
    if min_sqrt_area < bins_cfg["medium_max"]:
        return "medium"
    return "large"


def _assign_person_count_bin(person_count: int, bins_cfg: dict[str, int]) -> str:
    if person_count == 0:
        return "zero"
    if person_count <= bins_cfg["sparse_max"]:
        return "sparse"
    if person_count <= bins_cfg["normal_max"]:
        return "normal"
    return "crowded"


def run_eda(
    audit_result: AuditResult,
    cfg: dict[str, Any],
    eda_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run full Layer 6.3 EDA, export artifacts to `eda_dir`, and return structured outputs."""
    eda_cfg = cfg["eda"]
    splits: list[str] = list(cfg["dataset"]["splits"])
    quantiles: list[float] = [float(q) for q in eda_cfg["quantiles"]]
    target_imgsz_list: list[int] = [int(s) for s in eda_cfg["target_imgsz"]]
    stride_thresholds: list[float] = [float(t) for t in eda_cfg["stride_thresholds_px"]]
    ball_bins_cfg = eda_cfg["ball_size_bins_px"]
    person_bins_cfg = eda_cfg["person_count_bins"]
    out_cfg = eda_cfg["outliers"]
    occ_cfg = eda_cfg["occlusion"]

    images_df = audit_result.images_df.copy()
    boxes_df = compute_ball_person_overlap(
        audit_result.boxes_df,
        touch_thr=float(occ_cfg["touch_ioa_threshold"]),
        heavy_thr=float(occ_cfg["heavy_ioa_threshold"]),
    )

    if not images_df.empty:
        images_df["resolution_group"] = images_df["resolution"].map(_classify_resolution_group)
    if not boxes_df.empty:
        boxes_df["resolution"] = (
            boxes_df["image_width"].fillna(0).astype(int).astype(str)
            + "x"
            + boxes_df["image_height"].fillna(0).astype(int).astype(str)
        )
        boxes_df["resolution_group"] = boxes_df["resolution"].map(_classify_resolution_group)

        # Add simulated letterbox ball scales for every target imgsz
        for imgsz in target_imgsz_list:
            resized = compute_letterbox_box_sizes(
                w_px=boxes_df["w_px"].to_numpy(dtype=float),
                h_px=boxes_df["h_px"].to_numpy(dtype=float),
                img_w=boxes_df["image_width"].to_numpy(dtype=float),
                img_h=boxes_df["image_height"].to_numpy(dtype=float),
                target_imgsz=imgsz,
            )
            boxes_df[f"lb{imgsz}_sqrt_area_px"] = resized["sqrt_area_px"]
            boxes_df[f"lb{imgsz}_min_side_px"] = resized["min_side_px"]

    # 1. Per-split overview: images, matches, leagues, seasons, resolutions, live vs replay
    split_overview: dict[str, Any] = {}
    for sp in splits:
        sp_img = images_df[images_df["split"] == sp]
        sp_box = boxes_df[boxes_df["split"] == sp] if not boxes_df.empty else pd.DataFrame()
        n_img = int(len(sp_img))
        n_ball_img = int((sp_img["num_ball"] > 0).sum()) if n_img else 0
        n_multi_ball = int((sp_img["num_ball"] >= 2).sum()) if n_img else 0
        n_zero_ball = int((sp_img["num_ball"] == 0).sum()) if n_img else 0
        n_replay = int(sp_img["is_replay"].sum()) if n_img else 0
        n_ball_box = int((sp_box["class_id"] == 0).sum()) if len(sp_box) else 0
        n_person_box = int((sp_box["class_id"] == 1).sum()) if len(sp_box) else 0

        split_overview[sp] = {
            "num_images": n_img,
            "num_matches": int(sp_img.loc[sp_img["parsed_filename"], "match_id"].nunique()) if n_img else 0,
            "num_boxes": int(len(sp_box)),
            "num_ball_boxes": n_ball_box,
            "num_person_boxes": n_person_box,
            "person_to_ball_ratio": round(n_person_box / n_ball_box, 3) if n_ball_box > 0 else None,
            "images_with_0_ball": n_zero_ball,
            "images_with_1_ball": int((sp_img["num_ball"] == 1).sum()) if n_img else 0,
            "images_with_ge2_ball": n_multi_ball,
            "pct_images_with_ball": round(100.0 * n_ball_img / n_img, 2) if n_img else 0.0,
            "live_frames": n_img - n_replay,
            "replay_frames": n_replay,
            "pct_replay_frames": round(100.0 * n_replay / n_img, 2) if n_img else 0.0,
            "resolutions": {
                str(k): int(v) for k, v in sp_img["resolution"].value_counts().items()
            },
            "leagues": {
                str(k): int(v) for k, v in sp_img.loc[sp_img["parsed_filename"], "league"].value_counts().items()
            },
            "seasons": {
                str(k): int(v) for k, v in sp_img.loc[sp_img["parsed_filename"], "season"].value_counts().items()
            },
            "person_per_image": _summarize_series(sp_img["num_person"], quantiles),
        }

    # Match splits table (`match_splits.csv`)
    parsed_imgs = images_df[images_df["parsed_filename"]]
    if not parsed_imgs.empty:
        match_splits_df = (
            parsed_imgs.groupby(["split", "league", "season", "match_id"], as_index=False)
            .agg(
                num_images=("stem", "count"),
                images_with_ball=("num_ball", lambda s: int((s > 0).sum())),
                replay_frames=("is_replay", "sum"),
                total_balls=("num_ball", "sum"),
                total_persons=("num_person", "sum"),
                resolutions=("resolution", lambda s: ",".join(sorted(set(s)))),
            )
            .sort_values(["split", "league", "season", "match_id"])
        )
    else:
        match_splits_df = pd.DataFrame(
            columns=[
                "split", "league", "season", "match_id", "num_images",
                "images_with_ball", "replay_frames", "total_balls", "total_persons", "resolutions",
            ]
        )

    # 2. Box geometry distributions (overall & by split & by resolution group)
    geometry_summary: dict[str, Any] = {}
    for cls_id, cls_name in sorted((int(k), str(v)) for k, v in cfg["dataset"]["classes"].items()):
        cls_df = boxes_df[boxes_df["class_id"] == cls_id] if not boxes_df.empty else pd.DataFrame()
        cls_stats: dict[str, Any] = {
            "overall": {
                "w_px": _summarize_series(cls_df["w_px"], quantiles) if len(cls_df) else {"count": 0},
                "h_px": _summarize_series(cls_df["h_px"], quantiles) if len(cls_df) else {"count": 0},
                "sqrt_area_px": _summarize_series(cls_df["sqrt_area_px"], quantiles) if len(cls_df) else {"count": 0},
                "min_side_px": _summarize_series(cls_df["min_side_px"], quantiles) if len(cls_df) else {"count": 0},
                "aspect_ratio": _summarize_series(cls_df["aspect_ratio"], quantiles) if len(cls_df) else {"count": 0},
                "w_norm": _summarize_series(cls_df["w_norm"], quantiles) if len(cls_df) else {"count": 0},
                "h_norm": _summarize_series(cls_df["h_norm"], quantiles) if len(cls_df) else {"count": 0},
            },
            "by_split": {},
            "by_resolution_group": {},
        }
        for sp in splits:
            sp_cls = cls_df[cls_df["split"] == sp] if len(cls_df) else pd.DataFrame()
            cls_stats["by_split"][sp] = {
                "w_px": _summarize_series(sp_cls["w_px"], quantiles) if len(sp_cls) else {"count": 0},
                "h_px": _summarize_series(sp_cls["h_px"], quantiles) if len(sp_cls) else {"count": 0},
                "sqrt_area_px": _summarize_series(sp_cls["sqrt_area_px"], quantiles) if len(sp_cls) else {"count": 0},
                "h_norm": _summarize_series(sp_cls["h_norm"], quantiles) if len(sp_cls) else {"count": 0},
            }
        if len(cls_df):
            for res_grp, grp_df in cls_df.groupby("resolution_group"):
                cls_stats["by_resolution_group"][str(res_grp)] = {
                    "count": int(len(grp_df)),
                    "w_px": _summarize_series(grp_df["w_px"], quantiles),
                    "h_px": _summarize_series(grp_df["h_px"], quantiles),
                    "sqrt_area_px": _summarize_series(grp_df["sqrt_area_px"], quantiles),
                    "h_norm": _summarize_series(grp_df["h_norm"], quantiles),
                }
        geometry_summary[cls_name] = cls_stats

    # 3. Letterbox ball-scale degradation analysis (crucial for imgsz & P2/P3 stride selection)
    ball_df = boxes_df[boxes_df["class_id"] == 0] if not boxes_df.empty else pd.DataFrame()
    letterbox_ball_analysis: dict[str, Any] = {}
    for imgsz in target_imgsz_list:
        sqrt_col = f"lb{imgsz}_sqrt_area_px"
        min_col = f"lb{imgsz}_min_side_px"
        if len(ball_df):
            sqrt_vals = ball_df[sqrt_col].dropna().to_numpy(dtype=float)
            min_vals = ball_df[min_col].dropna().to_numpy(dtype=float)
            n_b = len(sqrt_vals)
            pct_sqrt_below = {
                f"lt_{int(t)}px": round(100.0 * float(np.sum(sqrt_vals < t)) / n_b, 2)
                for t in stride_thresholds
            }
            pct_min_below = {
                f"lt_{int(t)}px": round(100.0 * float(np.sum(min_vals < t)) / n_b, 2)
                for t in stride_thresholds
            }
            letterbox_ball_analysis[str(imgsz)] = {
                "sqrt_area_px": _summarize_series(ball_df[sqrt_col], quantiles),
                "min_side_px": _summarize_series(ball_df[min_col], quantiles),
                "pct_sqrt_area_below": pct_sqrt_below,
                "pct_min_side_below": pct_min_below,
            }
        else:
            letterbox_ball_analysis[str(imgsz)] = {"count": 0}

    # 4. Spatial distribution (center coordinates & edge proximity)
    spatial_summary: dict[str, Any] = {}
    for cls_id, cls_name in sorted((int(k), str(v)) for k, v in cfg["dataset"]["classes"].items()):
        cls_df = boxes_df[boxes_df["class_id"] == cls_id] if not boxes_df.empty else pd.DataFrame()
        if len(cls_df):
            near_edge = (
                (cls_df["xc"] < 0.05) | (cls_df["xc"] > 0.95)
                | (cls_df["yc"] < 0.05) | (cls_df["yc"] > 0.95)
            )
            spatial_summary[cls_name] = {
                "xc": _summarize_series(cls_df["xc"], quantiles),
                "yc": _summarize_series(cls_df["yc"], quantiles),
                "pct_near_5pct_border": round(100.0 * float(near_edge.mean()), 2),
            }
        else:
            spatial_summary[cls_name] = {"count": 0}

    # 5. Ball-person overlap / occlusion analysis
    occlusion_summary: dict[str, Any] = {}
    if len(ball_df):
        n_b = len(ball_df)
        ioa_arr = ball_df["max_person_ioa"].fillna(0.0).to_numpy(dtype=float)
        occlusion_summary = {
            "total_balls": int(n_b),
            "balls_touching_person_count": int(np.sum(ioa_arr > float(occ_cfg["touch_ioa_threshold"]))),
            "balls_touching_person_pct": round(100.0 * float(np.mean(ioa_arr > float(occ_cfg["touch_ioa_threshold"]))), 2),
            "balls_heavy_overlap_count": int(np.sum(ioa_arr >= float(occ_cfg["heavy_ioa_threshold"]))),
            "balls_heavy_overlap_pct": round(100.0 * float(np.mean(ioa_arr >= float(occ_cfg["heavy_ioa_threshold"]))), 2),
            "balls_inside_person_ge95_count": int(np.sum(ioa_arr >= 0.95)),
            "balls_inside_person_ge95_pct": round(100.0 * float(np.mean(ioa_arr >= 0.95)), 2),
            "ioa_quantiles_when_touching": _summarize_series(
                ball_df.loc[ball_df["overlaps_person"], "max_person_ioa"],
                quantiles,
            ),
        }
    else:
        occlusion_summary = {"total_balls": 0}

    # 6. Outlier detection
    person_df = boxes_df[boxes_df["class_id"] == 1] if not boxes_df.empty else pd.DataFrame()
    outliers_summary: dict[str, Any] = {}
    outlier_image_keys: set[tuple[str, str]] = set()

    def _record_outliers(sub_df: pd.DataFrame, max_examples: int = 15) -> dict[str, Any]:
        for r in sub_df.itertuples(index=False):
            outlier_image_keys.add((str(r.split), str(r.stem)))
        return {
            "count": int(len(sub_df)),
            "by_split": {str(k): int(v) for k, v in sub_df["split"].value_counts().items()} if len(sub_df) else {},
            "examples": [
                {
                    "split": str(r.split),
                    "stem": str(r.stem),
                    "w_px": round(float(r.w_px), 2),
                    "h_px": round(float(r.h_px), 2),
                    "aspect_ratio": round(float(r.aspect_ratio), 3),
                }
                for r in sub_df.head(max_examples).itertuples(index=False)
            ],
        }

    if len(ball_df):
        outliers_summary["ball_tiny_lt_5px"] = _record_outliers(
            ball_df[ball_df["sqrt_area_px"] < float(out_cfg["tiny_ball_px"])]
        )
        outliers_summary["ball_large_gt_60px"] = _record_outliers(
            ball_df[ball_df["sqrt_area_px"] > float(out_cfg["large_ball_px"])]
        )
        outliers_summary["ball_extreme_aspect_ratio"] = _record_outliers(
            ball_df[
                (ball_df["aspect_ratio"] > float(out_cfg["max_ball_aspect_ratio"]))
                | (ball_df["aspect_ratio"] < float(out_cfg["min_ball_aspect_ratio"]))
            ]
        )
    if len(person_df):
        outliers_summary["person_height_gt_250px"] = _record_outliers(
            person_df[person_df["h_px"] > float(out_cfg["max_person_height_px"])]
        )
        outliers_summary["person_height_lt_15px"] = _record_outliers(
            person_df[person_df["h_px"] < float(out_cfg["min_person_height_px"])]
        )
        outliers_summary["person_extreme_aspect_ratio"] = _record_outliers(
            person_df[
                (person_df["aspect_ratio"] < float(out_cfg["min_person_aspect_ratio"]))
                | (person_df["aspect_ratio"] > float(out_cfg["max_person_aspect_ratio"]))
            ]
        )

    multi_ball_imgs = images_df[images_df["num_ball"] >= 2]
    zero_person_imgs = images_df[images_df["num_person"] == 0]
    for r in multi_ball_imgs.itertuples(index=False):
        outlier_image_keys.add((str(r.split), str(r.stem)))
    outliers_summary["images_with_ge2_balls"] = {
        "count": int(len(multi_ball_imgs)),
        "by_split": {str(k): int(v) for k, v in multi_ball_imgs["split"].value_counts().items()},
        "examples": [
            {"split": str(r.split), "stem": str(r.stem), "num_ball": int(r.num_ball)}
            for r in multi_ball_imgs.head(15).itertuples(index=False)
        ],
    }
    outliers_summary["images_with_0_persons"] = {
        "count": int(len(zero_person_imgs)),
        "by_split": {str(k): int(v) for k, v in zero_person_imgs["split"].value_counts().items()},
    }

    # 7. Build `image_tags.csv` for future Validation Error Analysis slicing
    per_img_ball = (
        ball_df.groupby(["split", "stem"], as_index=False)
        .agg(
            ball_min_sqrt_area_px=("sqrt_area_px", "min"),
            ball_overlaps_person=("overlaps_person", "any"),
            ball_heavy_overlap=("heavy_overlap_person", "any"),
        )
        if len(ball_df)
        else pd.DataFrame(
            columns=["split", "stem", "ball_min_sqrt_area_px", "ball_overlaps_person", "ball_heavy_overlap"]
        )
    )
    per_img_person = (
        person_df.groupby(["split", "stem"], as_index=False)
        .agg(max_person_height_px=("h_px", "max"))
        if len(person_df)
        else pd.DataFrame(columns=["split", "stem", "max_person_height_px"])
    )

    tags_df = images_df[
        [
            "split", "stem", "league", "season", "match_id", "is_replay",
            "width", "height", "resolution", "resolution_group",
            "num_ball", "num_person", "num_boxes",
        ]
    ].copy()
    tags_df = tags_df.merge(per_img_ball, on=["split", "stem"], how="left")
    tags_df = tags_df.merge(per_img_person, on=["split", "stem"], how="left")

    tags_df["has_ball"] = tags_df["num_ball"] > 0
    tags_df["ball_overlaps_person"] = tags_df["ball_overlaps_person"].fillna(False).astype(bool)
    tags_df["ball_heavy_overlap"] = tags_df["ball_heavy_overlap"].fillna(False).astype(bool)
    tags_df["ball_size_bin"] = tags_df["ball_min_sqrt_area_px"].apply(
        lambda v: _assign_ball_size_bin(float(v) if pd.notna(v) else float("nan"), ball_bins_cfg)
    )
    tags_df["person_count_bin"] = tags_df["num_person"].apply(
        lambda v: _assign_person_count_bin(int(v), person_bins_cfg)
    )
    tags_df["has_outlier"] = [
        (str(sp), str(st)) in outlier_image_keys
        for sp, st in zip(tags_df["split"], tags_df["stem"])
    ]

    # Rename for clear schema
    tags_df = tags_df.rename(columns={"num_ball": "ball_count", "num_person": "person_count"})
    tags_cols = [
        "split", "stem", "league", "season", "match_id", "is_replay",
        "width", "height", "resolution", "resolution_group",
        "has_ball", "ball_count", "ball_min_sqrt_area_px", "ball_size_bin",
        "person_count", "person_count_bin", "max_person_height_px",
        "ball_overlaps_person", "ball_heavy_overlap", "has_outlier",
    ]
    image_tags_df = tags_df[tags_cols]

    # Tag distribution summary
    tag_distributions = {
        "ball_size_bin_by_split": {
            sp: {
                str(k): int(v)
                for k, v in image_tags_df[image_tags_df["split"] == sp]["ball_size_bin"].value_counts().items()
            }
            for sp in splits
        },
        "person_count_bin_by_split": {
            sp: {
                str(k): int(v)
                for k, v in image_tags_df[image_tags_df["split"] == sp]["person_count_bin"].value_counts().items()
            }
            for sp in splits
        },
    }

    total_ball_boxes = int((boxes_df["class_id"] == 0).sum()) if len(boxes_df) else 0
    total_person_boxes = int((boxes_df["class_id"] == 1).sum()) if len(boxes_df) else 0
    total_images = int(len(images_df))
    total_ball_images = int((images_df["num_ball"] > 0).sum()) if total_images else 0

    summary: dict[str, Any] = {
        "dataset": cfg["dataset"]["name"],
        "overall": {
            "total_images": total_images,
            "total_matches": int(images_df.loc[images_df["parsed_filename"], "match_id"].nunique()) if total_images else 0,
            "total_boxes": int(len(boxes_df)),
            "total_ball_boxes": total_ball_boxes,
            "total_person_boxes": total_person_boxes,
            "person_to_ball_ratio": round(total_person_boxes / total_ball_boxes, 3) if total_ball_boxes > 0 else None,
            "images_with_ball": total_ball_images,
            "pct_images_with_ball": round(100.0 * total_ball_images / total_images, 2) if total_images else 0.0,
            "images_without_ball": total_images - total_ball_images,
            "pct_images_without_ball": round(100.0 * (total_images - total_ball_images) / total_images, 2) if total_images else 0.0,
        },
        "audit_counts": audit_result.problems["counts"],
        "by_split": split_overview,
        "geometry": geometry_summary,
        "letterbox_ball_scale": letterbox_ball_analysis,
        "spatial": spatial_summary,
        "ball_person_occlusion": occlusion_summary,
        "outliers": outliers_summary,
        "tag_distributions": tag_distributions,
    }

    # Export EDA artifacts
    eda_dir.mkdir(parents=True, exist_ok=True)
    (eda_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    match_splits_df.to_csv(eda_dir / "match_splits.csv", index=False)
    image_tags_df.to_csv(eda_dir / "image_tags.csv", index=False)
    boxes_df.to_csv(eda_dir / "box_stats.csv", index=False)

    return summary, image_tags_df, boxes_df, match_splits_df
