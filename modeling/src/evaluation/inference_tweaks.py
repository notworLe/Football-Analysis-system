"""Inference-time tweaks for YOLO26n football detection (no retraining required).

Implements pure PyTorch/NumPy inference strategies tailored for tiny footballs
and YOLO26n's NMS-free (`end2end=True`) head:
    1. Multi-resolution single-scale inference (e.g., imgsz=1280, 1408, 1536).
    2. Custom Test-Time Augmentation (TTA): horizontal flip and multi-scale views
       fused via class-wise Weighted Boxes Fusion (WBF), because Ultralytics'
       built-in `augment=True` explicitly skips `end2end=True` models.
    3. Custom SAHI-style tiled inference targeted specifically at 1080p frames
       (1920x1080 -> overlapping 2x2 tiles + full-frame pass merged via
       class-wise Greedy NMM/IOS or ball-only hybrid fusion), leaving native
       720p frames at standard full-frame speed.

All fusion methods are strictly class-wise (`agnostic_nms=False`) to preserve
balls overlapping players (47.3% of dataset balls).
"""

from __future__ import annotations

import gc
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from tqdm import tqdm

from src.evaluation.metrics import ImageEvalRecord, compute_iou_matrix, load_gt_boxes_px


@dataclass(frozen=True)
class TTAView:
    """One view in a custom TTA ensemble."""

    imgsz: int
    hflip: bool = False
    weight: float = 1.0


@dataclass(frozen=True)
class InferenceTweakConfig:
    """Serializable configuration for a single inference tweak experiment."""

    name: str
    mode: str = "single"  # "single" | "tta" | "sahi_1080p"
    imgsz: int = 1280
    description: str = ""
    # TTA parameters
    tta_views: tuple[TTAView, ...] = field(default_factory=tuple)
    # SAHI parameters (applied only when width >= sahi_min_width or height >= sahi_min_height)
    sahi_min_width: int = 1600
    sahi_min_height: int = 900
    sahi_tile_w: int = 1120
    sahi_tile_h: int = 640
    sahi_tile_imgsz: int = 1280
    sahi_include_full_frame: bool = True
    sahi_ball_only_tiles: bool = False
    sahi_tile_score_weight: float = 1.0
    # Class-wise merge parameters (agnostic_nms is ALWAYS False)
    merge_method: str = "wbf"  # "wbf" | "nmm"
    iou_thr_ball: float = 0.40
    iou_thr_person: float = 0.55
    ios_thr_person: float = 0.65
    skip_box_thr: float = 0.01

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_default_step1_configs() -> list[InferenceTweakConfig]:
    """Build the exact Step 1 inference-tweak sweep requested by PROMPT_V2.md."""
    return [
        InferenceTweakConfig(
            name="baseline_1280",
            mode="single",
            imgsz=1280,
            description="Standard single-scale inference at imgsz=1280 (reference baseline).",
        ),
        InferenceTweakConfig(
            name="imgsz_1408",
            mode="single",
            imgsz=1408,
            description="Higher-resolution single-scale inference at imgsz=1408 (no retrain).",
        ),
        InferenceTweakConfig(
            name="imgsz_1536",
            mode="single",
            imgsz=1536,
            description="Higher-resolution single-scale inference at imgsz=1536 (no retrain).",
        ),
        InferenceTweakConfig(
            name="tta_native_augment_1280",
            mode="native_tta",
            imgsz=1280,
            description="Ultralytics native TTA (augment=True) at imgsz=1280 (scales [1.0, 0.83, 0.67] + flip).",
        ),
        InferenceTweakConfig(
            name="tta_hflip_1280",
            mode="tta",
            imgsz=1280,
            tta_views=(
                TTAView(imgsz=1280, hflip=False, weight=1.0),
                TTAView(imgsz=1280, hflip=True, weight=1.0),
            ),
            merge_method="wbf",
            iou_thr_ball=0.40,
            iou_thr_person=0.55,
            description="Custom 2-view TTA (1280 orig + 1280 hflip) with class-wise WBF.",
        ),
        InferenceTweakConfig(
            name="tta_ms_hflip_1280_1536",
            mode="tta",
            imgsz=1280,
            tta_views=(
                TTAView(imgsz=1280, hflip=False, weight=1.0),
                TTAView(imgsz=1280, hflip=True, weight=1.0),
                TTAView(imgsz=1536, hflip=False, weight=1.0),
            ),
            merge_method="wbf",
            iou_thr_ball=0.40,
            iou_thr_person=0.55,
            description="Custom 3-view multi-scale TTA (1280 orig + 1280 hflip + 1536 orig) with class-wise WBF.",
        ),
        InferenceTweakConfig(
            name="sahi_1080p_full_nmm",
            mode="sahi_1080p",
            imgsz=1280,
            sahi_tile_w=1120,
            sahi_tile_h=640,
            sahi_tile_imgsz=1280,
            sahi_include_full_frame=True,
            sahi_ball_only_tiles=False,
            merge_method="nmm",
            iou_thr_ball=0.40,
            iou_thr_person=0.55,
            ios_thr_person=0.65,
            description="Custom SAHI on 1080p (2x2 tiles 1120x640 @ 1280 + full-frame 1280) with class-wise Greedy NMM/IOS; 720p uses standard 1280.",
        ),
        InferenceTweakConfig(
            name="sahi_1080p_ball_hybrid",
            mode="sahi_1080p",
            imgsz=1280,
            sahi_tile_w=1120,
            sahi_tile_h=640,
            sahi_tile_imgsz=1280,
            sahi_include_full_frame=True,
            sahi_ball_only_tiles=True,
            sahi_tile_score_weight=0.90,
            merge_method="nmm",
            iou_thr_ball=0.40,
            iou_thr_person=0.55,
            ios_thr_person=0.65,
            description="Custom SAHI on 1080p for ball only (full-frame person kept intact, 2x2 tiles + full-frame fused for ball with 0.90 tile weight); 720p uses standard 1280.",
        ),
    ]


def compute_ios_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute Intersection Over Smaller box area (IOS) for SAHI clipped-box merging."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ix1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    iy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    ix2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    iy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    min_area = np.minimum(area_a[:, None], area_b[None, :])
    return np.where(min_area > 0.0, inter / min_area, 0.0).astype(np.float32)


def weighted_boxes_fusion_classwise(
    view_boxes: list[np.ndarray],
    view_scores: list[np.ndarray],
    view_classes: list[np.ndarray],
    view_weights: list[float],
    *,
    iou_thr_ball: float = 0.40,
    iou_thr_person: float = 0.55,
    skip_box_thr: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse multi-view detections using class-wise Weighted Boxes Fusion (Solovyev et al.).

    Strictly keeps class 0 (`ball`) and class 1 (`person`) completely separate.
    """
    total_weight = float(sum(view_weights))
    if total_weight <= 0.0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    out_boxes: list[np.ndarray] = []
    out_scores: list[float] = []
    out_classes: list[int] = []

    present_classes: set[int] = set()
    for c_arr in view_classes:
        if len(c_arr) > 0:
            present_classes.update(int(c) for c in np.unique(c_arr))

    for cls_id in sorted(present_classes):
        iou_thr = iou_thr_ball if cls_id == 0 else iou_thr_person

        # Gather all boxes of this class across views: (weighted_score, box, view_idx)
        cand_boxes: list[np.ndarray] = []
        cand_scores: list[float] = []
        cand_views: list[int] = []

        for v_idx, (b_arr, s_arr, c_arr, w_v) in enumerate(
            zip(view_boxes, view_scores, view_classes, view_weights)
        ):
            if len(b_arr) == 0:
                continue
            mask = (c_arr == cls_id) & (s_arr >= skip_box_thr)
            if not np.any(mask):
                continue
            for box, sc in zip(b_arr[mask], s_arr[mask]):
                cand_boxes.append(box.astype(np.float32))
                cand_scores.append(float(sc) * float(w_v))
                cand_views.append(v_idx)

        if not cand_boxes:
            continue

        order = np.argsort(-np.asarray(cand_scores, dtype=np.float32))

        clusters_boxes: list[list[np.ndarray]] = []
        clusters_scores: list[list[float]] = []
        clusters_views: list[set[int]] = []
        fused_boxes_list: list[np.ndarray] = []

        for idx in order:
            box = cand_boxes[int(idx)]
            sc = cand_scores[int(idx)]
            v_idx = cand_views[int(idx)]

            if not fused_boxes_list:
                clusters_boxes.append([box])
                clusters_scores.append([sc])
                clusters_views.append({v_idx})
                fused_boxes_list.append(box.copy())
                continue

            fused_arr = np.stack(fused_boxes_list, axis=0)
            ious = compute_iou_matrix(box[None, :], fused_arr)[0]

            # Prefer matching a cluster that does not already contain a box from the same view
            best_c = -1
            best_iou = iou_thr
            for c_i, iou_val in enumerate(ious):
                if iou_val >= best_iou and v_idx not in clusters_views[c_i]:
                    best_iou = float(iou_val)
                    best_c = c_i

            if best_c >= 0:
                clusters_boxes[best_c].append(box)
                clusters_scores[best_c].append(sc)
                clusters_views[best_c].add(v_idx)
                ws = np.asarray(clusters_scores[best_c], dtype=np.float32)[:, None]
                bs = np.stack(clusters_boxes[best_c], axis=0)
                fused_boxes_list[best_c] = np.sum(bs * ws, axis=0) / np.maximum(np.sum(ws), 1e-9)
            else:
                clusters_boxes.append([box])
                clusters_scores.append([sc])
                clusters_views.append({v_idx})
                fused_boxes_list.append(box.copy())

        for fbox, sc_list in zip(fused_boxes_list, clusters_scores):
            fused_sc = float(sum(sc_list)) / total_weight
            out_boxes.append(fbox.astype(np.float32))
            out_scores.append(min(1.0, fused_sc))
            out_classes.append(cls_id)

    if not out_boxes:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    order_all = np.argsort(-np.asarray(out_scores, dtype=np.float32))
    boxes_out = np.stack(out_boxes, axis=0)[order_all].astype(np.float32)
    scores_out = np.asarray(out_scores, dtype=np.float32)[order_all]
    classes_out = np.asarray(out_classes, dtype=np.int64)[order_all]
    return boxes_out, scores_out, classes_out


def greedy_nmm_classwise(
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    *,
    iou_thr_ball: float = 0.40,
    iou_thr_person: float = 0.55,
    ios_thr_person: float = 0.65,
    skip_box_thr: float = 0.01,
    max_det: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Class-wise Greedy Non-Maximum Merging (SAHI-style) using IoU + IOS.

    For `ball` (cls 0): merges overlapping boxes across tiles/full-frame using
    confidence-weighted coordinates and keeps the peak confidence.
    For `person` (cls 1): suppresses partial tile-clipped duplicates using both
    IoU and IOS (Intersection Over Smaller area) so cut-in-half players on tile
    seams do not inflate FP.
    """
    if len(boxes) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    keep_mask = scores >= skip_box_thr
    boxes = boxes[keep_mask]
    scores = scores[keep_mask]
    classes = classes[keep_mask]
    if len(boxes) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    out_boxes: list[np.ndarray] = []
    out_scores: list[float] = []
    out_classes: list[int] = []

    for cls_id in sorted(int(c) for c in np.unique(classes)):
        mask = classes == cls_id
        c_boxes = boxes[mask]
        c_scores = scores[mask]
        order = np.argsort(-c_scores)
        c_boxes = c_boxes[order]
        c_scores = c_scores[order]

        iou_thr = iou_thr_ball if cls_id == 0 else iou_thr_person
        use_ios = cls_id == 1

        suppressed = np.zeros(len(c_boxes), dtype=bool)
        for i in range(len(c_boxes)):
            if suppressed[i]:
                continue
            suppressed[i] = True
            anchor = c_boxes[i]
            anchor_sc = float(c_scores[i])

            rem_idx = np.flatnonzero(~suppressed)
            if len(rem_idx) > 0:
                rem_boxes = c_boxes[rem_idx]
                ious = compute_iou_matrix(anchor[None, :], rem_boxes)[0]
                if use_ios:
                    ios = compute_ios_matrix(anchor[None, :], rem_boxes)[0]
                    matched = (ious >= iou_thr) | (ios >= ios_thr_person)
                else:
                    matched = ious >= iou_thr

                matched_global = rem_idx[matched]
                if len(matched_global) > 0:
                    suppressed[matched_global] = True
                    if cls_id == 0:
                        # Confidence-weighted box refinement for tiny ball boxes
                        m_boxes = np.vstack([anchor[None, :], c_boxes[matched_global]])
                        m_scores = np.concatenate([[anchor_sc], c_scores[matched_global]])[:, None]
                        anchor = np.sum(m_boxes * m_scores, axis=0) / np.maximum(np.sum(m_scores), 1e-9)

            out_boxes.append(anchor.astype(np.float32))
            out_scores.append(anchor_sc)
            out_classes.append(cls_id)

    order_all = np.argsort(-np.asarray(out_scores, dtype=np.float32))[:max_det]
    return (
        np.stack(out_boxes, axis=0)[order_all].astype(np.float32),
        np.asarray(out_scores, dtype=np.float32)[order_all],
        np.asarray(out_classes, dtype=np.int64)[order_all],
    )


def build_2x2_tiles(width: int, height: int, tile_w: int, tile_h: int) -> list[tuple[int, int, int, int]]:
    """Build exact 2x2 overlapping tile coordinates covering [0, width] x [0, height]."""
    tw = min(int(tile_w), width)
    th = min(int(tile_h), height)
    xs = [0, max(0, width - tw)] if width > tw else [0]
    ys = [0, max(0, height - th)] if height > th else [0]
    tiles: list[tuple[int, int, int, int]] = []
    for y1 in ys:
        for x1 in xs:
            tiles.append((x1, y1, min(width, x1 + tw), min(height, y1 + th)))
    return tiles


def _extract_result_arrays(res: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    speed = getattr(res, "speed", None) or {}
    infer_ms = float(speed.get("inference", 0.0))
    boxes_obj = res.boxes
    if boxes_obj is not None and len(boxes_obj) > 0:
        xyxy = boxes_obj.xyxy.detach().cpu().numpy().astype(np.float32)
        scores = boxes_obj.conf.detach().cpu().numpy().astype(np.float32)
        clss = boxes_obj.cls.detach().cpu().numpy().astype(np.int64)
        return xyxy, scores, clss, infer_ms
    return (
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        np.zeros((0,), dtype=np.int64),
        infer_ms,
    )


def _get_fp16_kwargs(half: bool, device: int | str) -> dict[str, Any]:
    from ultralytics.cfg import DEFAULT_CFG

    use_half = bool(half) and torch.cuda.is_available() and str(device) != "cpu"
    if hasattr(DEFAULT_CFG, "quantize"):
        return {"quantize": 16} if use_half else {}
    return {"half": use_half}


def predict_image_with_config(
    model: Any,
    img_bgr: np.ndarray,
    cfg: InferenceTweakConfig,
    *,
    device: int | str = 0,
    half: bool = True,
    conf_infer: float = 0.01,
    max_det: int = 300,
    fp16_kwargs: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Run inference on one BGR image under `cfg` and return (xyxy, scores, classes, infer_ms, total_ms)."""
    if fp16_kwargs is None:
        fp16_kwargs = _get_fp16_kwargs(half=half, device=device)

    h, w = img_bgr.shape[:2]
    t0 = time.perf_counter()

    if cfg.mode == "single":
        res = model.predict(
            source=img_bgr,
            imgsz=int(cfg.imgsz),
            conf=conf_infer,
            device=device,
            agnostic_nms=False,
            max_det=max_det,
            verbose=False,
            **fp16_kwargs,
        )[0]
        xyxy, scores, clss, infer_ms = _extract_result_arrays(res)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return xyxy, scores, clss, infer_ms, total_ms

    if cfg.mode == "native_tta":
        res = model.predict(
            source=img_bgr,
            imgsz=int(cfg.imgsz),
            conf=conf_infer,
            device=device,
            agnostic_nms=False,
            augment=True,
            max_det=max_det,
            verbose=False,
            **fp16_kwargs,
        )[0]
        xyxy, scores, clss, infer_ms = _extract_result_arrays(res)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return xyxy, scores, clss, infer_ms, total_ms

    if cfg.mode == "tta":
        # Group views by imgsz so same-resolution views (e.g., orig + hflip) batch in 1 GPU call
        groups: dict[int, list[tuple[int, TTAView]]] = {}
        for idx, view in enumerate(cfg.tta_views):
            groups.setdefault(int(view.imgsz), []).append((idx, view))

        view_boxes: list[np.ndarray] = [np.zeros((0, 4), dtype=np.float32)] * len(cfg.tta_views)
        view_scores: list[np.ndarray] = [np.zeros((0,), dtype=np.float32)] * len(cfg.tta_views)
        view_classes: list[np.ndarray] = [np.zeros((0,), dtype=np.int64)] * len(cfg.tta_views)
        view_weights: list[float] = [float(v.weight) for v in cfg.tta_views]

        infer_ms_sum = 0.0
        for g_imgsz, indexed_views in groups.items():
            imgs_batch = [
                cv2.flip(img_bgr, 1) if v.hflip else img_bgr
                for _, v in indexed_views
            ]
            results = model.predict(
                source=imgs_batch,
                imgsz=g_imgsz,
                conf=conf_infer,
                device=device,
                agnostic_nms=False,
                max_det=max_det,
                verbose=False,
                **fp16_kwargs,
            )
            for (orig_idx, view), res in zip(indexed_views, results):
                xyxy, sc, cl, ims = _extract_result_arrays(res)
                infer_ms_sum += ims
                if view.hflip and len(xyxy) > 0:
                    x1_new = np.clip(w - xyxy[:, 2], 0.0, float(w))
                    x2_new = np.clip(w - xyxy[:, 0], 0.0, float(w))
                    xyxy = xyxy.copy()
                    xyxy[:, 0] = x1_new
                    xyxy[:, 2] = x2_new
                view_boxes[orig_idx] = xyxy
                view_scores[orig_idx] = sc
                view_classes[orig_idx] = cl

        fused_b, fused_s, fused_c = weighted_boxes_fusion_classwise(
            view_boxes=view_boxes,
            view_scores=view_scores,
            view_classes=view_classes,
            view_weights=view_weights,
            iou_thr_ball=cfg.iou_thr_ball,
            iou_thr_person=cfg.iou_thr_person,
            skip_box_thr=cfg.skip_box_thr,
        )
        if len(fused_s) > max_det:
            fused_b = fused_b[:max_det]
            fused_s = fused_s[:max_det]
            fused_c = fused_c[:max_det]
        total_ms = (time.perf_counter() - t0) * 1000.0
        return fused_b, fused_s, fused_c, infer_ms_sum, total_ms

    if cfg.mode == "sahi_1080p":
        is_high_res = (w >= cfg.sahi_min_width) or (h >= cfg.sahi_min_height)
        if not is_high_res:
            res = model.predict(
                source=img_bgr,
                imgsz=int(cfg.imgsz),
                conf=conf_infer,
                device=device,
                agnostic_nms=False,
                max_det=max_det,
                verbose=False,
                **fp16_kwargs,
            )[0]
            xyxy, scores, clss, infer_ms = _extract_result_arrays(res)
            total_ms = (time.perf_counter() - t0) * 1000.0
            return xyxy, scores, clss, infer_ms, total_ms

        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        all_classes: list[np.ndarray] = []
        infer_ms_sum = 0.0

        # 1. Optional full-frame pass (preserves large persons & global context)
        if cfg.sahi_include_full_frame:
            res_full = model.predict(
                source=img_bgr,
                imgsz=int(cfg.imgsz),
                conf=conf_infer,
                device=device,
                agnostic_nms=False,
                max_det=max_det,
                verbose=False,
                **fp16_kwargs,
            )[0]
            fb, fs, fc, f_ims = _extract_result_arrays(res_full)
            infer_ms_sum += f_ims
            if len(fb) > 0:
                all_boxes.append(fb)
                all_scores.append(fs)
                all_classes.append(fc)

        # 2. Batched 2x2 overlapping tile pass
        tile_coords = build_2x2_tiles(w, h, cfg.sahi_tile_w, cfg.sahi_tile_h)
        tile_crops = [img_bgr[ty1:ty2, tx1:tx2] for (tx1, ty1, tx2, ty2) in tile_coords]
        tile_results = model.predict(
            source=tile_crops,
            imgsz=int(cfg.sahi_tile_imgsz),
            conf=conf_infer,
            device=device,
            agnostic_nms=False,
            max_det=max_det,
            verbose=False,
            **fp16_kwargs,
        )

        for (tx1, ty1, tx2, ty2), res_t in zip(tile_coords, tile_results):
            tb, ts, tc, t_ims = _extract_result_arrays(res_t)
            infer_ms_sum += t_ims
            if len(tb) == 0:
                continue
            if cfg.sahi_ball_only_tiles:
                bmask = tc == 0
                tb, ts, tc = tb[bmask], ts[bmask], tc[bmask]
                if len(tb) == 0:
                    continue
            tb = tb.copy()
            tb[:, [0, 2]] += float(tx1)
            tb[:, [1, 3]] += float(ty1)
            tb[:, [0, 2]] = np.clip(tb[:, [0, 2]], 0.0, float(w))
            tb[:, [1, 3]] = np.clip(tb[:, [1, 3]], 0.0, float(h))
            if cfg.sahi_tile_score_weight != 1.0:
                ts = (ts * float(cfg.sahi_tile_score_weight)).astype(np.float32)
            all_boxes.append(tb)
            all_scores.append(ts)
            all_classes.append(tc)

        if not all_boxes:
            total_ms = (time.perf_counter() - t0) * 1000.0
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                infer_ms_sum,
                total_ms,
            )

        cat_b = np.concatenate(all_boxes, axis=0)
        cat_s = np.concatenate(all_scores, axis=0)
        cat_c = np.concatenate(all_classes, axis=0)

        merged_b, merged_s, merged_c = greedy_nmm_classwise(
            cat_b,
            cat_s,
            cat_c,
            iou_thr_ball=cfg.iou_thr_ball,
            iou_thr_person=cfg.iou_thr_person,
            ios_thr_person=cfg.ios_thr_person,
            skip_box_thr=cfg.skip_box_thr,
            max_det=max_det,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        return merged_b, merged_s, merged_c, infer_ms_sum, total_ms

    raise ValueError(f"Unsupported inference tweak mode: {cfg.mode}")


def check_ultralytics_native_tta_support(
    checkpoint_path: Path,
    sample_image_path: Path,
    *,
    imgsz: int = 1280,
    device: int | str = 0,
    half: bool = True,
) -> dict[str, Any]:
    """Verify whether Ultralytics' native `augment=True` runs or reverts on YOLO26n."""
    from ultralytics import YOLO

    model = YOLO(str(checkpoint_path))
    end2end = bool(getattr(model.model, "end2end", False))
    img_bgr = cv2.imread(str(sample_image_path))
    fp16_kwargs = _get_fp16_kwargs(half=half, device=device)

    r_base = model.predict(
        source=img_bgr,
        imgsz=imgsz,
        conf=0.01,
        device=device,
        agnostic_nms=False,
        augment=False,
        verbose=False,
        **fp16_kwargs,
    )[0]
    r_aug = model.predict(
        source=img_bgr,
        imgsz=imgsz,
        conf=0.01,
        device=device,
        agnostic_nms=False,
        augment=True,
        verbose=False,
        **fp16_kwargs,
    )[0]

    b1, s1, _, _ = _extract_result_arrays(r_base)
    b2, s2, _, _ = _extract_result_arrays(r_aug)
    identical = (len(b1) == len(b2)) and (len(b1) == 0 or (np.allclose(b1, b2, atol=1e-4) and np.allclose(s1, s2, atol=1e-4)))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "checkpoint": checkpoint_path.name,
        "model_end2end": end2end,
        "native_augment_identical_to_single_scale": bool(identical),
        "n_boxes_base": int(len(b1)),
        "n_boxes_augment_true": int(len(b2)),
        "note": (
            "Ultralytics DetectionModel._predict_augment explicitly reverts end2end=True (YOLO26n) "
            "back to single-scale inference; custom class-wise WBF TTA is used instead."
            if (end2end or identical)
            else "Ultralytics native augment=True produced distinct outputs."
        ),
    }


def run_tweaked_inference_on_split(
    checkpoint_path: Path,
    images_dir: Path,
    labels_dir: Path,
    cfg: InferenceTweakConfig,
    *,
    device: int | str = 0,
    half: bool = True,
    conf_infer: float = 0.01,
    max_det: int = 300,
    limit: int | None = None,
    show_progress: bool = True,
) -> list[ImageEvalRecord]:
    """Evaluate one `InferenceTweakConfig` across an entire dataset split."""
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

    fp16_kwargs = _get_fp16_kwargs(half=half, device=device)
    records: list[ImageEvalRecord] = []

    desc = f"Tweak [{cfg.name}]"
    for img_path in tqdm(image_files, desc=desc, unit="img", disable=not show_progress):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        gt_boxes, gt_classes = load_gt_boxes_px(labels_dir / f"{img_path.stem}.txt", width=w, height=h)

        xyxy, scores, clss, infer_ms, total_ms = predict_image_with_config(
            model=model,
            img_bgr=img_bgr,
            cfg=cfg,
            device=device,
            half=half,
            conf_infer=conf_infer,
            max_det=max_det,
            fp16_kwargs=fp16_kwargs,
        )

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
                pred_classes=clss,
                infer_ms=infer_ms,
                total_ms=total_ms,
            )
        )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return records
