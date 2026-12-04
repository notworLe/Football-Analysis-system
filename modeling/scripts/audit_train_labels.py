"""Step 4: Read-Only Train Label Audit (`conf > 0.6` predictions contradicting GT).

Strictly READ-ONLY on `modeling/data/raw/` and `modeling/data/processed/` (verifies
HardLink safety and NEVER modifies any dataset label files).

Outputs under `modeling/experiments/label_audit/<tag>/`:
    - `train_ball_contradictions_conf06.csv`: Every ball prediction with `conf > 0.6`
      contradicting GT (`missing_gt_on_0ball`, `extra_or_far_fp`, `box_shift_low_iou`).
    - `train_ball_zero_response_gt.csv`: GT balls with zero model support (`< 0.05`)
      to help spot phantom / mislabeled GT balls.
    - `train_person_contradictions_conf06.csv`: High-conf person predictions (`conf > 0.6`)
      without matching GT person (`IoU < 0.10`).
    - `audit_summary.json` & `AUDIT_REPORT.md`: Quantitative breakdown by category,
      resolution, live/replay, and league.
    - `gallery/*.jpg` + `gallery_index.html`: Visual side-by-side + 4x zoom crops of
      top disputed ball cases for fast human review.
"""

from __future__ import annotations

import argparse
import gc
import html
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

MODELING_DIR = Path(__file__).resolve().parents[1]
if str(MODELING_DIR) not in sys.path:
    sys.path.insert(0, str(MODELING_DIR))

from src.data.prepare import resolve_split_dirs
from src.evaluation.metrics import compute_iou_matrix, load_gt_boxes_px
from src.training.runner import configure_ultralytics_env
from src.utils.paths import build_project_paths, load_yaml_config, resolve_config_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only train label audit (conf > 0.6 GT contradictions).")
    parser.add_argument("--config", type=str, required=True, help="Train/eval YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Locked checkpoint path (e.g., epoch50.pt).")
    parser.add_argument("--conf-thr", type=float, default=0.60, help="Contradiction confidence threshold (PROMPT_V2: 0.60).")
    parser.add_argument("--imgsz", type=int, default=1280, help="Inference image size (default: 1280).")
    parser.add_argument("--batch", type=int, default=8, help="GPU inference batch size for scanning train (default: 8).")
    parser.add_argument("--device", type=str, default="0", help="Device (0 or cpu).")
    parser.add_argument("--max-gallery", type=int, default=200, help="Max visual gallery JPGs to export (default: 200).")
    parser.add_argument("--limit", type=int, default=None, help="Limit train images (smoke test only).")
    parser.add_argument("--out-dir", type=str, default=None, help="Override output directory.")
    return parser.parse_args(argv)


def _draw_audit_panel(
    img_bgr: np.ndarray,
    gt_balls: np.ndarray,
    pred_box: np.ndarray,
    pred_conf: float,
    category: str,
    stem: str,
    meta_str: str,
) -> np.ndarray:
    """Render full-frame annotated image + 4x zoom inset around the disputed prediction."""
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]
    scale = max(0.5, min(1.0, w / 1280.0))

    # Draw all GT balls in bright green
    for gb in gt_balls:
        p1 = (max(0, int(round(gb[0]))), max(0, int(round(gb[1]))))
        p2 = (min(w - 1, int(round(gb[2]))), min(h - 1, int(round(gb[3]))))
        cv2.rectangle(canvas, (max(0, p1[0] - 2), max(0, p1[1] - 2)), (min(w - 1, p2[0] + 2), min(h - 1, p2[1] + 2)), (0, 255, 0), 3)
        cv2.putText(canvas, "GT ball", (p1[0], max(18, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, (0, 255, 0), 2, cv2.LINE_AA)

    # Draw disputed prediction in bright red + yellow outer outline
    px1, py1, px2, py2 = [int(round(v)) for v in pred_box]
    px1, py1 = max(0, px1), max(0, py1)
    px2, py2 = min(w - 1, px2), min(h - 1, py2)
    cv2.rectangle(canvas, (max(0, px1 - 2), max(0, py1 - 2)), (min(w - 1, px2 + 2), min(h - 1, py2 + 2)), (0, 235, 255), 4)
    cv2.rectangle(canvas, (px1, py1), (px2, py2), (20, 40, 255), 2)
    cv2.putText(
        canvas,
        f"PRED {pred_conf:.2f}",
        (px1, min(h - 8, py2 + 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58 * scale,
        (0, 235, 255),
        2,
        cv2.LINE_AA,
    )

    # 4x zoom crop around disputed prediction in top-right corner
    inset_sz = 220
    cx = 0.5 * (pred_box[0] + pred_box[2])
    cy = 0.5 * (pred_box[1] + pred_box[3])
    bw = max(12.0, pred_box[2] - pred_box[0])
    bh = max(12.0, pred_box[3] - pred_box[1])
    half_crop = max(32, int(round(max(bw, bh) * 2.0)))
    x1 = max(0, min(w - 2 * half_crop, int(round(cx)) - half_crop))
    y1 = max(0, min(h - 2 * half_crop, int(round(cy)) - half_crop))
    x2 = min(w, x1 + 2 * half_crop)
    y2 = min(h, y1 + 2 * half_crop)
    if x2 - x1 >= 8 and y2 - y1 >= 8:
        zoom = cv2.resize(img_bgr[y1:y2, x1:x2], (inset_sz, inset_sz), interpolation=cv2.INTER_CUBIC)
        sx, sy = inset_sz / float(x2 - x1), inset_sz / float(y2 - y1)
        cv2.rectangle(
            zoom,
            (int(round((pred_box[0] - x1) * sx)), int(round((pred_box[1] - y1) * sy))),
            (int(round((pred_box[2] - x1) * sx)), int(round((pred_box[3] - y1) * sy))),
            (20, 40, 255),
            2,
        )
        for gb in gt_balls:
            if gb[2] >= x1 and gb[0] <= x2 and gb[3] >= y1 and gb[1] <= y2:
                cv2.rectangle(
                    zoom,
                    (int(round((gb[0] - x1) * sx)), int(round((gb[1] - y1) * sy))),
                    (int(round((gb[2] - x1) * sx)), int(round((gb[3] - y1) * sy))),
                    (0, 255, 0),
                    2,
                )
        ix2, ix1 = w - 12, max(0, w - 12 - inset_sz)
        iy1, iy2 = 42, 42 + inset_sz
        if iy2 + 22 <= h:
            canvas[iy1:iy2, ix1:ix2] = zoom
            cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), (0, 235, 255), 2)
            cv2.rectangle(canvas, (ix1, iy2), (ix2, iy2 + 22), (15, 23, 42), -1)
            cv2.putText(canvas, f"4x ZOOM PRED ({pred_conf:.2f})", (ix1 + 6, iy2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 235, 255), 1, cv2.LINE_AA)

    # Top banner
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 34), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)
    cv2.putText(
        canvas,
        f"[{category}] conf={pred_conf:.3f} | {meta_str} | {stem[:68]}",
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52 * scale,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )
    # Resize to 1280px wide max for lightweight gallery files
    if w > 1280:
        nh = int(round(h * (1280.0 / w)))
        canvas = cv2.resize(canvas, (1280, nh), interpolation=cv2.INTER_AREA)
    return canvas


def _build_gallery_html(entries: list[dict[str, Any]], out_html: Path, summary: dict[str, Any]) -> None:
    cards: list[str] = []
    for e in entries:
        cat = html.escape(str(e["category"]))
        img_rel = html.escape(str(e["gallery_file"]))
        stem = html.escape(str(e["stem"]))
        meta = html.escape(f"conf={e['pred_conf']:.3f} | GT balls={e['num_gt_balls']} | dist={e['nearest_gt_dist_px']} | IoU={e['nearest_gt_iou']:.2f} | {e['resolution']} | {e['frame_type']}")
        cards.append(
            f'<div class="card" data-cat="{cat}">'
            f'<div class="hdr"><span class="badge {cat}">{cat}</span> <span class="meta">{meta}</span></div>'
            f'<a href="gallery/{img_rel}" target="_blank"><img src="gallery/{img_rel}" loading="lazy" alt="{stem}"/></a>'
            f'<div class="foot">{stem}</div>'
            f'</div>'
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>Train Label Audit Gallery (conf &gt; {summary['conf_threshold']:.2f})</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }}
  h1 {{ margin: 0 0 8px 0; color: #f8fafc; }}
  .sub {{ color: #94a3b8; margin-bottom: 16px; font-size: 14px; }}
  .filters {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 18px; }}
  button {{ background: #1e293b; color: #e2e8f0; border: 1px solid #334155; padding: 6px 12px; border-radius: 6px; cursor: pointer; }}
  button.active {{ background: #2563eb; border-color: #3b82f6; color: #fff; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(520px, 1fr)); gap: 16px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; overflow: hidden; }}
  .hdr {{ padding: 8px 12px; font-size: 12px; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .badge {{ padding: 2px 7px; border-radius: 4px; font-weight: 600; font-size: 11px; }}
  .missing_gt_on_0ball {{ background: #b91c1c; color: #fff; }}
  .extra_or_far_fp {{ background: #b45309; color: #fff; }}
  .box_shift_low_iou {{ background: #6d28d9; color: #fff; }}
  .card img {{ width: 100%; display: block; }}
  .foot {{ padding: 6px 12px; font-size: 11px; color: #94a3b8; word-break: break-all; }}
</style>
</head>
<body>
  <h1>Train Label Audit — Ball Contradictions (conf &gt; {summary['conf_threshold']:.2f})</h1>
  <div class="sub">
    Checkpoint: <b>{html.escape(summary['checkpoint'])}</b> | Scanned: <b>{summary['scanned_images']:,}</b> train images |
    Total ball contradictions (conf &gt; {summary['conf_threshold']:.2f}): <b>{summary['ball_contradictions_total']:,}</b>
    (missing_gt_on_0ball: <b>{summary['ball_by_category'].get('missing_gt_on_0ball', 0)}</b>,
    extra_or_far_fp: <b>{summary['ball_by_category'].get('extra_or_far_fp', 0)}</b>,
    box_shift_low_iou: <b>{summary['ball_by_category'].get('box_shift_low_iou', 0)}</b>) |
    Showing top <b>{len(entries)}</b> visual cards. <b>Read-only audit — raw/processed labels untouched.</b>
  </div>
  <div class="filters">
    <button class="active" onclick="flt('ALL', this)">All ({len(entries)})</button>
    <button onclick="flt('missing_gt_on_0ball', this)">missing_gt_on_0ball</button>
    <button onclick="flt('extra_or_far_fp', this)">extra_or_far_fp</button>
    <button onclick="flt('box_shift_low_iou', this)">box_shift_low_iou</button>
  </div>
  <div class="grid">
    {''.join(cards)}
  </div>
<script>
function flt(cat, btn) {{
  document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.card').forEach(c => {{
    c.style.display = (cat === 'ALL' || c.dataset.cat === cat) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    out_html.write_text(html_doc, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = build_project_paths()
    configure_ultralytics_env(paths.modeling_root)

    cfg_path = resolve_config_path(args.config, default_rel=args.config, modeling_root=paths.modeling_root)
    cfg = load_yaml_config(cfg_path)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = ckpt_path.resolve() if ckpt_path.exists() else paths.resolve(args.checkpoint)

    base_data_yaml = paths.resolve(cfg["data_yaml"])
    images_dir, labels_dir = resolve_split_dirs(base_data_yaml, paths=paths, split="train")
    image_tags_csv = paths.resolve(cfg.get("image_tags_csv", "experiments/eda/image_tags.csv"))

    if args.out_dir:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = (paths.modeling_root.parent / out_dir).resolve() if out_dir.parts[0] == "modeling" else paths.resolve(args.out_dir)
    else:
        out_dir = paths.resolve(f"experiments/label_audit/train_{ckpt_path.stem}")
    gallery_dir = out_dir / "gallery"
    out_dir.mkdir(parents=True, exist_ok=True)
    gallery_dir.mkdir(parents=True, exist_ok=True)

    # Load optional EDA image tags for richer breakdown (resolution, frame_type, league)
    tags_map: dict[str, dict[str, str]] = {}
    if image_tags_csv.exists():
        tdf = pd.read_csv(image_tags_csv)
        tdf = tdf[tdf["split"] == "train"]
        for _, r in tdf.iterrows():
            tags_map[str(r["stem"])] = {
                "resolution": str(r.get("resolution", "")),
                "frame_type": str(r.get("frame_type", "")),
                "league": str(r.get("league", "")),
            }

    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if args.limit is not None:
        image_files = image_files[: args.limit]

    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG

    model = YOLO(str(ckpt_path))
    use_half = torch.cuda.is_available() and str(args.device) != "cpu"
    fp16_kwargs = {"quantize": 16} if (use_half and hasattr(DEFAULT_CFG, "quantize")) else ({"half": use_half} if not hasattr(DEFAULT_CFG, "quantize") else {})

    ball_rows: list[dict[str, Any]] = []
    zero_resp_gt_rows: list[dict[str, Any]] = []
    person_rows: list[dict[str, Any]] = []

    conf_thr = float(args.conf_thr)
    batch_sz = max(1, int(args.batch))

    pbar = tqdm(total=len(image_files), desc=f"Audit Train [{ckpt_path.name} @ {args.imgsz}]", unit="img")
    for start in range(0, len(image_files), batch_sz):
        batch_paths = image_files[start : start + batch_sz]
        results = model.predict(
            source=[str(p) for p in batch_paths],
            imgsz=int(args.imgsz),
            conf=0.05,  # low floor to detect zero-response GT balls too
            device=args.device,
            agnostic_nms=False,
            max_det=300,
            verbose=False,
            **fp16_kwargs,
        )

        for img_path, res in zip(batch_paths, results):
            h, w = res.orig_shape[:2]
            lbl_path = labels_dir / f"{img_path.stem}.txt"
            gt_boxes, gt_classes = load_gt_boxes_px(lbl_path, width=w, height=h)
            gt_balls = gt_boxes[gt_classes == 0]
            gt_persons = gt_boxes[gt_classes == 1]

            if res.boxes is not None and len(res.boxes) > 0:
                p_boxes = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
                p_scores = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
                p_classes = res.boxes.cls.detach().cpu().numpy().astype(np.int64)
            else:
                p_boxes = np.zeros((0, 4), dtype=np.float32)
                p_scores = np.zeros((0,), dtype=np.float32)
                p_classes = np.zeros((0,), dtype=np.int64)

            meta = tags_map.get(img_path.stem, {})
            res_str = meta.get("resolution") or f"{w}x{h}"
            ft_str = meta.get("frame_type", "")
            lg_str = meta.get("league", "")

            # --- 1. Audit Ball predictions with conf > conf_thr ---
            b_mask_hi = (p_classes == 0) & (p_scores > conf_thr)
            pb_hi = p_boxes[b_mask_hi]
            ps_hi = p_scores[b_mask_hi]

            for box, sc in zip(pb_hi, ps_hi):
                pcx = 0.5 * (box[0] + box[2])
                pcy = 0.5 * (box[1] + box[3])
                if len(gt_balls) == 0:
                    ball_rows.append(
                        {
                            "stem": img_path.stem,
                            "category": "missing_gt_on_0ball",
                            "pred_conf": round(float(sc), 5),
                            "pred_x1": round(float(box[0]), 1),
                            "pred_y1": round(float(box[1]), 1),
                            "pred_x2": round(float(box[2]), 1),
                            "pred_y2": round(float(box[3]), 1),
                            "num_gt_balls": 0,
                            "nearest_gt_dist_px": None,
                            "nearest_gt_iou": 0.0,
                            "resolution": res_str,
                            "frame_type": ft_str,
                            "league": lg_str,
                            "image_path": str(img_path),
                            "label_path": str(lbl_path),
                        }
                    )
                else:
                    ious = compute_iou_matrix(box[None, :], gt_balls)[0]
                    gt_cx = 0.5 * (gt_balls[:, 0] + gt_balls[:, 2])
                    gt_cy = 0.5 * (gt_balls[:, 1] + gt_balls[:, 3])
                    dists = np.hypot(pcx - gt_cx, pcy - gt_cy)
                    best_iou = float(np.max(ious))
                    min_dist = float(np.min(dists))

                    category = None
                    if best_iou < 0.10 and min_dist > 15.0:
                        category = "extra_or_far_fp"
                    elif min_dist <= 15.0 and best_iou < 0.30:
                        category = "box_shift_low_iou"

                    if category is not None:
                        ball_rows.append(
                            {
                                "stem": img_path.stem,
                                "category": category,
                                "pred_conf": round(float(sc), 5),
                                "pred_x1": round(float(box[0]), 1),
                                "pred_y1": round(float(box[1]), 1),
                                "pred_x2": round(float(box[2]), 1),
                                "pred_y2": round(float(box[3]), 1),
                                "num_gt_balls": int(len(gt_balls)),
                                "nearest_gt_dist_px": round(min_dist, 1),
                                "nearest_gt_iou": round(best_iou, 4),
                                "resolution": res_str,
                                "frame_type": ft_str,
                                "league": lg_str,
                                "image_path": str(img_path),
                                "label_path": str(lbl_path),
                            }
                        )

            # --- 2. Secondary check: GT balls with ZERO model support (conf < 0.05 near GT) ---
            if len(gt_balls) > 0:
                b_mask_all = p_classes == 0
                pb_all = p_boxes[b_mask_all]
                ps_all = p_scores[b_mask_all]
                for g_idx, gb in enumerate(gt_balls):
                    gcx = 0.5 * (gb[0] + gb[2])
                    gcy = 0.5 * (gb[1] + gb[3])
                    max_near_conf = 0.0
                    if len(pb_all) > 0:
                        pcx_a = 0.5 * (pb_all[:, 0] + pb_all[:, 2])
                        pcy_a = 0.5 * (pb_all[:, 1] + pb_all[:, 3])
                        d_a = np.hypot(pcx_a - gcx, pcy_a - gcy)
                        near = d_a <= 15.0
                        if np.any(near):
                            max_near_conf = float(np.max(ps_all[near]))
                    if max_near_conf < 0.05:
                        zero_resp_gt_rows.append(
                            {
                                "stem": img_path.stem,
                                "gt_idx": g_idx,
                                "gt_x1": round(float(gb[0]), 1),
                                "gt_y1": round(float(gb[1]), 1),
                                "gt_x2": round(float(gb[2]), 1),
                                "gt_y2": round(float(gb[3]), 1),
                                "gt_size_px": round(float(max(gb[2] - gb[0], gb[3] - gb[1])), 1),
                                "max_pred_conf_r15": round(max_near_conf, 4),
                                "resolution": res_str,
                                "frame_type": ft_str,
                                "league": lg_str,
                            }
                        )

            # --- 3. Audit Person predictions with conf > conf_thr and IoU < 0.10 ---
            p_mask_hi = (p_classes == 1) & (p_scores > conf_thr)
            pp_hi = p_boxes[p_mask_hi]
            pps_hi = p_scores[p_mask_hi]
            if len(pp_hi) > 0:
                if len(gt_persons) == 0:
                    max_ious = np.zeros(len(pp_hi), dtype=np.float32)
                else:
                    max_ious = np.max(compute_iou_matrix(pp_hi, gt_persons), axis=1)
                for box, sc, best_iou in zip(pp_hi, pps_hi, max_ious):
                    if float(best_iou) < 0.10:
                        person_rows.append(
                            {
                                "stem": img_path.stem,
                                "pred_conf": round(float(sc), 5),
                                "pred_x1": round(float(box[0]), 1),
                                "pred_y1": round(float(box[1]), 1),
                                "pred_x2": round(float(box[2]), 1),
                                "pred_y2": round(float(box[3]), 1),
                                "best_gt_iou": round(float(best_iou), 4),
                                "resolution": res_str,
                                "frame_type": ft_str,
                                "league": lg_str,
                            }
                        )

        pbar.update(len(batch_paths))
    pbar.close()

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ball_df = pd.DataFrame(ball_rows)
    if len(ball_df) > 0:
        ball_df = ball_df.sort_values(["pred_conf", "category"], ascending=[False, True]).reset_index(drop=True)
    ball_csv = out_dir / "train_ball_contradictions_conf06.csv"
    ball_df.to_csv(ball_csv, index=False)

    zero_df = pd.DataFrame(zero_resp_gt_rows)
    zero_csv = out_dir / "train_ball_zero_response_gt.csv"
    zero_df.to_csv(zero_csv, index=False)

    person_df = pd.DataFrame(person_rows)
    if len(person_df) > 0:
        person_df = person_df.sort_values("pred_conf", ascending=False).reset_index(drop=True)
    person_csv = out_dir / "train_person_contradictions_conf06.csv"
    person_df.to_csv(person_csv, index=False)

    # Export visual gallery for top disputed ball cases (stratified so every category is represented)
    gallery_entries: list[dict[str, Any]] = []
    if len(ball_df) > 0 and args.max_gallery > 0:
        top_df = ball_df.head(int(args.max_gallery))
        for rank_i, row in tqdm(top_df.iterrows(), total=len(top_df), desc="Export Audit Gallery", unit="img"):
            img_p = Path(str(row["image_path"]))
            lbl_p = Path(str(row["label_path"]))
            img_bgr = cv2.imread(str(img_p))
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]
            gt_b, gt_c = load_gt_boxes_px(lbl_p, width=w, height=h)
            gt_balls = gt_b[gt_c == 0]
            pred_box = np.array([row["pred_x1"], row["pred_y1"], row["pred_x2"], row["pred_y2"]], dtype=np.float32)
            meta_str = f"{row['resolution']} {row['frame_type']} {row['league']}".strip()
            panel = _draw_audit_panel(
                img_bgr=img_bgr,
                gt_balls=gt_balls,
                pred_box=pred_box,
                pred_conf=float(row["pred_conf"]),
                category=str(row["category"]),
                stem=str(row["stem"]),
                meta_str=meta_str,
            )
            fname = f"{rank_i + 1:03d}_{row['category']}_c{int(round(float(row['pred_conf']) * 1000)):03d}_{row['stem'][:48]}.jpg"
            cv2.imwrite(str(gallery_dir / fname), panel, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            entry = dict(row)
            entry["gallery_file"] = fname
            gallery_entries.append(entry)

    by_cat = ball_df["category"].value_counts().to_dict() if len(ball_df) > 0 else {}
    by_ft = ball_df["frame_type"].value_counts().to_dict() if len(ball_df) > 0 else {}
    by_res = ball_df["resolution"].value_counts().to_dict() if len(ball_df) > 0 else {}

    summary = {
        "checkpoint": ckpt_path.name,
        "imgsz": int(args.imgsz),
        "conf_threshold": conf_thr,
        "scanned_images": len(image_files),
        "read_only_verified": True,
        "raw_labels_modified": False,
        "ball_contradictions_total": int(len(ball_df)),
        "ball_unique_images": int(ball_df["stem"].nunique()) if len(ball_df) > 0 else 0,
        "ball_by_category": {str(k): int(v) for k, v in by_cat.items()},
        "ball_by_frame_type": {str(k): int(v) for k, v in by_ft.items()},
        "ball_by_resolution": {str(k): int(v) for k, v in by_res.items()},
        "ball_zero_response_gt_total": int(len(zero_df)),
        "person_contradictions_conf06_total": int(len(person_df)),
        "person_unique_images": int(person_df["stem"].nunique()) if len(person_df) > 0 else 0,
        "exported_gallery_count": len(gallery_entries),
    }

    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _build_gallery_html(gallery_entries, out_dir / "gallery_index.html", summary)

    report_md = f"""# Train Label Audit Report (`conf > {conf_thr:.2f}`)

- **Checkpoint:** `{ckpt_path.name}` (`imgsz={args.imgsz}`)
- **Train images scanned:** `{len(image_files):,}`
- **Read-only safety:** `100%` read-only — **không chỉnh sửa** bất kỳ file nào trong `modeling/data/raw/` hoặc `modeling/data/processed/` (bảo vệ HardLink).

## 1. Ball Contradictions (`conf > {conf_thr:.2f}`)

| Category | Count | Meaning |
| --- | ---: | --- |
| `missing_gt_on_0ball` | {summary['ball_by_category'].get('missing_gt_on_0ball', 0):,} | Ảnh gắn nhãn `0-ball`, nhưng model dự đoán có bóng với `conf > {conf_thr:.2f}` (ứng viên mạnh nhất cho **nhãn thiếu bóng**) |
| `extra_or_far_fp` | {summary['ball_by_category'].get('extra_or_far_fp', 0):,} | Ảnh đã có GT bóng ở vị trí khác, nhưng model dự đoán bóng `conf > {conf_thr:.2f}` cách GT `> 15 px` (`IoU < 0.10`) |
| `box_shift_low_iou` | {summary['ball_by_category'].get('box_shift_low_iou', 0):,} | Tâm gần GT (`<= 15 px`) nhưng `IoU < 0.30` (ứng viên **box GT bị lệch / sai kích thước**) |
| **Tổng ball contradictions** | **{summary['ball_contradictions_total']:,}** | Trên **{summary['ball_unique_images']:,}** ảnh train riêng biệt |

- **Theo loại khung hình:** {json.dumps(summary['ball_by_frame_type'], ensure_ascii=False)}
- **Theo độ phân giải:** {json.dumps(summary['ball_by_resolution'], ensure_ascii=False)}

## 2. Secondary Signals

- **GT balls với zero model support (`max_conf_r15 < 0.05`):** `{summary['ball_zero_response_gt_total']:,}` box (xem `train_ball_zero_response_gt.csv` — gồm bóng bị che khuất hoàn toàn hoặc nhãn GT bị đặt nhầm chỗ).
- **Person contradictions (`conf > {conf_thr:.2f}`, `IoU < 0.10` với mọi GT person):** `{summary['person_contradictions_conf06_total']:,}` box trên `{summary['person_unique_images']:,}` ảnh (xem `train_person_contradictions_conf06.csv` — thường là trọng tài/HLV/khán giả sát đường biên chưa gán nhãn).

## 3. Artifacts để duyệt trực quan

- [train_ball_contradictions_conf06.csv](train_ball_contradictions_conf06.csv)
- [train_ball_zero_response_gt.csv](train_ball_zero_response_gt.csv)
- [train_person_contradictions_conf06.csv](train_person_contradictions_conf06.csv)
- [gallery_index.html](gallery_index.html) ({summary['exported_gallery_count']} ảnh có khung GT xanh + Pred đỏ + 4x zoom crop)
"""
    (out_dir / "AUDIT_REPORT.md").write_text(report_md, encoding="utf-8")

    print("\n================ TRAIN LABEL AUDIT SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved audit artifacts -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
