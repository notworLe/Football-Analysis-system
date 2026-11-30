"""CLI entrypoint for Ball-Priority Evaluation, Checkpoint Ranking & Slice Error Analysis.

Supports:
    1. Evaluating Baseline E0 (COCO pretrained with explicit remap 32->0, 0->1):
       python modeling/scripts/evaluate.py --config configs/eval_e0_baseline.yaml
    2. Evaluating one specific checkpoint:
       python modeling/scripts/evaluate.py --config configs/train_e1_yolo26n_640.yaml --checkpoint experiments/runs/e1_yolo26n_640/weights/best_ball.pt
    3. Comparing ALL candidate checkpoints in a run (`best.pt`, `best_ball.pt`, `last.pt`, `epoch*.pt`):
       python modeling/scripts/evaluate.py --config configs/train_e1_yolo26n_640.yaml --compare-run e1_yolo26n_640
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

MODELING_DIR = Path(__file__).resolve().parents[1]
if str(MODELING_DIR) not in sys.path:
    sys.path.insert(0, str(MODELING_DIR))

from src.data.prepare import resolve_split_dirs
from src.evaluation.error_analysis import export_ball_error_gallery, run_slice_error_analysis
from src.evaluation.metrics import run_inference_on_split, summarize_evaluation
from src.training.runner import configure_ultralytics_env
from src.utils.paths import build_project_paths, load_yaml_config, resolve_config_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO26 checkpoints with ball-priority metrics & slice error analysis.",
    )
    parser.add_argument("--config", type=str, required=True, help="Eval or train YAML config.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Specific checkpoint (.pt) to evaluate.")
    parser.add_argument("--compare-run", type=str, default=None, help="Run name under experiments/runs/ to rank all candidate weights.")
    parser.add_argument("--split", choices=["valid", "test"], default="valid", help="Dataset split (default: valid).")
    parser.add_argument(
        "--confirm-final-test-once",
        action="store_true",
        help="Required safety flag to prevent accidental Test Set Leakage.",
    )
    parser.add_argument("--imgsz", type=int, default=None, help="Override inference imgsz.")
    parser.add_argument("--device", type=str, default=None, help="Override device (e.g. 0 or cpu).")
    parser.add_argument("--limit", type=int, default=None, help="Limit images (smoke test only).")
    parser.add_argument("--skip-gallery", action="store_true", help="Skip exporting Error Gallery JPGs.")
    parser.add_argument("--root", type=str, default=None, help="Override MODELING_ROOT.")
    parser.add_argument("--data-root", type=str, default=None, help="Override DATA_ROOT.")
    return parser.parse_args(argv)


def rank_checkpoint_row(summary: dict[str, Any], ckpt_name: str) -> dict[str, Any]:
    """Flatten evaluation summary into a comparable ranking row (ball-first priority per TASK.md)."""
    b_iou = summary["ball_iou"]
    p_iou = summary["person_iou"]
    b_op = summary["best_ball_operating_point"]
    lat = summary["latency_ms"]

    # Priority: #1 Center-Recall r=5px + Ball AP@0.5 (penalizing high 0-ball FP) -> #2 Ball AP50-95 -> #3 Person AP50
    rank_score = (
        0.40 * b_op.get("recall", 0.0)
        + 0.35 * b_iou["ap50"]
        + 0.15 * b_iou["ap50_95"]
        + 0.10 * b_op.get("precision", 0.0)
        - 0.15 * b_op.get("fp_per_zero_ball_img", 0.0)
    )
    return {
        "checkpoint": ckpt_name,
        "ball_rank_score": round(rank_score, 5),
        "ball_center_r5_recall": b_op.get("recall", 0.0),
        "ball_center_r5_precision": b_op.get("precision", 0.0),
        "ball_center_r5_f1": b_op.get("f1", 0.0),
        "best_conf_ball": b_op.get("conf_ball", 0.25),
        "ball_fp_per_0ball_img": b_op.get("fp_per_zero_ball_img", 0.0),
        "ball_ap50": b_iou["ap50"],
        "ball_ap11": b_iou["ap11"],
        "ball_ap50_95": b_iou["ap50_95"],
        "person_ap50": p_iou["ap50"],
        "person_ap11": p_iou["ap11"],
        "person_ap50_95": p_iou["ap50_95"],
        "overall_mAP50": summary["overall_mAP50"],
        "overall_mAP50_95": summary["overall_mAP50_95"],
        "infer_ms": lat["mean_infer_ms"],
        "total_ms": lat["mean_total_ms"],
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.split == "test" and not args.confirm_final_test_once:
        raise RuntimeError(
            "BLOCKED (No Test Set Leakage): `--split test` requires explicit `--confirm-final-test-once` flag "
            "and must only be executed ONCE after Validation model selection is finalized."
        )

    paths = build_project_paths(cli_root=args.root, cli_data_root=args.data_root)
    configure_ultralytics_env(paths.modeling_root)

    cfg_path = resolve_config_path(args.config, default_rel=args.config, modeling_root=paths.modeling_root)
    cfg = load_yaml_config(cfg_path)
    eval_cfg = dict(cfg.get("eval", {}))

    imgsz = int(args.imgsz if args.imgsz is not None else eval_cfg.get("imgsz", cfg.get("train", {}).get("imgsz", 640)))
    device: Any = args.device if args.device is not None else eval_cfg.get("device", 0)
    half = bool(eval_cfg.get("half", True))
    conf_infer = float(eval_cfg.get("conf_infer", 0.01))
    agnostic_nms = bool(eval_cfg.get("agnostic_nms", False))
    max_det = int(eval_cfg.get("max_det", 300))
    coco_remap = cfg.get("coco_remap")

    base_data_yaml = paths.resolve(cfg["data_yaml"])
    images_dir, labels_dir = resolve_split_dirs(base_data_yaml, paths=paths, split=args.split)
    image_tags_csv = paths.resolve(cfg.get("image_tags_csv", "experiments/eda/image_tags.csv"))

    run_name = args.compare_run or str(cfg["run_name"])
    out_subdir = "test_eval" if args.split == "test" else "val_eval"
    eval_out_dir = paths.resolve(f"experiments/runs/{run_name}/{out_subdir}")
    eval_out_dir.mkdir(parents=True, exist_ok=True)

    # Collect candidate checkpoints to evaluate
    candidates: list[Path] = []
    if args.compare_run:
        weights_dir = paths.resolve(f"experiments/runs/{args.compare_run}/weights")
        if not weights_dir.exists():
            raise FileNotFoundError(f"Weights directory not found: {weights_dir}")
        for fixed_name in ("best_ball.pt", "best.pt", "last.pt"):
            p = weights_dir / fixed_name
            if p.exists():
                candidates.append(p)
        for ep_pt in sorted(weights_dir.glob("epoch*.pt")):
            if ep_pt not in candidates:
                candidates.append(ep_pt)
        if not candidates:
            raise FileNotFoundError(f"No .pt checkpoints found under {weights_dir}")
    else:
        ckpt_spec = args.checkpoint or cfg.get("checkpoint")
        if not ckpt_spec:
            ckpt_spec = f"experiments/runs/{run_name}/weights/best_ball.pt"
        candidates = [paths.resolve(ckpt_spec)]

    print(f"[Eval] Run={run_name} | Split={args.split} | imgsz={imgsz} | Candidates={len(candidates)}")

    ranking_rows: list[dict[str, Any]] = []
    best_winner: tuple[float, Path, dict[str, Any], list[Any]] | None = None

    outer_bar = tqdm(candidates, desc="Compare Checkpoints", unit="ckpt", disable=len(candidates) <= 1)
    for ckpt_path in outer_bar:
        records = run_inference_on_split(
            checkpoint_path=ckpt_path,
            images_dir=images_dir,
            labels_dir=labels_dir,
            imgsz=imgsz,
            device=device,
            half=half,
            conf_infer=conf_infer,
            agnostic_nms=agnostic_nms,
            max_det=max_det,
            coco_remap=coco_remap,
            limit=args.limit,
            show_progress=True,
        )
        summary = summarize_evaluation(records=records, eval_cfg=eval_cfg)
        summary["checkpoint"] = ckpt_path.name
        summary["run_name"] = run_name
        summary["split"] = args.split
        summary["imgsz"] = imgsz
        summary["coco_remap"] = coco_remap

        row = rank_checkpoint_row(summary, ckpt_path.name)
        ranking_rows.append(row)

        if best_winner is None or row["ball_rank_score"] > best_winner[0]:
            best_winner = (row["ball_rank_score"], ckpt_path, summary, records)

    assert best_winner is not None
    _score, winner_ckpt, winner_summary, winner_records = best_winner

    # Save checkpoint ranking comparison table
    ranking_df = pd.DataFrame(ranking_rows).sort_values("ball_rank_score", ascending=False)
    ranking_df.to_csv(eval_out_dir / "checkpoint_comparison.csv", index=False)

    # Save full metrics & conf sweep for the winning checkpoint
    (eval_out_dir / "metrics_summary.json").write_text(
        json.dumps(winner_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    primary_r = float(eval_cfg.get("ball_center_radii_px", [5.0])[0])
    sweep_df = pd.DataFrame(winner_summary["ball_center_sweeps"][f"r{int(primary_r)}px"])
    sweep_df.to_csv(eval_out_dir / "ball_conf_sweep.csv", index=False)

    # Run 5-axis Slice Error Analysis on winning checkpoint
    best_conf_ball = float(winner_summary["recommended_conf_ball"])
    slice_df = run_slice_error_analysis(
        records=winner_records,
        image_tags_csv=image_tags_csv,
        split=args.split,
        conf_ball=best_conf_ball,
        radius_px=primary_r,
        min_slice_n=int(eval_cfg.get("min_slice_n", 20)),
    )
    slice_df.to_csv(eval_out_dir / "slice_metrics.csv", index=False)

    gallery_counts = {"exported_fn": 0, "exported_fp": 0}
    if not args.skip_gallery:
        gallery_counts = export_ball_error_gallery(
            records=winner_records,
            gallery_dir=eval_out_dir / "error_gallery",
            conf_ball=best_conf_ball,
            radius_px=primary_r,
            top_k=int(eval_cfg.get("error_gallery_top_k", 20)),
        )

    b = winner_summary["ball_iou"]
    p = winner_summary["person_iou"]
    op = winner_summary["best_ball_operating_point"]
    lat = winner_summary["latency_ms"]

    print("\n================ BALL-PRIORITY EVALUATION SUMMARY ================")
    print(f"Selected Checkpoint  : {winner_ckpt.name} (out of {len(candidates)} candidate(s))")
    print(f"Split / imgsz / N    : {args.split} | {imgsz} | {winner_summary['num_images']:,} images")
    print(
        f"BALL   (class 0)     : AP@0.5={b['ap50']:.4f} | AP11={b['ap11']:.4f} | AP@0.5:0.95={b['ap50_95']:.4f} "
        f"| IoU P={b['precision']:.4f}, R={b['recall']:.4f} (@conf={best_conf_ball})"
    )
    print(
        f"BALL   Center r={int(primary_r)}px  : Recall={op['recall']:.4f} | Precision={op['precision']:.4f} | F1={op['f1']:.4f} "
        f"| 0-ball FP/img={op['fp_per_zero_ball_img']:.4f} ({op['pct_zero_ball_clean']:.1f}% clean)"
    )
    print(
        f"PERSON (class 1)     : AP@0.5={p['ap50']:.4f} | AP11={p['ap11']:.4f} | AP@0.5:0.95={p['ap50_95']:.4f} "
        f"| IoU P={p['precision']:.4f}, R={p['recall']:.4f} (@conf={winner_summary['recommended_conf_person']})"
    )
    print(f"OVERALL              : mAP@0.5={winner_summary['overall_mAP50']:.4f} | mAP@0.5:0.95={winner_summary['overall_mAP50_95']:.4f}")
    print(f"Latency (batch=1)    : infer={lat['mean_infer_ms']:.2f} ms | total={lat['mean_total_ms']:.2f} ms (p95={lat['p95_total_ms']:.2f} ms)")
    print(f"Error Gallery        : {gallery_counts['exported_fn']} FN, {gallery_counts['exported_fp']} FP -> {eval_out_dir / 'error_gallery'}")
    print(f"Saved outputs        : {eval_out_dir}")
    print("==================================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
