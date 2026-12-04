"""Step 1 & Step 2 CLI: Benchmark inference tweaks on Validation & optionally run Held-Out Test ONCE.

Step 1 (Validation only, 0% test leakage):
    python modeling/scripts/benchmark_inference_tweaks.py \
        --config modeling/configs/train_e2_yolo26n_1280.yaml \
        --checkpoint modeling/experiments/runs/e2_yolo26n_1280/weights/epoch50.pt

Step 2 (Held-Out Test ONCE with frozen Val config & frozen Val conf_ball*):
    python modeling/scripts/benchmark_inference_tweaks.py \
        --config modeling/configs/train_e2_yolo26n_1280.yaml \
        --checkpoint modeling/experiments/runs/e2_yolo26n_1280/weights/epoch50.pt \
        --split test --confirm-final-test-once \
        --only <winning_config_name> --frozen-conf-ball <val_conf_ball>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

MODELING_DIR = Path(__file__).resolve().parents[1]
if str(MODELING_DIR) not in sys.path:
    sys.path.insert(0, str(MODELING_DIR))

from src.data.prepare import resolve_split_dirs
from src.evaluation.error_analysis import export_ball_error_gallery, run_slice_error_analysis
from src.evaluation.inference_tweaks import (
    InferenceTweakConfig,
    build_default_step1_configs,
    check_ultralytics_native_tta_support,
    run_tweaked_inference_on_split,
)
from src.evaluation.metrics import (
    evaluate_class_iou_metrics,
    summarize_evaluation,
)
from src.training.runner import configure_ultralytics_env
from src.utils.paths import build_project_paths, load_yaml_config, resolve_config_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark inference tweaks on Val or run locked Test once.")
    parser.add_argument("--config", type=str, required=True, help="Train/eval YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Locked checkpoint path (e.g., epoch50.pt).")
    parser.add_argument("--split", choices=["valid", "test"], default="valid", help="Dataset split (default: valid).")
    parser.add_argument(
        "--confirm-final-test-once",
        action="store_true",
        help="Required safety flag for --split test to prevent Test Set Leakage.",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated subset of config names to run (e.g., imgsz_1408,sahi_1080p_ball_hybrid).",
    )
    parser.add_argument(
        "--frozen-conf-ball",
        type=float,
        default=None,
        help="Frozen conf_ball* chosen on Validation (REQUIRED when --split test).",
    )
    parser.add_argument("--out-dir", type=str, default=None, help="Override output directory.")
    parser.add_argument("--device", type=str, default="0", help="Inference device (default: 0).")
    parser.add_argument("--limit", type=int, default=None, help="Limit images for quick smoke test.")
    parser.add_argument("--export-gallery", action="store_true", help="Export FN/FP Error Gallery for each run.")
    parser.add_argument("--root", type=str, default=None, help="Override MODELING_ROOT.")
    parser.add_argument("--data-root", type=str, default=None, help="Override DATA_ROOT.")
    return parser.parse_args(argv)


def compute_ball_rank_score(summary: dict[str, Any]) -> float:
    b_iou = summary["ball_iou"]
    b_op = summary["best_ball_operating_point"]
    return round(
        0.40 * b_op.get("recall", 0.0)
        + 0.35 * b_iou["ap50"]
        + 0.15 * b_iou["ap50_95"]
        + 0.10 * b_op.get("precision", 0.0)
        - 0.15 * b_op.get("fp_per_zero_ball_img", 0.0),
        5,
    )


def apply_frozen_conf_to_summary(
    records: list[Any],
    summary: dict[str, Any],
    frozen_conf_ball: float,
    primary_r: float = 5.0,
) -> dict[str, Any]:
    """Lock summary operating point to Validation-selected conf_ball* (0% test leakage)."""
    r_key = f"r{int(primary_r)}px"
    sweep = summary["ball_center_sweeps"].get(r_key, [])
    matched_row = next((row for row in sweep if abs(float(row["conf_ball"]) - frozen_conf_ball) < 1e-6), None)
    if matched_row is not None:
        summary["best_ball_operating_point"] = matched_row
    summary["recommended_conf_ball"] = float(frozen_conf_ball)
    summary["frozen_from_validation"] = True
    summary["ball_iou"] = evaluate_class_iou_metrics(records, class_id=0, conf_thr=float(frozen_conf_ball))
    summary["overall_mAP50"] = round(
        (summary["ball_iou"]["ap50"] + summary["person_iou"]["ap50"]) / 2.0,
        5,
    )
    summary["overall_mAP50_95"] = round(
        (summary["ball_iou"]["ap50_95"] + summary["person_iou"]["ap50_95"]) / 2.0,
        5,
    )
    return summary


def extract_resolution_slices(slice_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    res_df = slice_df[slice_df["slice_axis"] == "resolution"]
    for _, r in res_df.iterrows():
        out[str(r["slice_value"])] = {
            "ball_ap50": float(r["ball_ap50"]),
            "ball_ap50_95": float(r["ball_ap50_95"]),
            "r5_recall": float(r["ball_center_r5_recall"]),
            "r5_precision": float(r["ball_center_r5_precision"]),
            "r5_f1": float(r["ball_center_r5_f1"]),
            "fp_per_img": float(r["ball_fp_per_img"]),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.split == "test":
        if not args.confirm_final_test_once:
            raise RuntimeError(
                "BLOCKED (No Test Set Leakage): `--split test` requires `--confirm-final-test-once`."
            )
        if args.frozen_conf_ball is None:
            raise RuntimeError(
                "BLOCKED (No Test Set Leakage): `--split test` requires `--frozen-conf-ball` selected on Validation."
            )

    paths = build_project_paths(cli_root=args.root, cli_data_root=args.data_root)
    configure_ultralytics_env(paths.modeling_root)

    cfg_path = resolve_config_path(args.config, default_rel=args.config, modeling_root=paths.modeling_root)
    cfg = load_yaml_config(cfg_path)
    eval_cfg = dict(cfg.get("eval", {}))
    run_name = str(cfg["run_name"])

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        if ckpt_path.exists():
            ckpt_path = ckpt_path.resolve()
        else:
            ckpt_path = paths.resolve(args.checkpoint)

    base_data_yaml = paths.resolve(cfg["data_yaml"])
    images_dir, labels_dir = resolve_split_dirs(base_data_yaml, paths=paths, split=args.split)
    image_tags_csv = paths.resolve(cfg.get("image_tags_csv", "experiments/eda/image_tags.csv"))

    if args.out_dir:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            if out_dir.parts and out_dir.parts[0] == "modeling":
                out_dir = (paths.modeling_root.parent / out_dir).resolve()
            else:
                out_dir = paths.resolve(args.out_dir)
    else:
        sub = "test_eval" if args.split == "test" else "val_inference_tweaks"
        out_dir = paths.resolve(f"experiments/runs/{run_name}/{sub}")
    out_dir.mkdir(parents=True, exist_ok=True)

    configs: list[InferenceTweakConfig] = build_default_step1_configs()
    if args.only:
        wanted = {item.strip() for item in args.only.split(",") if item.strip()}
        configs = [c for c in configs if c.name in wanted]
        missing = wanted - {c.name for c in configs}
        if missing:
            raise ValueError(f"Unknown config name(s) in --only: {sorted(missing)}")

    if args.split == "test" and len(configs) != 1:
        raise RuntimeError(f"BLOCKED: `--split test` must run exactly ONE locked config, got {len(configs)}.")

    # On Validation benchmark, explicitly check & document Ultralytics native `augment=True` on YOLO26n
    native_tta_check: dict[str, Any] | None = None
    if args.split == "valid":
        first_img = next(
            p for p in sorted(images_dir.iterdir())
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        native_tta_check = check_ultralytics_native_tta_support(
            checkpoint_path=ckpt_path,
            sample_image_path=first_img,
            imgsz=1280,
            device=args.device,
            half=bool(eval_cfg.get("half", True)),
        )
        (out_dir / "native_tta_check.json").write_text(
            json.dumps(native_tta_check, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[Native TTA Check] {native_tta_check['note']}")

    primary_r = float(eval_cfg.get("ball_center_radii_px", [5.0])[0])
    conf_infer = float(eval_cfg.get("conf_infer", 0.01))
    max_det = int(eval_cfg.get("max_det", 300))
    half = bool(eval_cfg.get("half", True))

    rows: list[dict[str, Any]] = []
    for tweak_cfg in configs:
        print(f"\n>>> Running [{tweak_cfg.name}] ({tweak_cfg.description})")
        records = run_tweaked_inference_on_split(
            checkpoint_path=ckpt_path,
            images_dir=images_dir,
            labels_dir=labels_dir,
            cfg=tweak_cfg,
            device=args.device,
            half=half,
            conf_infer=conf_infer,
            max_det=max_det,
            limit=args.limit,
            show_progress=True,
        )
        summary = summarize_evaluation(records=records, eval_cfg=eval_cfg)
        if args.frozen_conf_ball is not None:
            summary = apply_frozen_conf_to_summary(
                records=records,
                summary=summary,
                frozen_conf_ball=float(args.frozen_conf_ball),
                primary_r=primary_r,
            )

        summary["checkpoint"] = ckpt_path.name
        summary["run_name"] = run_name
        summary["split"] = args.split
        summary["imgsz"] = tweak_cfg.imgsz
        summary["inference_tweak"] = tweak_cfg.to_dict()
        summary["coco_remap"] = None

        best_conf_ball = float(summary["recommended_conf_ball"])
        slice_df = run_slice_error_analysis(
            records=records,
            image_tags_csv=image_tags_csv,
            split=args.split,
            conf_ball=best_conf_ball,
            radius_px=primary_r,
            min_slice_n=int(eval_cfg.get("min_slice_n", 20)),
        )
        res_slices = extract_resolution_slices(slice_df)
        s1080 = res_slices.get("1920x1080", {})
        s720 = res_slices.get("1280x720", {})

        rank_score = compute_ball_rank_score(summary)
        b_iou = summary["ball_iou"]
        p_iou = summary["person_iou"]
        b_op = summary["best_ball_operating_point"]
        lat = summary["latency_ms"]

        row = {
            "config": tweak_cfg.name,
            "mode": tweak_cfg.mode,
            "imgsz": tweak_cfg.imgsz,
            "ball_rank_score": rank_score,
            "ball_ap50": b_iou["ap50"],
            "ball_ap11": b_iou["ap11"],
            "ball_ap50_95": b_iou["ap50_95"],
            "ball_r5_recall": b_op.get("recall", 0.0),
            "ball_r5_precision": b_op.get("precision", 0.0),
            "ball_r5_f1": b_op.get("f1", 0.0),
            "best_conf_ball": best_conf_ball,
            "fp_per_0ball_img": b_op.get("fp_per_zero_ball_img", 0.0),
            "pct_0ball_clean": b_op.get("pct_zero_ball_clean", 0.0),
            "p1080_ball_ap50": round(s1080.get("ball_ap50", 0.0), 5),
            "p1080_ball_ap50_95": round(s1080.get("ball_ap50_95", 0.0), 5),
            "p1080_r5_recall": round(s1080.get("r5_recall", 0.0), 5),
            "p1080_r5_f1": round(s1080.get("r5_f1", 0.0), 5),
            "p720_r5_recall": round(s720.get("r5_recall", 0.0), 5),
            "p720_r5_f1": round(s720.get("r5_f1", 0.0), 5),
            "person_ap50": p_iou["ap50"],
            "person_ap50_95": p_iou["ap50_95"],
            "overall_mAP50": summary["overall_mAP50"],
            "overall_mAP50_95": summary["overall_mAP50_95"],
            "mean_infer_ms": lat["mean_infer_ms"],
            "mean_total_ms": lat["mean_total_ms"],
            "p95_total_ms": lat["p95_total_ms"],
        }
        rows.append(row)

        if args.split == "test":
            # Write standard test_eval/ artifacts directly into out_dir
            (out_dir / "metrics_summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            sweep_df = pd.DataFrame(summary["ball_center_sweeps"][f"r{int(primary_r)}px"])
            sweep_df.to_csv(out_dir / "ball_conf_sweep.csv", index=False)
            slice_df.to_csv(out_dir / "slice_metrics.csv", index=False)
            pd.DataFrame([row]).to_csv(out_dir / "test_eval_summary.csv", index=False)
            if args.export_gallery:
                export_ball_error_gallery(
                    records=records,
                    gallery_dir=out_dir / "error_gallery",
                    conf_ball=best_conf_ball,
                    radius_px=primary_r,
                    top_k=int(eval_cfg.get("error_gallery_top_k", 20)),
                )
        else:
            cfg_dir = out_dir / tweak_cfg.name
            cfg_dir.mkdir(parents=True, exist_ok=True)
            (cfg_dir / "metrics_summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            sweep_df = pd.DataFrame(summary["ball_center_sweeps"][f"r{int(primary_r)}px"])
            sweep_df.to_csv(cfg_dir / "ball_conf_sweep.csv", index=False)
            slice_df.to_csv(cfg_dir / "slice_metrics.csv", index=False)
            if args.export_gallery:
                export_ball_error_gallery(
                    records=records,
                    gallery_dir=cfg_dir / "error_gallery",
                    conf_ball=best_conf_ball,
                    radius_px=primary_r,
                    top_k=int(eval_cfg.get("error_gallery_top_k", 20)),
                )

        print(
            f"  -> rank={rank_score:.5f} | Ball AP50={b_iou['ap50']:.4f} AP50-95={b_iou['ap50_95']:.4f} "
            f"| r5 R={b_op['recall']:.4f} P={b_op['precision']:.4f} F1={b_op['f1']:.4f} (@conf={best_conf_ball}) "
            f"| 0-ball FP={b_op['fp_per_zero_ball_img']:.4f} | 1080p r5 R={s1080.get('r5_recall', 0.0):.4f} "
            f"| Person AP50={p_iou['ap50']:.4f} | {lat['mean_total_ms']:.1f} ms/img"
        )

    cmp_df = pd.DataFrame(rows).sort_values("ball_rank_score", ascending=False)
    if args.split == "valid":
        cmp_path = out_dir / "inference_tweaks_comparison.csv"
        # If running --only, merge with existing table so previous runs aren't lost
        if args.only and cmp_path.exists():
            old_df = pd.read_csv(cmp_path)
            old_df = old_df[~old_df["config"].isin(cmp_df["config"])]
            cmp_df = pd.concat([old_df, cmp_df], ignore_index=True).sort_values(
                "ball_rank_score", ascending=False
            )
        cmp_df.to_csv(cmp_path, index=False)
        print(f"\nSaved Validation comparison table -> {cmp_path}")
        print(cmp_df.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
