"""CLI entrypoint for Layer 6.2 (Data Cleaning Audit) & Layer 6.3 (EDA).

Works identically regardless of current working directory (Windows local or Google Colab/Drive).

Examples:
    python modeling/scripts/run_eda.py --limit 50
    python modeling/scripts/run_eda.py
    python modeling/scripts/run_eda.py --root /content/drive/MyDrive/gitvanhub/Football-Analysis-system/modeling
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

MODELING_DIR = Path(__file__).resolve().parents[1]
if str(MODELING_DIR) not in sys.path:
    sys.path.insert(0, str(MODELING_DIR))

from src.data.audit import run_dataset_audit
from src.data.eda import run_eda
from src.data.visualize import generate_eda_plots, generate_visual_samples
from src.utils.paths import build_project_paths, load_yaml_config, resolve_config_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Data Cleaning Audit & Exploratory Data Analysis on SoccerNet_v3_H250.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config (default: configs/eda.yaml relative to MODELING_ROOT).",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="Override MODELING_ROOT (defaults to env MODELING_ROOT or auto-detected modeling/).",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Override DATA_ROOT (defaults to env DATA_ROOT or <MODELING_ROOT>/data).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of images per split (for fast Smoke Test).",
    )
    parser.add_argument(
        "--skip-md5",
        action="store_true",
        help="Skip MD5 duplicate calculation (debug only; default computes full MD5).",
    )
    parser.add_argument(
        "--skip-samples",
        action="store_true",
        help="Skip exporting visual inspection sample JPGs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)

    paths = build_project_paths(cli_root=args.root, cli_data_root=args.data_root)
    config_path = resolve_config_path(
        cli_config=args.config,
        default_rel="configs/eda.yaml",
        modeling_root=paths.modeling_root,
    )
    cfg = load_yaml_config(config_path)

    dataset_root = paths.resolve(cfg["dataset"]["root"])
    interim_dir = paths.resolve(cfg["outputs"]["interim_dir"])
    eda_dir = paths.resolve(cfg["outputs"]["eda_dir"])
    plots_dir = eda_dir / cfg["outputs"]["plots_subdir"]
    samples_dir = eda_dir / cfg["outputs"]["samples_subdir"]

    print(f"[Paths] MODELING_ROOT = {paths.modeling_root}")
    print(f"[Paths] DATA_ROOT     = {paths.data_root}")
    print(f"[Paths] Config        = {config_path}")
    print(f"[Paths] Dataset       = {dataset_root}")
    print(f"[Paths] Interim Out   = {interim_dir}")
    print(f"[Paths] EDA Out       = {eda_dir}")
    if args.limit is not None:
        print(f"[Mode]  SMOKE / LIMITED RUN (limit={args.limit} images per split)")

    # Layer 6.2: Data Cleaning Audit
    audit_result = run_dataset_audit(
        dataset_root=dataset_root,
        cfg=cfg,
        interim_dir=interim_dir,
        limit_per_split=args.limit,
        skip_md5=args.skip_md5,
    )

    # Layer 6.3: Quantitative EDA
    summary, image_tags_df, boxes_df, _match_splits_df = run_eda(
        audit_result=audit_result,
        cfg=cfg,
        eda_dir=eda_dir,
    )

    # Plots & visual label inspection
    plot_paths = generate_eda_plots(
        summary=summary,
        image_tags_df=image_tags_df,
        boxes_df=boxes_df,
        plots_dir=plots_dir,
        cfg=cfg,
    )

    sample_count = 0
    if not args.skip_samples:
        samples_index_df = generate_visual_samples(
            dataset_root=dataset_root,
            images_df=audit_result.images_df,
            image_tags_df=image_tags_df,
            boxes_df=boxes_df,
            samples_dir=samples_dir,
            cfg=cfg,
        )
        sample_count = len(samples_index_df)

    elapsed = time.perf_counter() - t0
    ov = summary["overall"]
    ac = summary["audit_counts"]
    print("\n================ EDA & AUDIT COMPLETE ================")
    print(f"Elapsed time         : {elapsed:.1f}s")
    print(f"Total images         : {ov['total_images']:,} ({ov['total_matches']} unique matches)")
    print(f"Total valid boxes    : {ov['total_boxes']:,} (ball={ov['total_ball_boxes']:,}, person={ov['total_person_boxes']:,}, ratio={ov['person_to_ball_ratio']}:1)")
    print(f"Images with ball     : {ov['images_with_ball']:,} ({ov['pct_images_with_ball']:.2f}%)")
    print(
        f"Audit faults         : corrupted={ac['corrupted_images']}, missing_lbl={ac['missing_labels']}, "
        f"orphan_lbl={ac['orphan_labels']}, empty_lbl={ac['empty_labels']}, label_err={ac['total_label_errors']}, "
        f"clipped={ac['clipped_boxes']}, dup_box={ac['duplicate_box_pairs']}"
    )
    print(
        f"Leakage & Duplicates : cross_split_matches={ac['cross_split_match_leakage']}, "
        f"cross_split_md5={ac['cross_split_md5_dup_groups']}, unparsed_names={ac['unparsed_filenames']}"
    )
    print(f"Generated artifacts  : {len(plot_paths)} plots, {sample_count} annotated visual samples")
    print("======================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
