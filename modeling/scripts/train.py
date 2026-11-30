"""CLI entrypoint for fine-tuning YOLO26 models (Local RTX 4060 & Google Colab).

Includes Ultralytics rich progress bar + per-epoch BallMonitor summary, VRAM safety
preflight, pilot mode, and crash recovery (`--resume`).

Examples:
    # 1. Pre-flight VRAM & ETA check (1 epoch on 10% of train)
    python modeling/scripts/train.py --config configs/train_e1_yolo26n_640.yaml --profile local --preflight

    # 2. Full fine-tuning on Local RTX 4060 (after rebooting for ~8 GB free RAM)
    python modeling/scripts/train.py --config configs/train_e1_yolo26n_640.yaml --profile local

    # 3. Resume interrupted run cleanly from weights/last.pt
    python modeling/scripts/train.py --config configs/train_e1_yolo26n_640.yaml --profile local --resume

    # 4. Pilot screening on 25% data (e.g. E3 P2)
    python modeling/scripts/train.py --config configs/train_e3_yolo26n_p2_1280.yaml --profile local --pilot

    # 5. Run on Google Colab (repo on Drive, dataset on Colab SSD)
    python modeling/scripts/train.py --config configs/train_e2_yolo26n_1280.yaml --profile colab --data-root /content/data
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODELING_DIR = Path(__file__).resolve().parents[1]
if str(MODELING_DIR) not in sys.path:
    sys.path.insert(0, str(MODELING_DIR))

from src.training.runner import merge_training_configs, resolve_hardware_profile_path, run_training
from src.utils.paths import build_project_paths, load_yaml_config, resolve_config_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLO26 football detector with crash guards and ball-priority checkpointing.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Experiment YAML path (e.g. configs/train_e1_yolo26n_640.yaml).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="local",
        help="Hardware profile shortcut (`local`, `colab`) or YAML path (default: local).",
    )
    parser.add_argument("--root", type=str, default=None, help="Override MODELING_ROOT.")
    parser.add_argument("--data-root", type=str, default=None, help="Override DATA_ROOT (e.g. /content/data).")
    parser.add_argument("--run-name", type=str, default=None, help="Override run directory name.")
    parser.add_argument("--epochs", type=int, default=None, help="Override total epochs.")
    parser.add_argument("--batch", type=int, default=None, help="Override micro-batch size (nbs stays fixed).")
    parser.add_argument("--workers", type=int, default=None, help="Override DataLoader workers (0..4 on Windows).")
    parser.add_argument("--imgsz", type=int, default=None, help="Override input image size.")
    parser.add_argument("--fraction", type=float, default=None, help="Fraction of training set (0.01..1.0).")
    parser.add_argument("--patience", type=int, default=None, help="Override early stopping patience.")
    parser.add_argument("--save-period", type=int, default=None, help="Override periodic checkpoint interval.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--preflight", action="store_true", help="Run 1-epoch 10% check for VRAM & ETA.")
    parser.add_argument("--pilot", action="store_true", help="Run short pilot (25% data, <=20 epochs).")
    parser.add_argument("--resume", action="store_true", help="Resume training from weights/last.pt.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.preflight and args.pilot:
        raise ValueError("Choose either `--preflight` or `--pilot`, not both.")
    if args.resume and (args.preflight or args.pilot):
        raise ValueError("`--resume` cannot be combined with `--preflight` or `--pilot`.")

    paths = build_project_paths(cli_root=args.root, cli_data_root=args.data_root)
    run_cfg_path = resolve_config_path(args.config, default_rel=args.config, modeling_root=paths.modeling_root)
    hw_cfg_path = resolve_hardware_profile_path(args.profile, modeling_root=paths.modeling_root)

    run_cfg = load_yaml_config(run_cfg_path)
    hw_cfg = load_yaml_config(hw_cfg_path)

    overrides = {
        "run_name": args.run_name,
        "epochs": args.epochs,
        "batch": args.batch,
        "workers": args.workers,
        "imgsz": args.imgsz,
        "fraction": args.fraction,
        "patience": args.patience,
        "save_period": args.save_period,
        "seed": args.seed,
    }
    merged = merge_training_configs(run_cfg=run_cfg, hw_cfg=hw_cfg, overrides=overrides)
    run_training(
        merged_cfg=merged,
        paths=paths,
        resume=args.resume,
        preflight=args.preflight,
        pilot=args.pilot,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
