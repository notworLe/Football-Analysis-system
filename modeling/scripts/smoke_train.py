"""One-command Local GPU Smoke Test script (with progress bar & VRAM safety report).

Verifies end-to-end training without crash on RTX 4060 8 GB across E1 (640),
E2 (1280), and E3 (P2 1280) + resume recovery from `last.pt` on a tiny subset.

Usage:
    python modeling/scripts/smoke_train.py
    python modeling/scripts/smoke_train.py --runs E1 E2 --workers 2
    python modeling/scripts/smoke_train.py --runs E2 --batch-e2 4 --epochs 2 --fraction 0.02
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from tqdm import tqdm

MODELING_DIR = Path(__file__).resolve().parents[1]
if str(MODELING_DIR) not in sys.path:
    sys.path.insert(0, str(MODELING_DIR))

from src.training.runner import merge_training_configs, resolve_hardware_profile_path, run_training
from src.utils.paths import build_project_paths, load_yaml_config, resolve_config_path

SMOKE_TARGETS = {
    "E1": ("configs/train_e1_yolo26n_640.yaml", "smoke_e1_yolo26n_640"),
    "E2": ("configs/train_e2_yolo26n_1280.yaml", "smoke_e2_yolo26n_1280"),
    "E3": ("configs/train_e3_yolo26n_p2_1280.yaml", "smoke_e3_yolo26n_p2_1280"),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fast GPU smoke tests (VRAM + crash + resume check) before full training.",
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        choices=["E1", "E2", "E3"],
        default=["E1", "E2", "E3"],
        help="Which experiment configs to smoke-test (default: E1 E2 E3).",
    )
    parser.add_argument("--profile", type=str, default="local", help="Hardware profile (default: local).")
    parser.add_argument("--epochs", type=int, default=2, help="Epochs per smoke test (default: 2).")
    parser.add_argument("--fraction", type=float, default=0.015, help="Train fraction (default: 0.015 ≈ 215 images).")
    parser.add_argument("--workers", type=int, default=None, help="Override DataLoader workers.")
    parser.add_argument("--batch-e1", type=int, default=None, help="Override micro-batch for E1.")
    parser.add_argument("--batch-e2", type=int, default=None, help="Override micro-batch for E2.")
    parser.add_argument("--batch-e3", type=int, default=None, help="Override micro-batch for E3.")
    parser.add_argument("--test-resume", action="store_true", help="Also verify `--resume` on first smoke run.")
    parser.add_argument("--root", type=str, default=None, help="Override MODELING_ROOT.")
    parser.add_argument("--data-root", type=str, default=None, help="Override DATA_ROOT.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = build_project_paths(cli_root=args.root, cli_data_root=args.data_root)
    hw_cfg = load_yaml_config(resolve_hardware_profile_path(args.profile, paths.modeling_root))

    batch_overrides = {"E1": args.batch_e1, "E2": args.batch_e2, "E3": args.batch_e3}
    results: list[dict[str, Any]] = []

    pbar = tqdm(args.runs, desc="Smoke Test Suite", unit="run")
    for run_key in pbar:
        cfg_rel, smoke_name = SMOKE_TARGETS[run_key]
        pbar.set_postfix_str(f"Running {run_key} ({smoke_name})")
        run_cfg = load_yaml_config(resolve_config_path(cfg_rel, cfg_rel, paths.modeling_root))
        merged = merge_training_configs(
            run_cfg=run_cfg,
            hw_cfg=hw_cfg,
            overrides={
                "run_name": smoke_name,
                "epochs": args.epochs,
                "fraction": args.fraction,
                "workers": args.workers,
                "batch": batch_overrides[run_key],
                "save_period": 1,
                "patience": 10,
            },
        )
        # Note: short smoke runs use explicit MuSGD or default; keep config intact to test true training path
        summary = run_training(merged_cfg=merged, paths=paths, resume=False)
        results.append(summary)

        if args.test_resume and run_key == args.runs[0]:
            print(f"\n[Smoke Resume Check] Verifying --resume on {smoke_name} from real mid-run epoch0.pt...")
            import shutil

            weights_dir = paths.resolve(f"experiments/runs/{smoke_name}/weights")
            epoch0_pt = weights_dir / "epoch0.pt"
            last_pt = weights_dir / "last.pt"
            if not epoch0_pt.exists():
                raise FileNotFoundError(f"Expected mid-run checkpoint {epoch0_pt} for resume smoke check.")
            # Restore genuine unstripped mid-run checkpoint (simulating crash right after Epoch 1 of 2)
            shutil.copy2(epoch0_pt, last_pt)
            merged_resume = merge_training_configs(
                run_cfg=run_cfg,
                hw_cfg=hw_cfg,
                overrides={
                    "run_name": smoke_name,
                    "epochs": args.epochs,
                    "fraction": args.fraction,
                    "workers": args.workers,
                    "batch": batch_overrides[run_key],
                },
            )
            resume_summary = run_training(merged_cfg=merged_resume, paths=paths, resume=True)
            resume_summary["resume_verified"] = True
            results.append(resume_summary)

    report_path = paths.resolve("experiments/runs/smoke_suite_summary.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ SMOKE SUITE SUMMARY ================")
    print(f"{'Run':26s} | {'imgsz':>5s} | {'batch':>5s} | {'VRAM (GB)':>10s} | {'Margin':>8s} | {'Safe':>5s} | {'best_ball':>9s}")
    print("-" * 86)
    for r in results:
        tk = r["effective_train_kwargs"]
        vr = r["vram"]
        ck = r["checkpoints"]
        print(
            f"{r['run_name']:26s} | {int(tk['imgsz']):5d} | {int(tk['batch']):5d} | "
            f"{vr['peak_reserved_gb']:10.2f} | {vr['safety_margin_gb']:7.2f}G | "
            f"{str(vr['within_safe_ceiling']):>5s} | {str(ck['best_ball']):>9s}"
        )
    print(f"Saved report: {report_path}")
    print("=====================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
