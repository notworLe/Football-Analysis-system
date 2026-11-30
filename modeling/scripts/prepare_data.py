"""CLI entrypoint for Layer 6.4 Data Preprocessing (zero-copy hardlink/symlink prep).

Applies `data/interim/exclude_list.txt` to build `data/processed/SoccerNet_v3_H250/`
without duplicating 2.5 GB of raw images or touching `data/raw/`.

Examples:
    python modeling/scripts/prepare_data.py
    python modeling/scripts/prepare_data.py --force
    python modeling/scripts/prepare_data.py --root /content/drive/MyDrive/gitvanhub/Football-Analysis-system/modeling --data-root /content/data
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODELING_DIR = Path(__file__).resolve().parents[1]
if str(MODELING_DIR) not in sys.path:
    sys.path.insert(0, str(MODELING_DIR))

from src.data.prepare import prepare_processed_dataset
from src.utils.paths import build_project_paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare clean processed dataset under data/processed/ using zero-copy links.",
    )
    parser.add_argument("--root", type=str, default=None, help="Override MODELING_ROOT.")
    parser.add_argument("--data-root", type=str, default=None, help="Override DATA_ROOT (e.g. /content/data on Colab).")
    parser.add_argument(
        "--raw-rel",
        type=str,
        default="data/raw/SoccerNet_v3_H250",
        help="Raw dataset relative path (default: data/raw/SoccerNet_v3_H250).",
    )
    parser.add_argument(
        "--processed-rel",
        type=str,
        default="data/processed/SoccerNet_v3_H250",
        help="Processed dataset relative path (default: data/processed/SoccerNet_v3_H250).",
    )
    parser.add_argument(
        "--exclude-rel",
        type=str,
        default="configs/exclude_train_md5_dups.txt",
        help="Exclude list relative path (default: configs/exclude_train_md5_dups.txt).",
    )
    parser.add_argument(
        "--link-mode",
        choices=["auto", "hardlink", "symlink", "copy"],
        default="auto",
        help="Link strategy (auto = hardlink on Windows, symlink on Linux/Colab).",
    )
    parser.add_argument("--force", action="store_true", help="Force rebuild of processed directories.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = build_project_paths(cli_root=args.root, cli_data_root=args.data_root)

    raw_root = paths.resolve(args.raw_rel)
    processed_root = paths.resolve(args.processed_rel)
    exclude_file = paths.resolve(args.exclude_rel)

    print(f"[Paths] MODELING_ROOT  = {paths.modeling_root}")
    print(f"[Paths] DATA_ROOT      = {paths.data_root}")
    print(f"[Paths] Raw Dataset    = {raw_root}")
    print(f"[Paths] Processed Out  = {processed_root}")
    print(f"[Paths] Exclude List   = {exclude_file} (exists={exclude_file.exists()})")

    manifest = prepare_processed_dataset(
        raw_root=raw_root,
        processed_root=processed_root,
        exclude_file=exclude_file if exclude_file.exists() else None,
        link_mode=args.link_mode,
        force_rebuild=args.force,
        show_progress=True,
    )

    print("\n================ DATA PREP COMPLETE ================")
    print(f"Link method(s) : {', '.join(manifest['link_methods_used'])}")
    for split, info in manifest["splits"].items():
        print(
            f"  [{split:5s}] raw={info['raw_images']:,} | excluded={info['excluded_images']} "
            f"| processed={info['processed_images']:,} (new={info['newly_linked']:,}, reused={info['reused_existing']:,})"
        )
    print(f"Total processed: {manifest['total_processed_images']:,} images (excluded {manifest['total_excluded_images']})")
    print("====================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
