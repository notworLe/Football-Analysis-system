"""Download official Ultralytics pretrained YOLO26 weights into `modeling/models/pretrained/`.

Usage:
    python modeling/scripts/download_pretrained.py --models yolo26n.pt
    python modeling/scripts/download_pretrained.py --models yolo26n.pt yolo26s.pt
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

MODELING_DIR = Path(__file__).resolve().parents[1]
if str(MODELING_DIR) not in sys.path:
    sys.path.insert(0, str(MODELING_DIR))

from src.training.runner import configure_ultralytics_env
from src.utils.paths import build_project_paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download YOLO26 pretrained weights into modeling/models/pretrained/.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yolo26n.pt"],
        help="Weight filenames to download (default: yolo26n.pt).",
    )
    parser.add_argument("--root", type=str, default=None, help="Override MODELING_ROOT.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = build_project_paths(cli_root=args.root)
    configure_ultralytics_env(paths.modeling_root)

    from ultralytics.utils.downloads import attempt_download_asset

    dest_dir = paths.resolve("models/pretrained")
    dest_dir.mkdir(parents=True, exist_ok=True)

    for name in args.models:
        dst = dest_dir / name
        if dst.exists() and dst.stat().st_size > 0:
            print(f"[Skip] Already exists: {dst} ({dst.stat().st_size / 1e6:.2f} MB)")
            continue
        print(f"[Download] Fetching {name} -> {dst} ...")
        downloaded = Path(attempt_download_asset(str(dst)))
        if downloaded.resolve() != dst.resolve() and downloaded.exists():
            shutil.move(str(downloaded), str(dst))
        if not dst.exists() or dst.stat().st_size == 0:
            raise RuntimeError(f"Failed to download {name} to {dst}")
        print(f"[OK] Saved {dst} ({dst.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
