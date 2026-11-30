"""Layer 6.4 — Reproducible dataset preparation without duplicating raw images.

Builds `modeling/data/processed/SoccerNet_v3_H250/{train,valid,test}/{images,labels}/`
using NTFS hardlinks on Windows (same drive = 0 extra bytes, no admin required)
or POSIX symlinks on Linux/Colab, applying `exclude_list.txt` to drop exact MD5
duplicates on `train` while keeping `valid` and `test` untouched for 1-1 paper parity.

Because Ultralytics writes `labels.cache` adjacent to `labels/`, isolating links
under `data/processed/` guarantees `data/raw/` remains 100% immutable.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from src.utils.paths import ProjectPaths, to_posix_rel


def load_exclude_set(exclude_file: Path) -> dict[str, set[str]]:
    """Parse `exclude_list.txt` (tab-separated: split, image_rel, reason) into {split: {stem}}."""
    excluded: dict[str, set[str]] = {}
    if not exclude_file.exists():
        return excluded

    for raw_line in exclude_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        split = parts[0].strip()
        image_rel = parts[1].strip()
        stem = Path(image_rel).stem
        excluded.setdefault(split, set()).add(stem)
    return excluded


def _link_file(src: Path, dst: Path, mode: str = "auto") -> str:
    """Create a zero-copy link from `src` to `dst`, returning the actual link method used."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()

    if mode == "copy":
        shutil.copy2(src, dst)
        return "copy"

    if mode == "symlink" or (mode == "auto" and os.name != "nt"):
        try:
            os.symlink(src.resolve(), dst)
            return "symlink"
        except OSError:
            pass

    if mode in ("hardlink", "auto"):
        try:
            os.link(src.resolve(), dst)
            return "hardlink"
        except OSError:
            if mode == "hardlink":
                raise

    # Fallback: try symlink on Windows (if Developer Mode enabled), else copy
    if os.name == "nt":
        try:
            os.symlink(src.resolve(), dst)
            return "symlink"
        except OSError:
            pass

    shutil.copy2(src, dst)
    return "copy"


def prepare_processed_dataset(
    raw_root: Path,
    processed_root: Path,
    exclude_file: Path | None = None,
    splits: tuple[str, ...] = ("train", "valid", "test"),
    link_mode: str = "auto",
    force_rebuild: bool = False,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Create clean processed dataset tree under `processed_root` without mutating `raw_root`."""
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_root}")

    excluded_by_split = load_exclude_set(exclude_file) if exclude_file else {}
    summary_splits: dict[str, Any] = {}
    methods_used: set[str] = set()

    for split in splits:
        src_img_dir = raw_root / split / "images"
        src_lbl_dir = raw_root / split / "labels"
        if not src_img_dir.exists() or not src_lbl_dir.exists():
            raise FileNotFoundError(f"Missing raw split directories under {raw_root / split}")

        dst_img_dir = processed_root / split / "images"
        dst_lbl_dir = processed_root / split / "labels"

        if force_rebuild and (processed_root / split).exists():
            shutil.rmtree(processed_root / split)

        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        # Clean stale Ultralytics .cache inside processed split whenever rebuilding/updating
        stale_cache = processed_root / split / "labels.cache"
        if stale_cache.exists() and force_rebuild:
            stale_cache.unlink()

        src_images = sorted(
            p for p in src_img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        split_excluded = excluded_by_split.get(split, set())
        kept_stems: set[str] = set()
        excluded_count = 0
        linked_images = 0
        linked_labels = 0
        skipped_existing = 0

        iterator = tqdm(
            src_images,
            desc=f"Prepare [{split}]",
            unit="img",
            disable=not show_progress,
        )
        for img_path in iterator:
            stem = img_path.stem
            if stem in split_excluded:
                excluded_count += 1
                # Ensure excluded file is not left over from an earlier run
                old_img = dst_img_dir / img_path.name
                old_lbl = dst_lbl_dir / f"{stem}.txt"
                if old_img.exists() or old_img.is_symlink():
                    old_img.unlink()
                if old_lbl.exists() or old_lbl.is_symlink():
                    old_lbl.unlink()
                continue

            kept_stems.add(stem)
            lbl_path = src_lbl_dir / f"{stem}.txt"
            if not lbl_path.exists():
                raise FileNotFoundError(f"Missing paired label file: {lbl_path}")

            dst_img = dst_img_dir / img_path.name
            dst_lbl = dst_lbl_dir / lbl_path.name

            if not force_rebuild and dst_img.exists() and dst_lbl.exists():
                skipped_existing += 1
                continue

            methods_used.add(_link_file(img_path, dst_img, mode=link_mode))
            linked_images += 1
            methods_used.add(_link_file(lbl_path, dst_lbl, mode=link_mode))
            linked_labels += 1

        # Remove any stray files in dst not in kept_stems
        for existing in list(dst_img_dir.iterdir()):
            if existing.stem not in kept_stems:
                existing.unlink()
        for existing in list(dst_lbl_dir.iterdir()):
            if existing.stem not in kept_stems:
                existing.unlink()

        final_imgs = sum(1 for p in dst_img_dir.iterdir() if p.is_file())
        final_lbls = sum(1 for p in dst_lbl_dir.iterdir() if p.is_file())
        if final_imgs != final_lbls or final_imgs != len(kept_stems):
            raise RuntimeError(
                f"Split '{split}' verification mismatch: images={final_imgs}, labels={final_lbls}, expected={len(kept_stems)}"
            )

        summary_splits[split] = {
            "raw_images": len(src_images),
            "excluded_images": excluded_count,
            "processed_images": final_imgs,
            "processed_labels": final_lbls,
            "newly_linked": linked_images,
            "reused_existing": skipped_existing,
        }

    manifest = {
        "dataset": raw_root.name,
        "link_methods_used": sorted(methods_used) if methods_used else ["reused_existing"],
        "exclude_file_used": exclude_file.name if (exclude_file and exclude_file.exists()) else None,
        "splits": summary_splits,
        "total_processed_images": sum(v["processed_images"] for v in summary_splits.values()),
        "total_excluded_images": sum(v["excluded_images"] for v in summary_splits.values()),
    }

    processed_root.mkdir(parents=True, exist_ok=True)
    (processed_root / "manifest_summary.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def write_runtime_data_yaml(
    base_data_yaml: Path,
    paths: ProjectPaths,
    output_yaml: Path,
) -> Path:
    """Resolve `configs/data.yaml` relative paths into an absolute runtime YAML for Ultralytics."""
    with base_data_yaml.open("r", encoding="utf-8") as fh:
        data_cfg = yaml.safe_load(fh)

    dataset_path = paths.resolve(data_cfg["path"])
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {dataset_path}. Run `python modeling/scripts/prepare_data.py` first."
        )

    runtime_cfg = {
        "path": dataset_path.as_posix(),
        "train": str(data_cfg["train"]),
        "val": str(data_cfg["val"]),
        "test": str(data_cfg["test"]),
        "nc": int(data_cfg["nc"]),
        "names": {int(k): str(v) for k, v in data_cfg["names"].items()},
    }
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    output_yaml.write_text(
        yaml.safe_dump(runtime_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return output_yaml


def resolve_split_dirs(
    base_data_yaml: Path,
    paths: ProjectPaths,
    split: str,
) -> tuple[Path, Path]:
    """Return resolved (images_dir, labels_dir) for a split ('train', 'valid', or 'test')."""
    with base_data_yaml.open("r", encoding="utf-8") as fh:
        data_cfg = yaml.safe_load(fh)

    dataset_root = paths.resolve(data_cfg["path"])
    split_key = "val" if split in ("val", "valid") else split
    if split_key not in data_cfg:
        raise ValueError(f"Unknown split {split!r}; expected one of train/valid/test.")

    images_dir = (dataset_root / str(data_cfg[split_key])).resolve()
    labels_dir = (images_dir.parent / "labels").resolve()
    return images_dir, labels_dir
