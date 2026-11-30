"""Unit tests for Layer 6.4 zero-copy dataset preparation and data.yaml resolution."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.data.prepare import prepare_processed_dataset, write_runtime_data_yaml
from src.utils.paths import ProjectPaths


def _touch_sample(root: Path, split: str, stem: str, label_text: str) -> None:
    img_dir = root / split / "images"
    lbl_dir = root / split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=(0, 128, 0)).save(img_dir / f"{stem}.jpg", format="JPEG")
    (lbl_dir / f"{stem}.txt").write_text(label_text, encoding="utf-8")


def test_prepare_excludes_train_dups_and_preserves_raw(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw" / "SoccerNet_v3_H250"
    processed = tmp_path / "data" / "processed" / "SoccerNet_v3_H250"

    _touch_sample(raw, "train", "m1_0", "0 0.5 0.5 0.1 0.1\n")
    _touch_sample(raw, "train", "m1_0_0", "0 0.5 0.5 0.1 0.1\n")  # excluded MD5 dup
    _touch_sample(raw, "valid", "m2_0", "1 0.5 0.5 0.2 0.4\n")
    _touch_sample(raw, "test", "m3_0", "1 0.5 0.5 0.2 0.4\n")

    excl = tmp_path / "exclude.txt"
    excl.write_text("train\ttrain/images/m1_0_0.jpg\twithin_split_md5_duplicate\n", encoding="utf-8")

    manifest = prepare_processed_dataset(
        raw_root=raw,
        processed_root=processed,
        exclude_file=excl,
        show_progress=False,
    )

    assert manifest["splits"]["train"]["raw_images"] == 2
    assert manifest["splits"]["train"]["excluded_images"] == 1
    assert manifest["splits"]["train"]["processed_images"] == 1
    assert manifest["splits"]["valid"]["processed_images"] == 1
    assert manifest["splits"]["test"]["processed_images"] == 1

    # Raw remains completely untouched (still has both train files)
    assert (raw / "train" / "images" / "m1_0_0.jpg").exists()
    assert not (processed / "train" / "images" / "m1_0_0.jpg").exists()
    assert (processed / "train" / "images" / "m1_0.jpg").exists()

    # Runtime YAML resolves cleanly
    base_yaml = tmp_path / "configs" / "data.yaml"
    base_yaml.parent.mkdir(parents=True)
    base_yaml.write_text(
        "path: data/processed/SoccerNet_v3_H250\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 2\nnames:\n  0: ball\n  1: person\n",
        encoding="utf-8",
    )
    paths = ProjectPaths(modeling_root=tmp_path, data_root=tmp_path / "data")
    rt_yaml = write_runtime_data_yaml(base_yaml, paths, tmp_path / "runtime_data.yaml")
    assert rt_yaml.exists()
    assert "SoccerNet_v3_H250" in rt_yaml.read_text(encoding="utf-8")
