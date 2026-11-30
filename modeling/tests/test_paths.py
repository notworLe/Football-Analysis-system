"""Unit tests for portable path resolution (Local Windows <-> Google Colab/Drive)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.paths import (
    ENV_DATA_ROOT,
    ENV_MODELING_ROOT,
    build_project_paths,
    resolve_config_path,
    resolve_modeling_root,
    resolve_path,
    to_posix_rel,
)


def test_auto_detect_modeling_root_independent_of_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(ENV_MODELING_ROOT, raising=False)
    monkeypatch.delenv(ENV_DATA_ROOT, raising=False)
    monkeypatch.chdir(tmp_path)

    detected = resolve_modeling_root()
    assert detected.name == "modeling"
    assert (detected / "src" / "utils" / "paths.py").exists()


def test_env_and_cli_priority(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env_root = tmp_path / "drive_repo" / "modeling"
    cli_root = tmp_path / "cli_override" / "modeling"
    monkeypatch.setenv(ENV_MODELING_ROOT, str(env_root))

    # Env takes priority over auto-detect
    assert resolve_modeling_root() == env_root.resolve()
    # CLI takes priority over env
    assert resolve_modeling_root(cli_root=cli_root) == cli_root.resolve()


def test_colab_drive_plus_ssd_data_root_separation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    drive_modeling = tmp_path / "MyDrive" / "gitvanhub" / "Football-Analysis-system" / "modeling"
    colab_ssd_data = tmp_path / "content_ssd" / "data"

    monkeypatch.setenv(ENV_MODELING_ROOT, str(drive_modeling))
    monkeypatch.setenv(ENV_DATA_ROOT, str(colab_ssd_data))

    paths = build_project_paths()
    assert paths.modeling_root == drive_modeling.resolve()
    assert paths.data_root == colab_ssd_data.resolve()

    # Paths starting with `data/` resolve under DATA_ROOT (Colab SSD)
    assert paths.resolve("data/raw/SoccerNet_v3_H250") == (colab_ssd_data / "raw" / "SoccerNet_v3_H250").resolve()
    # Experiment / config / model outputs stay under MODELING_ROOT (Google Drive)
    assert paths.resolve("experiments/eda") == (drive_modeling / "experiments" / "eda").resolve()
    assert paths.resolve("configs/eda.yaml") == (drive_modeling / "configs" / "eda.yaml").resolve()


def test_resolve_path_handles_windows_backslashes(tmp_path: Path) -> None:
    root = tmp_path / "modeling"
    resolved = resolve_path(r"experiments\eda\plots", modeling_root=root)
    assert resolved == (root / "experiments" / "eda" / "plots").resolve()


def test_resolve_config_path_and_posix_rel(tmp_path: Path) -> None:
    root = tmp_path / "modeling"
    cfg_file = root / "configs" / "eda.yaml"
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text("dataset: {}\n", encoding="utf-8")

    found = resolve_config_path(None, "configs/eda.yaml", modeling_root=root)
    assert found == cfg_file.resolve()
    assert to_posix_rel(found, root) == "configs/eda.yaml"
