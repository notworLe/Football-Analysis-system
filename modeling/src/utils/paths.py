"""Portable path resolution for Local (Windows) and Google Colab / Drive runs.

All paths inside `modeling/configs/*.yaml` are stored as relative POSIX paths
rooted at `modeling/` (referred to as `MODELING_ROOT`).

Resolution priority:
    1. Explicit CLI argument (`--root` / `--data-root`)
    2. Environment variable (`MODELING_ROOT` / `DATA_ROOT`)
    3. Auto-detected `modeling/` directory from this source file location
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

ENV_MODELING_ROOT = "MODELING_ROOT"
ENV_DATA_ROOT = "DATA_ROOT"


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved root directories for a single execution context."""

    modeling_root: Path
    data_root: Path

    def resolve(self, path_value: str | Path) -> Path:
        """Resolve a relative POSIX config path against modeling_root / data_root."""
        return resolve_path(
            path_value=path_value,
            modeling_root=self.modeling_root,
            data_root=self.data_root,
        )


def resolve_modeling_root(cli_root: str | Path | None = None) -> Path:
    """Resolve the `modeling/` root directory independent of current working directory."""
    if cli_root is not None and str(cli_root).strip():
        return Path(cli_root).expanduser().resolve()

    env_val = os.environ.get(ENV_MODELING_ROOT, "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()

    # File location: <repo>/modeling/src/utils/paths.py -> parents[2] == <repo>/modeling
    return Path(__file__).resolve().parents[2]


def resolve_data_root(
    modeling_root: Path,
    cli_data_root: str | Path | None = None,
) -> Path:
    """Resolve the `data/` root directory (can be overridden separately on Colab SSD)."""
    if cli_data_root is not None and str(cli_data_root).strip():
        return Path(cli_data_root).expanduser().resolve()

    env_val = os.environ.get(ENV_DATA_ROOT, "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()

    return (modeling_root / "data").resolve()


def build_project_paths(
    cli_root: str | Path | None = None,
    cli_data_root: str | Path | None = None,
) -> ProjectPaths:
    """Construct resolved ProjectPaths from CLI flags, env vars, or source auto-detect."""
    modeling_root = resolve_modeling_root(cli_root=cli_root)
    data_root = resolve_data_root(
        modeling_root=modeling_root,
        cli_data_root=cli_data_root,
    )
    return ProjectPaths(modeling_root=modeling_root, data_root=data_root)


def resolve_path(
    path_value: str | Path,
    modeling_root: Path,
    data_root: Path | None = None,
) -> Path:
    """Resolve a relative POSIX path against `modeling_root` (or `data_root` for `data/...`)."""
    raw_str = str(path_value).strip()
    candidate = Path(raw_str).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()

    posix_parts = [p for p in PurePosixPath(raw_str.replace("\\", "/")).parts if p not in ("", ".")]
    if not posix_parts:
        return modeling_root.resolve()

    if data_root is not None and posix_parts[0] == "data":
        return data_root.joinpath(*posix_parts[1:]).resolve()

    return modeling_root.joinpath(*posix_parts).resolve()


def resolve_config_path(
    cli_config: str | Path | None,
    default_rel: str,
    modeling_root: Path,
) -> Path:
    """Resolve a YAML config path from CLI override or default relative path."""
    if cli_config is None or not str(cli_config).strip():
        return resolve_path(default_rel, modeling_root=modeling_root)

    direct = Path(cli_config).expanduser()
    if direct.is_absolute() or direct.exists():
        return direct.resolve()

    return resolve_path(cli_config, modeling_root=modeling_root)


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load a YAML configuration file and validate top-level mapping."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level YAML mapping in {config_path}, got {type(data).__name__}")
    return data


def to_posix_rel(path: Path, base: Path) -> str:
    """Convert `path` to a portable POSIX relative string with respect to `base`."""
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()
