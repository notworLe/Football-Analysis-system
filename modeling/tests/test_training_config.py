"""Unit tests for config merging, BallCheckpointCallback, and test-leakage safety guard."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.evaluate import main as eval_main
from src.training.callbacks import BallCheckpointCallback, BallCheckpointConfig, compute_ball_priority_score
from src.training.runner import compute_safe_windows_workers, merge_training_configs


def test_merge_training_configs_local_vs_colab() -> None:
    run_cfg = {
        "run_name": "e2_yolo26n_1280",
        "experiment_id": "E2",
        "model_tier": "yolo26n",
        "data_yaml": "configs/data.yaml",
        "model": {"cfg_or_weights": "models/pretrained/yolo26n.pt", "pretrained_weights": None},
        "train": {"imgsz": 1280, "epochs": 60, "optimizer": "MuSGD"},
    }
    hw_local = {"profile_name": "local_rtx4060", "workers": 2, "nbs": 64, "amp": True, "batch_map": {"yolo26n": {1280: 4}}}
    hw_colab = {"profile_name": "colab", "workers": 4, "nbs": 64, "amp": True, "batch_map": {"yolo26n": {1280: 8}}}

    m_local = merge_training_configs(run_cfg, hw_local)
    m_colab = merge_training_configs(run_cfg, hw_colab)
    assert m_local["train"]["batch"] == 4 and m_local["train"]["workers"] == 2 and m_local["train"]["nbs"] == 64
    assert m_colab["train"]["batch"] == 8 and m_colab["train"]["workers"] == 4 and m_colab["train"]["nbs"] == 64

    m_override = merge_training_configs(run_cfg, hw_local, overrides={"batch": 2, "workers": 0})
    assert m_override["train"]["batch"] == 2 and m_override["train"]["workers"] == 0


def test_ball_checkpoint_callback_prefers_ball_over_person(tmp_path: Path) -> None:
    cfg = BallCheckpointConfig(person_ap50_guard=0.80, guard_start_epoch=3)
    cb = BallCheckpointCallback(monitor_dir=tmp_path / "monitor", weights_dir=tmp_path / "weights", cfg=cfg)
    last_pt = tmp_path / "weights" / "last.pt"

    class _FakeBox:
        def __init__(self, rows):
            self._rows = rows

        def class_result(self, i: int):
            return self._rows[i]

    def _run_ep(ep_idx: int, ball_vals, person_vals, fitness: float, marker: str):
        last_pt.write_text(marker, encoding="utf-8")
        validator = SimpleNamespace(
            metrics=SimpleNamespace(ap_class_index=[0, 1], box=_FakeBox([ball_vals, person_vals]))
        )
        trainer = SimpleNamespace(epoch=ep_idx, fitness=fitness, last=last_pt, validator=validator)
        cb.on_train_epoch_start(trainer)
        cb.on_fit_epoch_end(trainer)

    # Ep 1: moderate ball, high person
    _run_ep(0, (0.7, 0.5, 0.55, 0.25), (0.9, 0.9, 0.90, 0.72), fitness=0.485, marker="ep1")
    assert cb.best_ball_epoch == 1
    assert cb.best_ball_path.read_text() == "ep1"

    # Ep 2: HIGHER ball, slightly lower person -> default fitness drops, but best_ball MUST update!
    _run_ep(1, (0.75, 0.65, 0.68, 0.30), (0.88, 0.88, 0.88, 0.65), fitness=0.475, marker="ep2")
    assert cb.best_ball_epoch == 2
    assert cb.best_ball_path.read_text() == "ep2"

    # Ep 3: higher ball but person collapses below guard (0.70 < 0.80) -> MUST NOT overwrite best_ball!
    _run_ep(2, (0.85, 0.80, 0.80, 0.40), (0.70, 0.70, 0.70, 0.40), fitness=0.400, marker="ep3")
    assert cb.best_ball_epoch == 2
    assert cb.best_ball_path.read_text() == "ep2"

    score, ok = compute_ball_priority_score(0.8, 0.4, 0.7, 0.75, epoch=5, cfg=cfg)
    assert score > 0.6 and ok is False


def test_evaluate_blocks_accidental_test_split() -> None:
    with pytest.raises(RuntimeError, match="No Test Set Leakage"):
        eval_main(["--config", "configs/eval_e0_baseline.yaml", "--split", "test"])


def test_compute_safe_windows_workers_tiers() -> None:
    # Terminal-only (>= 6 GB free RAM): full 4 train workers allowed (val capped to 0 in trainer)
    assert compute_safe_windows_workers(4, ram_available_gb=8.5, is_windows=True)[0] == 4
    # Moderate RAM (3.5-6.0 GB): steps down to 2
    assert compute_safe_windows_workers(4, ram_available_gb=4.5, is_windows=True)[0] == 2
    # Low RAM (< 3.5 GB): clamps to 0
    assert compute_safe_windows_workers(4, ram_available_gb=2.0, is_windows=True)[0] == 0
    # Linux/Colab untouched
    assert compute_safe_windows_workers(8, ram_available_gb=2.0, is_windows=False)[0] == 8
