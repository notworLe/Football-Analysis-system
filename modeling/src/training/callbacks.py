"""Ultralytics training callbacks for Ball-Priority checkpointing and crash monitoring.

Because `ultralytics 8.4.215` computes `Metric.fitness()` as 100% mAP@0.5:0.95 averaged
equally across classes, `person` dominates `best.pt`. This callback logs per-class
metrics every epoch into `monitor/ball_metrics.csv` and maintains `weights/best_ball.pt`
using a ball-priority composite score with a `person` regression guard.
"""

from __future__ import annotations

import csv
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class BallCheckpointConfig:
    enabled: bool = True
    weight_ball_ap50: float = 0.50
    weight_ball_ap50_95: float = 0.30
    weight_ball_recall: float = 0.20
    person_ap50_guard: float = 0.80
    guard_start_epoch: int = 5
    ball_class_id: int = 0
    person_class_id: int = 1

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "BallCheckpointConfig":
        if not raw:
            return cls()
        return cls(
            enabled=bool(raw.get("enabled", True)),
            weight_ball_ap50=float(raw.get("weight_ball_ap50", 0.50)),
            weight_ball_ap50_95=float(raw.get("weight_ball_ap50_95", 0.30)),
            weight_ball_recall=float(raw.get("weight_ball_recall", 0.20)),
            person_ap50_guard=float(raw.get("person_ap50_guard", 0.80)),
            guard_start_epoch=int(raw.get("guard_start_epoch", 5)),
            ball_class_id=int(raw.get("ball_class_id", 0)),
            person_class_id=int(raw.get("person_class_id", 1)),
        )


def compute_ball_priority_score(
    ball_ap50: float,
    ball_ap50_95: float,
    ball_recall: float,
    person_ap50: float,
    epoch: int,
    cfg: BallCheckpointConfig,
) -> tuple[float, bool]:
    """Compute ball-priority selection score and whether the epoch passes the person guard."""
    score = (
        cfg.weight_ball_ap50 * ball_ap50
        + cfg.weight_ball_ap50_95 * ball_ap50_95
        + cfg.weight_ball_recall * ball_recall
    )
    if epoch >= cfg.guard_start_epoch and person_ap50 < cfg.person_ap50_guard:
        return float(score), False
    return float(score), True


def extract_per_class_metrics(
    validator: Any,
    ball_class_id: int = 0,
    person_class_id: int = 1,
) -> dict[str, float]:
    """Safely extract per-class (P, R, AP50, AP50-95) from an Ultralytics DetectionValidator."""
    out = {
        "ball_p": 0.0,
        "ball_r": 0.0,
        "ball_ap50": 0.0,
        "ball_ap50_95": 0.0,
        "person_p": 0.0,
        "person_r": 0.0,
        "person_ap50": 0.0,
        "person_ap50_95": 0.0,
    }
    if validator is None or not hasattr(validator, "metrics") or validator.metrics is None:
        return out

    metrics = validator.metrics
    box = getattr(metrics, "box", None)
    ap_class_index = getattr(metrics, "ap_class_index", None)
    if box is None or ap_class_index is None:
        return out

    cls_to_pos = {int(cid): pos for pos, cid in enumerate(ap_class_index)}
    for prefix, cid in (("ball", ball_class_id), ("person", person_class_id)):
        if cid in cls_to_pos:
            p, r, ap50, ap = box.class_result(cls_to_pos[cid])
            out[f"{prefix}_p"] = float(p)
            out[f"{prefix}_r"] = float(r)
            out[f"{prefix}_ap50"] = float(ap50)
            out[f"{prefix}_ap50_95"] = float(ap)
    return out


CSV_COLUMNS = [
    "epoch",
    "epoch_time_sec",
    "peak_vram_alloc_gb",
    "peak_vram_reserved_gb",
    "fitness_default",
    "ball_p",
    "ball_r",
    "ball_ap50",
    "ball_ap50_95",
    "person_p",
    "person_r",
    "person_ap50",
    "person_ap50_95",
    "ball_score",
    "passed_person_guard",
    "saved_best_ball",
]


@dataclass
class BallCheckpointCallback:
    """Stateful callback attached to Ultralytics YOLO trainer."""

    monitor_dir: Path
    weights_dir: Path
    cfg: BallCheckpointConfig = field(default_factory=BallCheckpointConfig)
    resume: bool = False
    best_ball_score: float = -1.0
    best_ball_epoch: int = -1
    max_peak_vram_alloc_gb: float = 0.0
    max_peak_vram_reserved_gb: float = 0.0
    epoch_times: list[float] = field(default_factory=list)
    train_times: list[float] = field(default_factory=list)
    val_times: list[float] = field(default_factory=list)
    _epoch_start: float = 0.0
    _train_elapsed: float = 0.0

    def __post_init__(self) -> None:
        self.monitor_dir.mkdir(parents=True, exist_ok=True)
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.monitor_dir / "ball_metrics.csv"
        self.best_ball_path = self.weights_dir / "best_ball.pt"
        if self.resume:
            self._load_existing_state_for_resume()
        elif self.csv_path.exists():
            self.csv_path.unlink()

    def _load_existing_state_for_resume(self) -> None:
        """Restore best_ball_score when resuming an interrupted run."""
        if not self.csv_path.exists():
            return
        try:
            with self.csv_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    if row.get("saved_best_ball") in ("True", "1"):
                        score = float(row.get("ball_score", -1.0))
                        ep = int(row.get("epoch", -1))
                        if score >= self.best_ball_score:
                            self.best_ball_score = score
                            self.best_ball_epoch = ep
        except Exception:  # noqa: BLE001 - safe fallback on partial CSV
            pass

    def on_train_epoch_start(self, trainer: Any) -> None:  # noqa: ARG002
        self._epoch_start = time.perf_counter()
        self._train_elapsed = 0.0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_train_epoch_end(self, trainer: Any) -> None:  # noqa: ARG002
        if self._epoch_start > 0:
            self._train_elapsed = time.perf_counter() - self._epoch_start

    def on_fit_epoch_end(self, trainer: Any) -> None:
        raw_epoch = int(getattr(trainer, "epoch", 0))
        total_epochs = getattr(trainer, "epochs", None)
        if total_epochs is not None and raw_epoch >= int(total_epochs):
            # Ignore post-training final_eval callback where trainer.epoch == trainer.epochs
            return
        epoch_num = raw_epoch + 1
        elapsed = time.perf_counter() - self._epoch_start if self._epoch_start > 0 else 0.0
        train_sec = self._train_elapsed if self._train_elapsed > 0 else elapsed
        val_sec = max(0.0, elapsed - train_sec)
        self.epoch_times.append(elapsed)
        self.train_times.append(train_sec)
        self.val_times.append(val_sec)

        alloc_gb = 0.0
        reserved_gb = 0.0
        if torch.cuda.is_available():
            alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
            reserved_gb = torch.cuda.max_memory_reserved() / (1024**3)
            self.max_peak_vram_alloc_gb = max(self.max_peak_vram_alloc_gb, alloc_gb)
            self.max_peak_vram_reserved_gb = max(self.max_peak_vram_reserved_gb, reserved_gb)

        per_cls = extract_per_class_metrics(
            getattr(trainer, "validator", None),
            ball_class_id=self.cfg.ball_class_id,
            person_class_id=self.cfg.person_class_id,
        )
        score, eligible = compute_ball_priority_score(
            ball_ap50=per_cls["ball_ap50"],
            ball_ap50_95=per_cls["ball_ap50_95"],
            ball_recall=per_cls["ball_r"],
            person_ap50=per_cls["person_ap50"],
            epoch=epoch_num,
            cfg=self.cfg,
        )

        saved_best_ball = False
        if self.cfg.enabled and eligible and score > self.best_ball_score:
            last_pt = Path(getattr(trainer, "last", self.weights_dir / "last.pt"))
            if last_pt.exists():
                self.weights_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(last_pt, self.best_ball_path)
                self.best_ball_score = score
                self.best_ball_epoch = epoch_num
                saved_best_ball = True

        fitness_val = float(getattr(trainer, "fitness", 0.0) or 0.0)
        row = {
            "epoch": epoch_num,
            "epoch_time_sec": round(elapsed, 2),
            "peak_vram_alloc_gb": round(alloc_gb, 3),
            "peak_vram_reserved_gb": round(reserved_gb, 3),
            "fitness_default": round(fitness_val, 5),
            "ball_p": round(per_cls["ball_p"], 5),
            "ball_r": round(per_cls["ball_r"], 5),
            "ball_ap50": round(per_cls["ball_ap50"], 5),
            "ball_ap50_95": round(per_cls["ball_ap50_95"], 5),
            "person_p": round(per_cls["person_p"], 5),
            "person_r": round(per_cls["person_r"], 5),
            "person_ap50": round(per_cls["person_ap50"], 5),
            "person_ap50_95": round(per_cls["person_ap50_95"], 5),
            "ball_score": round(score, 5),
            "passed_person_guard": eligible,
            "saved_best_ball": saved_best_ball,
        }

        write_header = not self.csv_path.exists()
        with self.csv_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        tag = " *NEW BEST_BALL*" if saved_best_ball else ""
        print(
            f"[BallMonitor Ep {epoch_num:03d}] "
            f"ball(AP50={per_cls['ball_ap50']:.4f}, AP50-95={per_cls['ball_ap50_95']:.4f}, R={per_cls['ball_r']:.4f}, P={per_cls['ball_p']:.4f}) | "
            f"person(AP50={per_cls['person_ap50']:.4f}) | score={score:.4f} | "
            f"VRAM={reserved_gb:.2f}GB | {elapsed:.1f}s{tag}"
        )

    def on_train_end(self, trainer: Any) -> None:  # noqa: ARG002
        if self.best_ball_path.exists():
            try:
                from ultralytics.utils.torch_utils import strip_optimizer

                strip_optimizer(self.best_ball_path)
            except Exception:  # noqa: BLE001 - keeping unstripped weight is still valid
                pass

    def attach(self, model: Any) -> None:
        model.add_callback("on_train_epoch_start", self.on_train_epoch_start)
        model.add_callback("on_train_epoch_end", self.on_train_epoch_end)
        model.add_callback("on_fit_epoch_end", self.on_fit_epoch_end)
        model.add_callback("on_train_end", self.on_train_end)
