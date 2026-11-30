"""Crash-safe training runner for YOLO26 on Local (RTX 4060 8 GB) and Google Colab.

Handles:
    - Portable config merging (run config + hardware profile + CLI overrides)
    - Local `YOLO_CONFIG_DIR` isolation (avoids AppData WinError 5 permission errors)
    - System RAM & GPU VRAM pre-checks before launching training
    - E3 P2 backbone transfer logging (`Transferred X/Y items` + backbone `0..10` ratio)
    - `--preflight` (1 epoch on fraction=0.1 to measure VRAM & full-epoch ETA)
    - `--pilot` (short subset run for rapid candidate screening)
    - `--resume` (seamless crash recovery from `weights/last.pt`)
    - Standard `experiments/runs/<run_name>/{monitor/, val_eval/, weights/}` organization
"""

from __future__ import annotations

import gc
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import psutil
import torch
import yaml

from src.data.prepare import write_runtime_data_yaml
from src.training.callbacks import BallCheckpointCallback, BallCheckpointConfig
from src.utils.paths import ProjectPaths, load_yaml_config, resolve_config_path


def configure_ultralytics_env(modeling_root: Path) -> Path:
    """Point YOLO_CONFIG_DIR inside `modeling/.ultralytics` so AppData permissions never crash runs."""
    cfg_dir = (modeling_root / ".ultralytics").resolve()
    cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(cfg_dir)
    return cfg_dir


def resolve_hardware_profile_path(profile: str, modeling_root: Path) -> Path:
    """Resolve `local` / `colab` shortcut or explicit YAML path."""
    shortcuts = {
        "local": "configs/hardware/local_rtx4060.yaml",
        "local_rtx4060": "configs/hardware/local_rtx4060.yaml",
        "colab": "configs/hardware/colab.yaml",
    }
    rel = shortcuts.get(profile.lower(), profile)
    return resolve_config_path(rel, default_rel=rel, modeling_root=modeling_root)


def merge_training_configs(
    run_cfg: dict[str, Any],
    hw_cfg: dict[str, Any],
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge experiment YAML, hardware profile YAML, and CLI overrides without mutating inputs."""
    merged = {
        "run_name": str(run_cfg["run_name"]),
        "experiment_id": str(run_cfg.get("experiment_id", "")),
        "model_tier": str(run_cfg.get("model_tier", "yolo26n")),
        "description": str(run_cfg.get("description", "")),
        "data_yaml": str(run_cfg["data_yaml"]),
        "image_tags_csv": str(run_cfg.get("image_tags_csv", "experiments/eda/image_tags.csv")),
        "model": dict(run_cfg["model"]),
        "train": dict(run_cfg["train"]),
        "ball_checkpoint": dict(run_cfg.get("ball_checkpoint", {})),
        "eval": dict(run_cfg.get("eval", {})),
        "hardware": {
            "profile_name": str(hw_cfg.get("profile_name", "custom")),
            "min_free_ram_gb": float(hw_cfg.get("min_free_ram_gb", 4.0)),
            "max_safe_vram_gb": float(hw_cfg.get("max_safe_vram_gb", 6.8)),
        },
    }

    # Inject hardware defaults into train kwargs
    train_cfg = merged["train"]
    train_cfg["device"] = hw_cfg.get("device", 0)
    train_cfg["amp"] = bool(hw_cfg.get("amp", True))
    train_cfg["workers"] = int(hw_cfg.get("workers", 2))
    train_cfg["cache"] = hw_cfg.get("cache", False)
    train_cfg["nbs"] = int(hw_cfg.get("nbs", 64))

    # Lookup deterministic micro-batch from hardware profile batch_map
    imgsz = int(train_cfg["imgsz"])
    tier = merged["model_tier"]
    batch_map = hw_cfg.get("batch_map", {})
    tier_map = batch_map.get(tier, {})
    batch_val = tier_map.get(imgsz, tier_map.get(str(imgsz), 4))
    train_cfg["batch"] = int(batch_val)

    # Apply explicit CLI overrides
    if overrides:
        if overrides.get("run_name"):
            merged["run_name"] = str(overrides["run_name"])
        for key in ("epochs", "batch", "workers", "imgsz", "fraction", "patience", "save_period", "seed", "device", "nbs"):
            if overrides.get(key) is not None:
                train_cfg[key] = overrides[key]
        if overrides.get("amp") is not None:
            train_cfg["amp"] = bool(overrides["amp"])
        if overrides.get("optimizer") is not None:
            train_cfg["optimizer"] = str(overrides["optimizer"])

    return merged


def collect_system_health() -> dict[str, Any]:
    """Snapshot CPU/RAM/GPU runtime stats for pre-flight crash checks & `run_env.json`."""
    mem = psutil.virtual_memory()
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_available_gb": round(mem.available / (1024**3), 2),
        "gpu_name": None,
        "gpu_vram_total_gb": 0.0,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_total_gb"] = round(props.total_memory / (1024**3), 2)
    return info


def _resolve_model_source(spec: str, paths: ProjectPaths) -> str:
    """Resolve local weight path if it looks like a repo-relative file, else return Ultralytics spec."""
    raw = str(spec).strip()
    if raw.endswith(".yaml") and "/" not in raw and "\\" not in raw:
        return raw  # Built-in Ultralytics model YAML such as `yolo26n-p2.yaml`
    candidate = paths.resolve(raw)
    if candidate.exists():
        return str(candidate)
    # If pointing to `models/pretrained/<name>.pt` that doesn't exist yet, fall back to Ultralytics name or raise clearly
    return str(candidate)


def _compute_backbone_transfer_stats(target_model: Any, weights_path: Path) -> dict[str, Any]:
    """Measure exact key+shape transfer overlap (total & backbone layers 0..10) before `.load()`."""
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    src_model = ckpt.get("ema") or ckpt.get("model")
    if src_model is None:
        return {"matched_total": 0, "target_total": 0, "backbone_matched": 0, "backbone_total": 0}

    src_sd = src_model.float().state_dict()
    tgt_sd = target_model.state_dict()
    matched_total = sum(1 for k, v in tgt_sd.items() if k in src_sd and src_sd[k].shape == v.shape)
    backbone_keys = [k for k in tgt_sd if k.startswith("model.") and k.split(".")[1].isdigit() and int(k.split(".")[1]) <= 10]
    backbone_matched = sum(1 for k in backbone_keys if k in src_sd and src_sd[k].shape == tgt_sd[k].shape)
    return {
        "matched_total": matched_total,
        "target_total": len(tgt_sd),
        "backbone_matched": backbone_matched,
        "backbone_total": len(backbone_keys),
    }


def _sync_monitor_artifacts(run_dir: Path, monitor_dir: Path) -> None:
    """Copy Ultralytics summary logs/plots into `monitor/` while keeping root copies for `--resume`."""
    monitor_dir.mkdir(parents=True, exist_ok=True)
    for pattern in ("args.yaml", "results.csv", "results.png", "Box*.png", "confusion_matrix*.png", "labels*.jpg"):
        for src in run_dir.glob(pattern):
            if src.is_file():
                shutil.copy2(src, monitor_dir / src.name)


def _build_windows_safe_trainer_cls() -> Any:
    """Return a DetectionTrainer subclass that keeps full `workers` for train
    while forcing `workers=0` for validation & final_eval on Windows.

    Why: Ultralytics' default `DetectionTrainer.get_dataloader` multiplies
    `workers * 2` for `mode == 'val'`, spawning `3 * workers` Python/CUDA
    processes simultaneously on Windows and triggering `WinError 1455` pagefile
    crashes / DataLoader deadlocks. Keeping val single-process eliminates the
    memory spike while preserving full multi-worker training throughput.
    """
    from ultralytics.models.yolo.detect.train import DetectionTrainer

    class WindowsSafeDetectionTrainer(DetectionTrainer):
        def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train"):
            if sys.platform == "win32" and mode == "val":
                orig_workers = self.args.workers
                self.args.workers = 0
                try:
                    return super().get_dataloader(dataset_path, batch_size=batch_size, rank=rank, mode=mode)
                finally:
                    self.args.workers = orig_workers
            return super().get_dataloader(dataset_path, batch_size=batch_size, rank=rank, mode=mode)

        def final_eval(self):
            if sys.platform == "win32" and getattr(self, "validator", None) is not None:
                self.validator.args.workers = 0
            return super().final_eval()

    return WindowsSafeDetectionTrainer


def compute_safe_windows_workers(
    requested_workers: int,
    ram_available_gb: float,
    min_free_ram_gb: float = 3.5,
    is_windows: bool | None = None,
) -> tuple[int, str | None]:
    """Adapt train DataLoader workers cleanly to available Windows RAM.

    Since `WindowsSafeDetectionTrainer` caps val workers to 0 on Windows,
    only `train` workers commit CUDA DLL memory:
      - `ram_available_gb >= 6.0 GB` (IDE closed / rebooted): up to 4 workers (max throughput)
      - `min_free_ram_gb <= ram < 6.0 GB`: cap at 2 workers
      - `ram < min_free_ram_gb`: cap at 0 workers (guaranteed zero paging crash)
    """
    win = (sys.platform == "win32") if is_windows is None else is_windows
    if not win or requested_workers <= 0:
        return max(0, requested_workers), None

    if ram_available_gb < min_free_ram_gb:
        return (
            0,
            f"Windows low free RAM ({ram_available_gb:.2f} GB < {min_free_ram_gb:.1f} GB): "
            f"auto-clamping train workers {requested_workers} -> 0 (val=0) to prevent WinError 1455.",
        )
    if ram_available_gb < 6.0 and requested_workers > 2:
        return (
            2,
            f"Windows moderate free RAM ({ram_available_gb:.2f} GB < 6.0 GB): "
            f"auto-stepping train workers {requested_workers} -> 2 (val=0). Close IDE/browser for full workers=4.",
        )
    if requested_workers > 4:
        return (
            4,
            f"Windows 16 GB safety cap: stepping train workers {requested_workers} -> 4 (val=0).",
        )
    return requested_workers, None


def run_training(
    merged_cfg: dict[str, Any],
    paths: ProjectPaths,
    resume: bool = False,
    preflight: bool = False,
    pilot: bool = False,
) -> dict[str, Any]:
    """Execute training (or preflight/pilot/resume) with full crash guards and ball checkpointing."""
    configure_ultralytics_env(paths.modeling_root)
    import ultralytics
    from ultralytics import YOLO

    run_name = merged_cfg["run_name"]
    if preflight and not run_name.endswith("_preflight"):
        run_name = f"{run_name}_preflight"
    elif pilot and not run_name.endswith("_pilot"):
        run_name = f"{run_name}_pilot"

    runs_root = paths.resolve("experiments/runs")
    runs_root.mkdir(parents=True, exist_ok=True)
    ultralytics.settings.update({"runs_dir": str(runs_root)})
    run_dir = runs_root / run_name
    monitor_dir = run_dir / "monitor"
    val_eval_dir = run_dir / "val_eval"
    weights_dir = run_dir / "weights"
    for d in (monitor_dir, val_eval_dir, weights_dir):
        d.mkdir(parents=True, exist_ok=True)

    sys_info = collect_system_health()
    sys_info["ultralytics"] = ultralytics.__version__

    # Crash prevention pre-check + Adaptive Windows RAM -> train workers guard
    min_ram = float(merged_cfg["hardware"]["min_free_ram_gb"])
    train_kwargs = dict(merged_cfg["train"])
    requested_workers = int(train_kwargs.get("workers", 0))
    safe_workers, guard_msg = compute_safe_windows_workers(
        requested_workers=requested_workers,
        ram_available_gb=float(sys_info["ram_available_gb"]),
        min_free_ram_gb=min_ram,
    )
    if guard_msg:
        print(f"[SAFETY GUARD] {guard_msg}")
    train_kwargs["workers"] = safe_workers
    merged_cfg["train"]["workers"] = safe_workers

    val_workers_note = "val=0 (WindowsSafe)" if sys.platform == "win32" else f"val={safe_workers * 2}"
    print("================ PRE-TRAIN SYSTEM CHECK ================")
    print(f"Profile          : {merged_cfg['hardware']['profile_name']}")
    print(f"GPU              : {sys_info['gpu_name']} ({sys_info['gpu_vram_total_gb']} GB VRAM)")
    print(f"System RAM       : {sys_info['ram_available_gb']} GB free / {sys_info['ram_total_gb']} GB total")
    print(f"PyTorch / Ultra  : {sys_info['torch']} / ultralytics {sys_info['ultralytics']}")
    print(
        f"Run Config       : {run_name} | imgsz={train_kwargs['imgsz']} | "
        f"batch={train_kwargs['batch']} | nbs={train_kwargs['nbs']} | "
        f"workers={train_kwargs['workers']} ({val_workers_note}) | amp={train_kwargs['amp']}"
    )
    if sys_info["ram_available_gb"] < min_ram:
        print(
            f"[WARNING] Available RAM ({sys_info['ram_available_gb']} GB) < recommended {min_ram} GB. "
            "Close IDE/browser or reboot before full training."
        )
    print("========================================================")

    # Build runtime data.yaml resolved to current environment (Local Windows or Colab)
    base_data_yaml = paths.resolve(merged_cfg["data_yaml"])
    runtime_data_yaml = write_runtime_data_yaml(
        base_data_yaml=base_data_yaml,
        paths=paths,
        output_yaml=monitor_dir / "runtime_data.yaml",
    )

    if preflight:
        train_kwargs["epochs"] = 1
        train_kwargs.setdefault("fraction", 0.1)
        train_kwargs["save_period"] = -1
        train_kwargs["plots"] = False
    elif pilot:
        train_kwargs["epochs"] = min(int(train_kwargs.get("epochs", 20)), 20)
        train_kwargs.setdefault("fraction", 0.25)

    # Save resolved config snapshot for 100% reproducibility
    (monitor_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {**merged_cfg, "effective_run_name": run_name, "effective_train_kwargs": train_kwargs},
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    transfer_stats: dict[str, Any] | None = None
    last_ckpt = weights_dir / "last.pt"

    if resume:
        if not last_ckpt.exists():
            raise FileNotFoundError(f"Cannot resume: checkpoint not found at {last_ckpt}")
        ckpt_probe = torch.load(str(last_ckpt), map_location="cpu", weights_only=False)
        if ckpt_probe.get("optimizer") is None or int(ckpt_probe.get("epoch", -1)) < 0:
            raise RuntimeError(
                f"Checkpoint {last_ckpt} is already completed (optimizer stripped, epoch={ckpt_probe.get('epoch')}). "
                "Nothing to resume — omit `--resume` to start a new run or extend training from `best_ball.pt`."
            )
        del ckpt_probe
        print(f"[Resume] Loading incomplete checkpoint: {last_ckpt}")
        model = YOLO(str(last_ckpt))
    else:
        cfg_or_weights = _resolve_model_source(merged_cfg["model"]["cfg_or_weights"], paths)
        pretrained_spec = merged_cfg["model"].get("pretrained_weights")
        if not cfg_or_weights.endswith(".yaml") and not Path(cfg_or_weights).exists():
            raise FileNotFoundError(
                f"Pretrained weights not found: {cfg_or_weights}. "
                "Download weights into `modeling/models/pretrained/` first."
            )
        model = YOLO(cfg_or_weights)
        if pretrained_spec:
            pretrained_path = Path(_resolve_model_source(pretrained_spec, paths))
            if not pretrained_path.exists():
                raise FileNotFoundError(f"Pretrained transfer weights not found: {pretrained_path}")
            transfer_stats = _compute_backbone_transfer_stats(model.model, pretrained_path)
            print(
                f"[Transfer] {pretrained_path.name} -> {merged_cfg['model']['cfg_or_weights']}: "
                f"total={transfer_stats['matched_total']}/{transfer_stats['target_total']} tensors, "
                f"backbone(0..10)={transfer_stats['backbone_matched']}/{transfer_stats['backbone_total']} tensors"
            )
            model = model.load(str(pretrained_path))

    # Attach ball-priority checkpoint & VRAM monitoring callback
    ball_cb = BallCheckpointCallback(
        monitor_dir=monitor_dir,
        weights_dir=weights_dir,
        cfg=BallCheckpointConfig.from_dict(merged_cfg.get("ball_checkpoint")),
        resume=resume,
    )
    ball_cb.attach(model)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    trainer_cls = _build_windows_safe_trainer_cls() if sys.platform == "win32" else None
    t_start = time.perf_counter()
    try:
        if resume:
            model.train(
                trainer=trainer_cls,
                resume=True,
                workers=train_kwargs["workers"],
                device=train_kwargs["device"],
            )
        else:
            model.train(
                trainer=trainer_cls,
                data=str(runtime_data_yaml),
                project=str(runs_root),
                name=run_name,
                exist_ok=True,
                **train_kwargs,
            )
    except torch.OutOfMemoryError as oom_exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise RuntimeError(
            f"CUDA Out-Of-Memory during '{run_name}' (imgsz={train_kwargs['imgsz']}, batch={train_kwargs['batch']}). "
            f"Reduce `--batch` by half (e.g. --batch {max(1, int(train_kwargs['batch']) // 2)}); `nbs={train_kwargs['nbs']}` "
            "will automatically increase gradient accumulation to preserve effective batch size."
        ) from oom_exc
    finally:
        # Release trainer + DataLoader worker processes promptly before GC
        if "model" in locals():
            if getattr(model, "trainer", None) is not None:
                model.trainer = None
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_elapsed = time.perf_counter() - t_start
    _sync_monitor_artifacts(run_dir=run_dir, monitor_dir=monitor_dir)

    avg_epoch_sec = sum(ball_cb.epoch_times) / len(ball_cb.epoch_times) if ball_cb.epoch_times else total_elapsed
    # Separate train time (scales with 1/fraction) from full-val time (constant regardless of fraction).
    # Prefer epoch 2+ steady-state train time when >1 epoch ran to avoid Epoch-1 cold-cache skew.
    train_samples = ball_cb.train_times[1:] if len(ball_cb.train_times) > 1 else ball_cb.train_times
    avg_train_sec = sum(train_samples) / len(train_samples) if train_samples else avg_epoch_sec
    avg_val_sec = sum(ball_cb.val_times) / len(ball_cb.val_times) if ball_cb.val_times else 0.0
    frac = float(train_kwargs.get("fraction", 1.0))
    est_full_epoch_sec = (avg_train_sec / frac) + avg_val_sec if frac > 0 else avg_epoch_sec
    target_epochs = int(merged_cfg["train"].get("epochs", 80))
    vram_margin_gb = sys_info["gpu_vram_total_gb"] - ball_cb.max_peak_vram_reserved_gb

    run_summary = {
        "run_name": run_name,
        "experiment_id": merged_cfg["experiment_id"],
        "mode": "preflight" if preflight else ("pilot" if pilot else ("resume" if resume else "train")),
        "system": sys_info,
        "effective_train_kwargs": train_kwargs,
        "transfer_stats": transfer_stats,
        "timing": {
            "total_elapsed_sec": round(total_elapsed, 2),
            "avg_epoch_sec": round(avg_epoch_sec, 2),
            "steady_train_sec": round(avg_train_sec, 2),
            "avg_val_sec": round(avg_val_sec, 2),
            "estimated_full_epoch_sec": round(est_full_epoch_sec, 1),
            "target_epochs": target_epochs,
            "estimated_full_run_hours": round((est_full_epoch_sec * target_epochs) / 3600.0, 2),
        },
        "vram": {
            "peak_allocated_gb": round(ball_cb.max_peak_vram_alloc_gb, 3),
            "peak_reserved_gb": round(ball_cb.max_peak_vram_reserved_gb, 3),
            "total_vram_gb": sys_info["gpu_vram_total_gb"],
            "safety_margin_gb": round(vram_margin_gb, 3),
            "within_safe_ceiling": ball_cb.max_peak_vram_reserved_gb <= merged_cfg["hardware"]["max_safe_vram_gb"],
        },
        "checkpoints": {
            "best_default": (weights_dir / "best.pt").exists(),
            "best_ball": (weights_dir / "best_ball.pt").exists(),
            "last": (weights_dir / "last.pt").exists(),
            "best_ball_epoch": ball_cb.best_ball_epoch,
            "best_ball_score": round(ball_cb.best_ball_score, 5),
        },
    }

    (monitor_dir / "run_env.json").write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n================ TRAINING RUN SUMMARY ================")
    print(f"Run dir              : {run_dir}")
    print(f"Total elapsed        : {total_elapsed:.1f}s (avg {avg_epoch_sec:.1f}s/ep)")
    if frac < 1.0:
        print(
            f"Est. full 1 epoch    : ~{est_full_epoch_sec/60.0:.2f} min "
            f"(~{run_summary['timing']['estimated_full_run_hours']:.2f} hrs for {target_epochs} epochs)"
        )
    print(
        f"Peak VRAM (reserved) : {ball_cb.max_peak_vram_reserved_gb:.2f} / {sys_info['gpu_vram_total_gb']:.2f} GB "
        f"(margin={vram_margin_gb:.2f} GB, safe={run_summary['vram']['within_safe_ceiling']})"
    )
    print(f"Best Ball Checkpoint : epoch {ball_cb.best_ball_epoch} (ball_score={ball_cb.best_ball_score:.4f}) -> {weights_dir / 'best_ball.pt'}")
    print("======================================================")
    return run_summary
