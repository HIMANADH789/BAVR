"""Checkpointing utilities for BAVR."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    path: str | Path,
    engine: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    config: Any | None = None,
    epoch: int = 0,
    global_step: int = 0,
    seed: int = 0,
    metrics: dict[str, Any] | None = None,
) -> None:
    """Save a complete checkpoint.

    Args:
        path:        File path for the checkpoint.
        engine:      The BAVR engine.
        optimizer:   Optional optimizer state.
        scheduler:   Optional scheduler state.
        config:      Optional BAVRConfig.
        epoch:       Current epoch.
        global_step: Global training step.
        seed:        Random seed used.
        metrics:     Optional metrics dict.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": engine.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "seed": seed,
        "metrics": metrics or {},
    }

    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    if scheduler is not None and hasattr(scheduler, "state_dict"):
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()

    if config is not None:
        if hasattr(config, "to_dict"):
            checkpoint["config"] = config.to_dict()
        else:
            checkpoint["config"] = config

    torch.save(checkpoint, str(path))

    # Also save config as JSON for inspectability
    config_path = path.with_suffix(".config.json")
    if config is not None and hasattr(config, "to_dict"):
        with open(config_path, "w") as f:
            json.dump(config.to_dict(), f, indent=2)


def load_checkpoint(
    path: str | Path,
    engine: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint.

    Args:
        path:      File path of the checkpoint.
        engine:    The BAVR engine to load weights into.
        optimizer: Optional optimizer to restore state.
        scheduler: Optional scheduler to restore state.
        device:    Device to load tensors to.

    Returns:
        Checkpoint metadata dict.
    """
    checkpoint = torch.load(str(path), map_location=device, weights_only=False)

    engine.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return {
        "epoch": checkpoint.get("epoch", 0),
        "global_step": checkpoint.get("global_step", 0),
        "seed": checkpoint.get("seed", 0),
        "metrics": checkpoint.get("metrics", {}),
        "config": checkpoint.get("config"),
    }
