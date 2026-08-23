"""Reproducibility utilities for BAVR experiments."""

from __future__ import annotations

import os
import random
import sys
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class ExperimentMetadata:
    """Records environment and configuration for reproducibility."""
    seed: int = 0
    python_version: str = ""
    pytorch_version: str = ""
    cuda_available: bool = False
    cuda_version: str | None = None
    device: str = "cpu"
    deterministic: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def current(cls, seed: int = 0, deterministic: bool = False) -> ExperimentMetadata:
        """Create metadata from the current environment."""
        return cls(
            seed=seed,
            python_version=sys.version,
            pytorch_version=torch.__version__,
            cuda_available=torch.cuda.is_available(),
            cuda_version=torch.version.cuda,
            deterministic=deterministic,
        )


def seed_everything(seed: int, *, deterministic: bool = False) -> ExperimentMetadata:
    """Set random seeds across all relevant libraries.

    Args:
        seed:          The random seed.
        deterministic: If True, enable PyTorch deterministic algorithms.

    Returns:
        ExperimentMetadata recording the environment.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False

    return ExperimentMetadata.current(seed=seed, deterministic=deterministic)
