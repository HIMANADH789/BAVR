"""Responsibility diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from bavr.core.types import Trajectory


@dataclass
class ResponsibilityMetrics:
    """Responsibility distribution metrics."""
    entropy_trajectory: list[float] = field(default_factory=list)
    effective_num_units_trajectory: list[float] = field(default_factory=list)
    max_responsibility_trajectory: list[float] = field(default_factory=list)
    min_responsibility_trajectory: list[float] = field(default_factory=list)
    mean_entropy: float = 0.0
    collapse_detected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_entropy": self.mean_entropy,
            "collapse_detected": self.collapse_detected,
            "num_steps": len(self.entropy_trajectory),
        }


class ResponsibilityDiagnostics:
    """Diagnoses responsibility distribution across steps."""

    def __init__(self, entropy_threshold: float = 0.1):
        self.entropy_threshold = entropy_threshold

    def analyze(self, trajectory: Trajectory) -> ResponsibilityMetrics:
        """Analyze responsibility distributions in a trajectory."""
        metrics = ResponsibilityMetrics()

        for attr in trajectory.responsibilities:
            if attr is None:
                continue
            r = attr.node_scores
            if r.ndim > 1:
                r = r[0]  # Take first batch

            # Entropy
            eps = 1e-8
            log_r = torch.log(r + eps)
            entropy = -(r * log_r).sum().item()
            metrics.entropy_trajectory.append(entropy)

            # Effective number of units
            N_eff = torch.exp(torch.tensor(entropy)).item()
            metrics.effective_num_units_trajectory.append(N_eff)

            # Max/min
            metrics.max_responsibility_trajectory.append(r.max().item())
            metrics.min_responsibility_trajectory.append(r.min().item())

        if metrics.entropy_trajectory:
            metrics.mean_entropy = sum(metrics.entropy_trajectory) / len(metrics.entropy_trajectory)
            metrics.collapse_detected = metrics.mean_entropy < self.entropy_threshold

        return metrics
