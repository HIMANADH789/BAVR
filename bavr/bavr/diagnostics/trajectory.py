"""Convergence diagnostics for BAVR recurrence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from bavr.core.types import Trajectory


@dataclass
class ConvergenceMetrics:
    """Scalar convergence metrics from a trajectory."""
    residual_trajectory: list[float] = field(default_factory=list)
    state_delta_trajectory: list[float] = field(default_factory=list)
    correction_norm_trajectory: list[float] = field(default_factory=list)
    acceptance_iteration: int | None = None
    mean_residual: float = 0.0
    final_residual: float = 0.0
    max_residual: float = 0.0
    converged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_residual": self.mean_residual,
            "final_residual": self.final_residual,
            "max_residual": self.max_residual,
            "acceptance_iteration": self.acceptance_iteration,
            "converged": self.converged,
            "num_steps": len(self.residual_trajectory),
        }


class ConvergenceMonitor:
    """Monitors convergence across BAVR recurrence steps."""

    def __init__(self, residual_tolerance: float = 1e-6):
        self.residual_tolerance = residual_tolerance

    def analyze(self, trajectory: Trajectory) -> ConvergenceMetrics:
        """Analyze a trajectory for convergence."""
        metrics = ConvergenceMetrics()

        # Residual trajectory
        for disc in trajectory.discrepancies:
            r = disc.values.sum().item()
            metrics.residual_trajectory.append(r)

        # State delta trajectory
        for i in range(len(trajectory.states) - 1):
            h_k = trajectory.states[i].hidden
            h_k1 = trajectory.states[i + 1].hidden
            delta = (h_k1 - h_k).norm().item()
            metrics.state_delta_trajectory.append(delta)

        # Correction norms
        for c in trajectory.transported_corrections:
            if c is not None:
                metrics.correction_norm_trajectory.append(c.norm().item())

        # Compute summary
        if metrics.residual_trajectory:
            metrics.mean_residual = sum(metrics.residual_trajectory) / len(metrics.residual_trajectory)
            metrics.final_residual = metrics.residual_trajectory[-1]
            metrics.max_residual = max(metrics.residual_trajectory)

        # Acceptance iteration
        for i, accepted in enumerate(trajectory.accepted_flags):
            if accepted:
                metrics.acceptance_iteration = i + 1
                break

        metrics.converged = metrics.acceptance_iteration is not None

        return metrics
