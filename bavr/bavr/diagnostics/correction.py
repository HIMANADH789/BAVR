"""Correction diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from bavr.core.types import Trajectory


@dataclass
class CorrectionMetrics:
    """Correction pipeline metrics."""
    seed_norms: list[float] = field(default_factory=list)
    transported_norms: list[float] = field(default_factory=list)
    efficiency_scores: list[float] = field(default_factory=list)
    mean_seed_norm: float = 0.0
    mean_transported_norm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_seed_norm": self.mean_seed_norm,
            "mean_transported_norm": self.mean_transported_norm,
            "num_steps": len(self.seed_norms),
        }


class CorrectionDiagnostics:
    """Diagnoses the correction pipeline."""

    def analyze(self, trajectory: Trajectory) -> CorrectionMetrics:
        """Analyze correction behavior in a trajectory."""
        metrics = CorrectionMetrics()

        for c_seed in trajectory.correction_seeds:
            if c_seed is not None:
                metrics.seed_norms.append(c_seed.norm().item())

        for c_trans in trajectory.transported_corrections:
            if c_trans is not None:
                metrics.transported_norms.append(c_trans.norm().item())

        # Efficiency: improvement per correction magnitude
        for i in range(len(trajectory.discrepancies) - 1):
            j_k = trajectory.discrepancies[i].values.sum().item()
            j_k1 = trajectory.discrepancies[i + 1].values.sum().item()
            c = trajectory.transported_corrections[i]
            if c is not None:
                c_norm = c.norm().item()
                if c_norm > 1e-8:
                    metrics.efficiency_scores.append((j_k - j_k1) / c_norm)

        if metrics.seed_norms:
            metrics.mean_seed_norm = sum(metrics.seed_norms) / len(metrics.seed_norms)
        if metrics.transported_norms:
            metrics.mean_transported_norm = sum(metrics.transported_norms) / len(metrics.transported_norms)

        return metrics
