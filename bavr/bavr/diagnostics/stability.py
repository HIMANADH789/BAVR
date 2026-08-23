"""Stability diagnostics for BAVR recurrence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from bavr.core.types import Trajectory


@dataclass
class StabilityMetrics:
    """Stability metrics from a trajectory."""
    divergence_detected: bool = False
    nan_detected: bool = False
    inf_detected: bool = False
    oscillation_detected: bool = False
    state_collapse_detected: bool = False
    correction_explosion_detected: bool = False
    max_state_norm: float = 0.0
    min_cosine_similarity: float = 1.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "divergence": self.divergence_detected,
            "nan": self.nan_detected,
            "inf": self.inf_detected,
            "oscillation": self.oscillation_detected,
            "state_collapse": self.state_collapse_detected,
            "correction_explosion": self.correction_explosion_detected,
            "max_state_norm": self.max_state_norm,
            "min_cosine_similarity": self.min_cosine_similarity,
        }


class StabilityMonitor:
    """Monitors stability across BAVR recurrence steps."""

    def __init__(
        self,
        norm_threshold: float = 100.0,
        cosine_oscillation_threshold: float = -0.5,
        state_collapse_threshold: float = 0.01,
        correction_explosion_threshold: float = 100.0,
    ):
        self.norm_threshold = norm_threshold
        self.cosine_oscillation_threshold = cosine_oscillation_threshold
        self.state_collapse_threshold = state_collapse_threshold
        self.correction_explosion_threshold = correction_explosion_threshold

    def analyze(self, trajectory: Trajectory) -> StabilityMetrics:
        """Analyze a trajectory for stability issues."""
        metrics = StabilityMetrics()

        # Check NaN/Inf
        for state in trajectory.states:
            if torch.isnan(state.hidden).any():
                metrics.nan_detected = True
            if torch.isinf(state.hidden).any():
                metrics.inf_detected = True

        # Divergence: max state norm
        norms = [s.hidden.norm().item() for s in trajectory.states]
        metrics.max_state_norm = max(norms) if norms else 0.0
        metrics.divergence_detected = metrics.max_state_norm > self.norm_threshold

        # Oscillation: cosine similarity of consecutive state deltas
        if len(trajectory.states) >= 3:
            cosines = []
            for i in range(len(trajectory.states) - 2):
                v_k = (trajectory.states[i + 1].hidden - trajectory.states[i].hidden).flatten()
                v_k1 = (trajectory.states[i + 2].hidden - trajectory.states[i + 1].hidden).flatten()
                if v_k.norm() > 1e-8 and v_k1.norm() > 1e-8:
                    cos = torch.nn.functional.cosine_similarity(v_k.unsqueeze(0), v_k1.unsqueeze(0))
                    cosines.append(cos.item())
            if cosines:
                metrics.min_cosine_similarity = min(cosines)
                metrics.oscillation_detected = metrics.min_cosine_similarity < self.cosine_oscillation_threshold

        # State collapse: pairwise diversity of final state
        if trajectory.states:
            H = trajectory.states[-1].hidden
            if H.ndim == 2 and H.shape[0] >= 2:
                H_norm = torch.nn.functional.normalize(H, dim=-1)
                sim = H_norm @ H_norm.T
                mask = ~torch.eye(H.shape[0], dtype=torch.bool, device=sim.device)
                mean_sim = sim[mask].mean().item()
                metrics.state_collapse_detected = mean_sim > (1.0 - self.state_collapse_threshold)

        # Correction explosion
        for c in trajectory.transported_corrections:
            if c is not None:
                if c.norm().item() > self.correction_explosion_threshold:
                    metrics.correction_explosion_detected = True
                    break

        return metrics
