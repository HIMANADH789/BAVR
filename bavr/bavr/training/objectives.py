"""BAVR training objectives and loss computation.

Implements a configurable composite loss:

    L = λ_v L_violation + λ_p L_progress + λ_e L_efficiency
        + λ_s L_stability + λ_d L_diversity

Each term is optional and controlled by explicit weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from bavr.config.schema import LossWeights
from bavr.core.types import Trajectory, BAVRState


@dataclass
class LossOutput:
    """Output of loss computation."""
    total: torch.Tensor
    violation: torch.Tensor | None = None
    progress: torch.Tensor | None = None
    efficiency: torch.Tensor | None = None
    stability: torch.Tensor | None = None
    diversity: torch.Tensor | None = None

    def to_dict(self) -> dict[str, float]:
        """Convert to scalar dict for logging."""
        d: dict[str, float] = {"loss_total": self.total.item()}
        for name in ["violation", "progress", "efficiency", "stability", "diversity"]:
            val = getattr(self, name)
            if val is not None:
                d[f"loss_{name}"] = val.item()
        return d


class BAVRLoss:
    """Computes individual loss terms for BAVR training."""

    def __init__(self, weights: LossWeights | None = None, epsilon: float = 1e-8):
        self.weights = weights or LossWeights()
        self.epsilon = epsilon

    def violation_loss(self, trajectory: Trajectory, protocol_fn: Any = None) -> torch.Tensor:
        """Compute protocol violation loss.

        L_violation = weighted average of J_k across unrolled recurrences.

        Uses the differentiable protocol objective if protocol_fn is provided,
        otherwise falls back to discrepancy magnitudes (detached).

        Args:
            trajectory: The unrolled trajectory.
            protocol_fn: Optional callable(provisional_hidden) -> scalar objective.
        """
        if not trajectory.provisional_states and not trajectory.discrepancies:
            return torch.tensor(0.0)

        # Prefer differentiable protocol objective on provisional states
        if protocol_fn is not None and trajectory.provisional_states:
            total = torch.tensor(0.0)
            count = 0
            for h_hat in trajectory.provisional_states:
                obj = protocol_fn(h_hat)
                total = total + obj
                count += 1
            return total / max(count, 1)

        # Fallback: detached discrepancy magnitudes
        total = torch.tensor(0.0)
        count = 0
        for disc in trajectory.discrepancies:
            total = total + disc.values.sum()
            count += 1

        return total / max(count, 1)

    def progress_loss(self, trajectory: Trajectory, protocol_fn: Any = None) -> torch.Tensor:
        """Compute progress loss.

        L_progress = mean[max(0, J_{k+1} - J_k + margin)]

        Encourages reduction in discrepancy across steps.
        """
        if len(trajectory.discrepancies) < 2:
            return torch.tensor(0.0)

        m = self.weights.progress_margin
        total = torch.tensor(0.0)
        count = 0

        for i in range(len(trajectory.discrepancies) - 1):
            j_k = trajectory.discrepancies[i].values.sum()
            j_k1 = trajectory.discrepancies[i + 1].values.sum()
            total = total + torch.relu(j_k1 - j_k + m)
            count += 1

        return total / max(count, 1)

    def efficiency_loss(self, trajectory: Trajectory) -> torch.Tensor:
        """Compute correction efficiency loss.

        L_eff = -improvement / (movement + eps)

        Negative to encourage high improvement per unit of state movement.
        """
        if len(trajectory.discrepancies) < 2 or len(trajectory.states) < 2:
            return torch.tensor(0.0)

        improvements = []
        for i in range(len(trajectory.discrepancies) - 1):
            j_k = trajectory.discrepancies[i].values.sum()
            j_k1 = trajectory.discrepancies[i + 1].values.sum()
            improvement = j_k - j_k1

            h_k = trajectory.states[i].hidden
            h_k1 = trajectory.states[i + 1].hidden
            movement = (h_k1 - h_k).norm()

            eff = -improvement / (movement + self.epsilon)
            improvements.append(eff)

        return torch.stack(improvements).mean() if improvements else torch.tensor(0.0)

    def stability_loss(self, trajectory: Trajectory) -> torch.Tensor:
        """Compute stability regularization.

        L_stability = mean[||H_{k+1} - H_k||^2]
        """
        if len(trajectory.states) < 2:
            return torch.tensor(0.0)

        deltas = []
        for i in range(len(trajectory.states) - 1):
            h_k = trajectory.states[i].hidden
            h_k1 = trajectory.states[i + 1].hidden
            deltas.append((h_k1 - h_k).pow(2).mean())

        return torch.stack(deltas).mean() if deltas else torch.tensor(0.0)

    def diversity_loss(self, trajectory: Trajectory) -> torch.Tensor:
        """Compute representation diversity loss.

        L_diversity = -mean pairwise cosine similarity.

        Detects whether h_1 ≈ h_2 ≈ ... ≈ h_N.
        """
        if not trajectory.states:
            return torch.tensor(0.0)

        H = trajectory.states[-1].hidden  # [N, d] or [B, N, d]
        if H.ndim == 3:
            H = H[0]  # Use first batch element

        N = H.shape[0]
        if N < 2:
            return torch.tensor(0.0)

        # Normalize
        H_norm = torch.nn.functional.normalize(H, dim=-1)
        sim = H_norm @ H_norm.T  # [N, N]
        # Mask diagonal
        mask = ~torch.eye(N, dtype=torch.bool, device=sim.device)
        return -sim[mask].mean()


class CompositeLoss:
    """Computes the composite BAVR loss."""

    def __init__(self, weights: LossWeights | None = None):
        self.bavr_loss = BAVRLoss(weights)
        self.weights = weights or LossWeights()

    def compute(self, trajectory: Trajectory, protocol_fn: Any = None) -> LossOutput:
        """Compute the composite loss.

        Args:
            trajectory: The unrolled trajectory.
            protocol_fn: Optional differentiable protocol objective.

        Returns:
            LossOutput with total and individual terms.
        """
        losses: dict[str, torch.Tensor] = {}

        if self.weights.violation > 0:
            losses["violation"] = self.bavr_loss.violation_loss(trajectory, protocol_fn)

        if self.weights.progress > 0:
            losses["progress"] = self.bavr_loss.progress_loss(trajectory, protocol_fn)

        if self.weights.efficiency > 0:
            losses["efficiency"] = self.bavr_loss.efficiency_loss(trajectory)

        if self.weights.stability > 0:
            losses["stability"] = self.bavr_loss.stability_loss(trajectory)

        if self.weights.diversity > 0:
            losses["diversity"] = self.bavr_loss.diversity_loss(trajectory)

        # Composite
        total = torch.tensor(0.0)
        weight_map = {
            "violation": self.weights.violation,
            "progress": self.weights.progress,
                       "efficiency": self.weights.efficiency,
            "stability": self.weights.stability,
            "diversity": self.weights.diversity,
        }
        for name, loss in losses.items():
            total = total + weight_map[name] * loss

        return LossOutput(
            total=total,
            violation=losses.get("violation"),
            progress=losses.get("progress"),
            efficiency=losses.get("efficiency"),
            stability=losses.get("stability"),
            diversity=losses.get("diversity"),
        )
