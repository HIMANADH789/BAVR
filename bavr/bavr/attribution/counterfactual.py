"""Counterfactual responsibility attribution.

For each unit i, constructs a deterministic intervention:
    H_without_i

Then computes:
    r_i = J_D(H) - J_D(H_without_i)

Requires a differentiable protocol objective.
"""

from __future__ import annotations

from typing import Literal

import torch

from bavr.core.types import (
    Discrepancy, PropagationResult, AttributionResult,
)
from bavr.protocol.base import ResponsibilityAttributor, DifferentiableProtocolMixin


class CounterfactualResponsibilityAttributor(ResponsibilityAttributor):
    """Counterfactual responsibility attribution.

    Intervenes on each unit and measures the effect on the protocol objective.

    Computational cost: O(N) protocol evaluations per attribution step.

    Args:
        protocol:       The differentiable protocol.
        intervention:   How to intervene ("zero", "mean", "mask").
        epsilon:        Small constant for normalization.
    """

    def __init__(
        self,
        protocol: DifferentiableProtocolMixin,
        *,
        intervention: Literal["zero", "mean", "mask"] = "zero",
        epsilon: float = 1e-8,
    ) -> None:
        self.protocol = protocol
        self.intervention = intervention
        self.epsilon = epsilon

    def attribute(
        self,
        provisional_hidden: torch.Tensor,
        discrepancy: Discrepancy,
        propagation_result: PropagationResult,
    ) -> AttributionResult:
        """Compute counterfactual responsibility scores.

        Args:
            provisional_hidden: H_hat^{(k+1)}, shape [N, d].
            discrepancy:        The structured discrepancy.
            propagation_result: Propagation result.

        Returns:
            AttributionResult with node scores.
        """
        if not isinstance(self.protocol, DifferentiableProtocolMixin):
            raise RuntimeError(
                "CounterfactualResponsibilityAttributor requires a protocol "
                "that implements DifferentiableProtocolMixin."
            )

        H = provisional_hidden.detach().requires_grad_(False)
        N = H.shape[0]

        # Baseline objective
        with torch.no_grad():
            J_baseline = self.protocol.differentiable_objective(H).item()

        # Compute counterfactual for each unit
        scores = torch.zeros(N)
        mean_val = H.mean(dim=0)

        for i in range(N):
            H_intervened = H.clone()
            if self.intervention == "zero":
                H_intervened[i] = 0.0
            elif self.intervention == "mean":
                H_intervened[i] = mean_val
            elif self.intervention == "mask":
                H_intervened[i] = 0.0

            H_i = H_intervened.requires_grad_(True)
            J_i = self.protocol.differentiable_objective(H_i)
            scores[i] = max(0.0, J_baseline - J_i.item())

        # Normalize
        r = scores / (scores.sum() + self.epsilon)

        return AttributionResult(node_scores=r)
