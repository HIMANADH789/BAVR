"""Hybrid responsibility attribution.

Combines gradient and counterfactual methods:
    R = λ R_gradient + (1-λ) R_counterfactual
"""

from __future__ import annotations

import torch

from bavr.core.types import Discrepancy, PropagationResult, AttributionResult
from bavr.protocol.base import ResponsibilityAttributor, DifferentiableProtocolMixin
from bavr.attribution.gradient import GradientResponsibilityAttributor
from bavr.attribution.counterfactual import CounterfactualResponsibilityAttributor


class HybridResponsibilityAttributor(ResponsibilityAttributor):
    """Hybrid attribution: weighted combination of gradient and counterfactual.

    Args:
        protocol:     The differentiable protocol.
        lambda_grad:  Weight for gradient attribution (λ).
        epsilon:      Small constant for normalization.
    """

    def __init__(
        self,
        protocol: DifferentiableProtocolMixin,
        *,
        lambda_grad: float = 0.5,
        epsilon: float = 1e-8,
    ) -> None:
        self.gradient_attributor = GradientResponsibilityAttributor(protocol, epsilon=epsilon)
        self.counterfactual_attributor = CounterfactualResponsibilityAttributor(protocol, epsilon=epsilon)
        self.lambda_grad = lambda_grad
        self.epsilon = epsilon

    def attribute(
        self,
        provisional_hidden: torch.Tensor,
        discrepancy: Discrepancy,
        propagation_result: PropagationResult,
    ) -> AttributionResult:
        """Compute hybrid responsibility scores."""
        r_grad = self.gradient_attributor.attribute(
            provisional_hidden, discrepancy, propagation_result
        ).node_scores

        r_cf = self.counterfactual_attributor.attribute(
            provisional_hidden, discrepancy, propagation_result
        ).node_scores

        r_hybrid = self.lambda_grad * r_grad + (1 - self.lambda_grad) * r_cf

        # Re-normalize
        r_hybrid = r_hybrid / (r_hybrid.sum() + self.epsilon)

        return AttributionResult(node_scores=r_hybrid)
