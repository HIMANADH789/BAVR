"""Gradient-based responsibility attribution.

Implements Component III — Responsibility Attribution.

The aggregate violation magnitude is:

    L_Δ = Σ_r w_r · δ_r

Responsibility is based on sensitivity:

    r̃_i = ‖ ∂L_Δ / ∂ĥ_i ‖_2

Normalised:

    r_i = r̃_i / (Σ_j r̃_j + ε)

IMPORTANT:
This attributor requires the protocol to expose a ``differentiable_objective``.
If the protocol is non-differentiable, a ``RuntimeError`` is raised.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from bavr.core.types import (
    Discrepancy,
    PropagationResult,
    AttributionResult,
)
from bavr.protocol.base import (
    ResponsibilityAttributor,
    DifferentiableProtocolMixin,
)


class GradientResponsibilityAttributor(ResponsibilityAttributor, nn.Module):
    """Gradient-based responsibility attributor.

    Requires the protocol to expose ``differentiable_objective``.

    Args:
        protocol:   The BAVR deterministic protocol (must be differentiable).
        weights:    Optional per-constraint weights for the scalar objective.
                    Defaults to all-ones.
        epsilon:    Small constant for normalisation stability.
    """

    def __init__(
        self,
        protocol: DifferentiableProtocolMixin,
        *,
        weights: torch.Tensor | None = None,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__()
        self.protocol = protocol
        if weights is not None:
            self.register_buffer("weights", weights)
        else:
            self.weights = None  # type: ignore[assignment]
        self.epsilon = epsilon

    def attribute(
        self,
        provisional_hidden: torch.Tensor,
        discrepancy: Discrepancy,
        propagation_result: PropagationResult,
    ) -> AttributionResult:
        """Compute gradient-based responsibility scores.

        Args:
            provisional_hidden: H_hat^{(k+1)}.
            discrepancy:        The structured discrepancy.
            propagation_result: Full propagation result.

        Returns:
            AttributionResult with normalised node scores.
        """
        if not isinstance(self.protocol, DifferentiableProtocolMixin):
            raise RuntimeError(
                "GradientResponsibilityAttributor requires a protocol that "
                "implements DifferentiableProtocolMixin.  The provided protocol "
                "does not expose a differentiable_objective method."
            )

        # Ensure provisional_hidden has gradients
        h_hat = provisional_hidden.detach().requires_grad_(True)

        # Compute the differentiable scalar objective
        objective = self.protocol.differentiable_objective(h_hat)

        # Backward pass to obtain gradients w.r.t. provisional hidden states
        objective.backward()

        if h_hat.grad is None:
            raise RuntimeError(
                "Gradient computation returned None.  The protocol's "
                "differentiable_objective may not be properly connected to "
                "the provisional hidden states."
            )

        # Per-node sensitivity: ‖ ∂L_Δ / ∂ĥ_i ‖_2
        r_tilde = h_hat.grad.norm(dim=-1)  # [N]

        # Normalise
        r = r_tilde / (r_tilde.sum() + self.epsilon)  # [N]

        return AttributionResult(node_scores=r)
