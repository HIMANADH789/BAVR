"""Weighted correction injector.

Implements Component IV — Correction Injection.

    c_i^{(0)} = r_i · W_I z_Δ

where r_i is the node responsibility and W_I projects z_Δ into the hidden space.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from bavr.core.types import AttributionResult
from bavr.protocol.base import CorrectionInjector


class WeightedCorrectionInjector(CorrectionInjector):
    """Injects correction signals weighted by responsibility attribution.

    Args:
        d_delta:   Dimension of the discrepancy embedding z_Δ.
        hidden_dim: Dimensionality d of the state space.
    """

    def __init__(self, d_delta: int, hidden_dim: int) -> None:
        super().__init__()
        self.W_I = nn.Linear(d_delta, hidden_dim, bias=False)

    def inject(
        self,
        attribution: AttributionResult,
        discrepancy_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Compute initial correction seeds C^{(k,0)}.

        Supports unbatched and batched inputs.

        Args:
            attribution:           Node responsibility scores, shape [N] or [B, N].
            discrepancy_embedding: z_Δ, shape [d_delta] or [B, d_delta].

        Returns:
            C^{(k,0)} ∈ R^{N × d} or R^{B × N × d}.
        """
        r = attribution.node_scores  # [N] or [B, N]
        base_correction = self.W_I(discrepancy_embedding)  # [d] or [B, d]

        if r.ndim == 1:
            # Unbatched: [N, 1] * [1, d] → [N, d]
            C0 = r.unsqueeze(-1) * base_correction.unsqueeze(0)
        else:
            # Batched: [B, N, 1] * [B, 1, d] → [B, N, d]
            C0 = r.unsqueeze(-1) * base_correction.unsqueeze(1)

        return C0
