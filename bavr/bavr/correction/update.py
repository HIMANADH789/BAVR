"""Gated state corrector.

Implements Component VI — Gated State Correction.

For every unit i:

    g_i = σ(W_g [ĥ_i ‖ c_i ‖ z_Δ] + b_g)

    h_i^{(k+1)} = LayerNorm[ĥ_i − g_i ⊙ W_C c_i]
"""

from __future__ import annotations

import torch
import torch.nn as nn

from bavr.protocol.base import StateCorrector


class GatedStateCorrector(StateCorrector):
    """Applies transported corrections to provisional states via a learned gate.

    Args:
        hidden_dim: Dimensionality d of the state space.
        d_delta:    Dimensionality of the discrepancy embedding z_Δ.
    """

    def __init__(self, hidden_dim: int, d_delta: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        # Gate: takes concatenation [ĥ_i ‖ c_i ‖ z_Δ] → hidden_dim
        self.W_g = nn.Linear(hidden_dim + hidden_dim + d_delta, hidden_dim)
        self.b_g = nn.Parameter(torch.zeros(hidden_dim))

        # Correction projection
        self.W_C = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Layer normalisation
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        provisional_hidden: torch.Tensor,
        transported_correction: torch.Tensor,
        discrepancy_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Compute corrected next state H^{(k+1)}.

        Supports unbatched [N, d] and batched [B, N, d].

        Args:
            provisional_hidden:     H_hat^{(k+1)}, shape [N, d] or [B, N, d].
            transported_correction: C^{(k,L)}, shape [N, d] or [B, N, d].
            discrepancy_embedding: z_Δ, shape [d_delta] or [B, d_delta].

        Returns:
            H^{(k+1)} ∈ R^{N × d} or R^{B × N × d}.
        """
        if provisional_hidden.ndim == 2:
            return self._forward_unbatched(provisional_hidden, transported_correction, discrepancy_embedding)
        else:
            return self._forward_batched(provisional_hidden, transported_correction, discrepancy_embedding)

    def _forward_unbatched(
        self, h_hat: torch.Tensor, c: torch.Tensor, z_delta: torch.Tensor
    ) -> torch.Tensor:
        N = h_hat.shape[0]
        z_broadcast = z_delta.unsqueeze(0).expand(N, -1)
        gate_input = torch.cat([h_hat, c, z_broadcast], dim=-1)
        g = torch.sigmoid(self.W_g(gate_input) + self.b_g)
        correction = self.W_C(c)
        return self.layer_norm(h_hat - g * correction)

    def _forward_batched(
        self, h_hat: torch.Tensor, c: torch.Tensor, z_delta: torch.Tensor
    ) -> torch.Tensor:
        B, N, d = h_hat.shape
        z_broadcast = z_delta.unsqueeze(1).expand(B, N, -1)
        gate_input = torch.cat([h_hat, c, z_broadcast], dim=-1)
        g = torch.sigmoid(self.W_g(gate_input) + self.b_g)
        correction = self.W_C(c)
        return self.layer_norm(h_hat - g * correction)
