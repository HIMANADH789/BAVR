"""Bidirectional correction transport.

Implements Component V — Bidirectional Correction Transport.

Internal L-step correction propagation:

    C^{(l+1)} = LayerNorm[
        γ C^{(l)}
        + α P_f C^{(l)} W_f
        + β P_b C^{(l)} W_b
    ]

where:
    P_f = normalize(A)         forward influence
    P_b = normalize(A^T)       backward influence
"""

from __future__ import annotations

import torch
import torch.nn as nn

from bavr.protocol.base import CorrectionTransport
from bavr.utils.validation import safe_row_normalize


class BidirectionalCorrectionTransport(CorrectionTransport):
    """Bidirectional transport of correction signals through the information graph.

    Args:
        hidden_dim: Dimensionality d of the correction vectors.
        num_steps:  Number of internal transport steps L.
        gamma:      Retains local responsibility weight.
        alpha:      Forward influence weight.
        beta:       Backward influence weight.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        num_steps: int = 3,
        gamma: float = 1.0,
        alpha: float = 0.5,
        beta: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_steps = num_steps
        self.gamma = gamma
        self.alpha = alpha
        self.beta = beta

        self.W_f = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_b = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        correction_seed: torch.Tensor,
        influence_matrix: torch.Tensor,
    ) -> torch.Tensor:
        """Transport corrections over L internal steps.

        Supports unbatched [N, d] / [N, N] and batched [B, N, d] / [B, N, N].

        Args:
            correction_seed:  C^{(k,0)} ∈ R^{N × d} or R^{B × N × d}.
            influence_matrix: A^{(k)} ∈ R^{N × N} or R^{B × N × N}.

        Returns:
            C^{(k,L)} ∈ R^{N × d} or R^{B × N × d}.
        """
        if correction_seed.ndim == 2:
            return self._forward_unbatched(correction_seed, influence_matrix)
        elif correction_seed.ndim == 3:
            return self._forward_batched(correction_seed, influence_matrix)
        else:
            raise ValueError(f"Expected 2D or 3D correction_seed, got {correction_seed.ndim}D")

    def _forward_unbatched(
        self, correction_seed: torch.Tensor, influence_matrix: torch.Tensor
    ) -> torch.Tensor:
        P_f = safe_row_normalize(influence_matrix)
        P_b = safe_row_normalize(influence_matrix.T)

        C = correction_seed
        for _ in range(self.num_steps):
            C = self.layer_norm(
                self.gamma * C
                + self.alpha * (P_f @ self.W_f(C))
                + self.beta * (P_b @ self.W_b(C))
            )
        return C

    def _forward_batched(
        self, correction_seed: torch.Tensor, influence_matrix: torch.Tensor
    ) -> torch.Tensor:
        B = correction_seed.shape[0]
        # Transpose for batched matmul: [B, N, N] for P_f, P_b
        P_f = self._batch_row_normalize(influence_matrix)
        P_b = self._batch_row_normalize(influence_matrix.transpose(-1, -2))

        C = correction_seed
        for _ in range(self.num_steps):
            C = self.layer_norm(
                self.gamma * C
                + self.alpha * torch.bmm(P_f, self.W_f(C))
                + self.beta * torch.bmm(P_b, self.W_b(C))
            )
        return C

    def _batch_row_normalize(self, matrix: torch.Tensor) -> torch.Tensor:
        """Row-normalize a batched matrix [B, N, N]."""
        eps = 1e-8
        row_sums = matrix.sum(dim=-1, keepdim=True).clamp(min=eps)
        return matrix / row_sums
