"""MLP-based discrepancy encoder.

Implements Component II extension — Discrepancy Embedding.

    z_Δ = E_Δ(Δ) ∈ R^{d_Δ}

where Δ ∈ R^M and E_Δ is a two-layer MLP with a ReLU activation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from bavr.core.types import Discrepancy
from bavr.protocol.base import DiscrepancyEncoder


class MLPDiscrepancyEncoder(DiscrepancyEncoder):
    """Encodes a structured discrepancy into a continuous correction signal.

    Architecture:
        Linear(M, hidden_dim) → ReLU → Linear(hidden_dim, d_delta)

    Args:
        discrepancy_dim: M — the number of constraint dimensions.
        hidden_dim:      Intermediate MLP width.
        d_delta:         Output embedding dimension d_Δ.
    """

    def __init__(
        self,
        discrepancy_dim: int,
        hidden_dim: int = 32,
        d_delta: int = 16,
    ) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(discrepancy_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, d_delta),
        )

    def forward(self, discrepancy: Discrepancy) -> torch.Tensor:
        """Encode discrepancy Δ into z_Δ.

        Supports both unbatched [M] and batched [B, M] discrepancy values.

        Args:
            discrepancy: The structured discrepancy.

        Returns:
            Tensor of shape [d_delta] or [B, d_delta].
        """
        return self.mlp(discrepancy.values)  # [d_delta] or [B, d_delta]
