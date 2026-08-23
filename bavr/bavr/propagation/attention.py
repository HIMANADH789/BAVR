"""Attention-based state propagator.

Implements Component I — State Propagation.

Supports both batchless [N, d] and batched [B, N, d] execution,
with optional active_mask for variable-length units.

    Q = H W_Q,  K = H W_K,  V = H W_V
    E = Q K^T / sqrt(d_a) + mask
    A = softmax(E, dim=-1)
    M = A V
    H_hat_i = StateCell(h_i, m_i)    (GRU per unit)

Output: PropagationResult(provisional_hidden, influence_matrix)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn

from bavr.core.types import BAVRState, PropagationResult
from bavr.protocol.base import StatePropagator
from bavr.utils.tensor import safe_softmax


class AttentionStatePropagator(StatePropagator, nn.Module):
    """Multi-head attention propagator with GRU-based state update.

    Supports batch and masking.

    Args:
        hidden_dim:   Dimensionality d of each unit's latent state.
        num_heads:    Number of parallel attention heads (default 1).
        gru_bias:     Bias in the GRU cell.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        num_heads: int = 1,
        gru_bias: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        if self.head_dim * num_heads != hidden_dim:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
            )

        # Q, K, V projections
        self.W_Q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_K = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_V = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Per-unit recurrent state cell
        self.gru = nn.GRUCell(hidden_dim, hidden_dim, bias=gru_bias)

    def forward(self, state: BAVRState) -> PropagationResult:
        """Propagate attention messages and update states via GRU.

        Args:
            state: Current BAVR state H^{(k)}.

        Returns:
            PropagationResult with provisional_hidden and influence_matrix.
        """
        H = state.hidden  # [N, d] or [B, N, d]
        mask = state.active_mask  # [N] or [B, N] or None

        if H.ndim == 2:
            return self._forward_unbatched(H, mask)
        elif H.ndim == 3:
            return self._forward_batched(H, mask)
        else:
            raise ValueError(f"Expected 2D or 3D hidden, got {H.ndim}D")

    def _forward_unbatched(self, H: torch.Tensor, mask: torch.Tensor | None) -> PropagationResult:
        """Forward pass for unbatched [N, d] input."""
        N = H.shape[0]

        Q = self.W_Q(H)  # [N, d]
        K = self.W_K(H)  # [N, d]
        V = self.W_V(H)  # [N, d]

        Q = Q.view(N, self.num_heads, self.head_dim)
        K = K.view(N, self.num_heads, self.head_dim)
        V = V.view(N, self.num_heads, self.head_dim)

        scale = math.sqrt(self.head_dim)
        E = torch.einsum("ihd,jhd->ijh", Q, K) / scale  # [N, N, num_heads]

        # Apply mask if provided
        if mask is not None:
            # mask: [N] bool, True=active. Inactive units cannot attend.
            inactive = ~mask  # [N]
            # Rows of inactive units: set all scores to -inf
            E = E.masked_fill(inactive.unsqueeze(1).unsqueeze(-1), float("-inf"))
            # Columns of inactive units: set scores to -inf (don't attend to inactive)
            E = E.masked_fill(inactive.unsqueeze(0).unsqueeze(-1), float("-inf"))

        E_scalar = E.mean(dim=-1)  # [N, N]
        A = safe_softmax(E_scalar, dim=-1)  # [N, N]

        V_all = V.reshape(N, self.hidden_dim)
        M = A @ V_all  # [N, d]

        H_hat = torch.empty_like(H)
        for i in range(N):
            if mask is not None and not mask[i]:
                H_hat[i] = torch.zeros(self.hidden_dim, device=H.device, dtype=H.dtype)
            else:
                H_hat[i] = self.gru(H[i].unsqueeze(0), M[i].unsqueeze(0)).squeeze(0)

        return PropagationResult(
            provisional_hidden=H_hat,
            influence_matrix=A,
        )

    def _forward_batched(self, H: torch.Tensor, mask: torch.Tensor | None) -> PropagationResult:
        """Forward pass for batched [B, N, d] input."""
        B, N, d = H.shape

        Q = self.W_Q(H)  # [B, N, d]
        K = self.W_K(H)  # [B, N, d]
        V = self.W_V(H)  # [B, N, d]

        Q = Q.view(B, N, self.num_heads, self.head_dim)
        K = K.view(B, N, self.num_heads, self.head_dim)
        V = V.view(B, N, self.num_heads, self.head_dim)

        scale = math.sqrt(self.head_dim)
        # [B, N, N, num_heads]
        E = torch.einsum("bihd,bjhd->bijh", Q, K) / scale

        # Apply mask if provided
        if mask is not None:
            # mask: [B, N] bool, True=active
            inactive = ~mask  # [B, N]
            # Rows of inactive: -inf
            E = E.masked_fill(inactive.unsqueeze(2).unsqueeze(-1), float("-inf"))
            # Columns of inactive: -inf
            E = E.masked_fill(inactive.unsqueeze(1).unsqueeze(-1), float("-inf"))

        E_scalar = E.mean(dim=-1)  # [B, N, N]
        A = safe_softmax(E_scalar, dim=-1)  # [B, N, N]

        V_all = V.reshape(B, N, self.hidden_dim)
        M = torch.bmm(A, V_all)  # [B, N, d]

        # GRU update: vectorized across batch
        H_flat = H.reshape(B * N, d)
        M_flat = M.reshape(B * N, d)
        H_hat_flat = self.gru(H_flat, M_flat)  # [B*N, d]
        H_hat = H_hat_flat.reshape(B, N, d)

        # Zero out inactive units to prevent NaN propagation
        if mask is not None:
            H_hat = torch.where(mask.unsqueeze(-1), H_hat, torch.zeros_like(H_hat))

        return PropagationResult(
            provisional_hidden=H_hat,
            influence_matrix=A,
        )
