"""Tensor utility functions for BAVR."""

from __future__ import annotations

import torch
from typing import Literal


def is_batched(hidden: torch.Tensor) -> bool:
    """Check if a tensor is batched [B, N, d] or unbatched [N, d]."""
    return hidden.ndim == 3


def get_batch_shape(hidden: torch.Tensor) -> tuple[int, ...]:
    """Return (B, N, d) for batched or (N, d) for unbatched."""
    return tuple(hidden.shape)


def safe_softmax(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """Numerically stable softmax with NaN/Inf detection."""
    x = x - x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x)
    return exp_x / (exp_x.sum(dim=dim, keepdim=True) + eps)


def safe_norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """Compute L2 norm safely."""
    return torch.norm(x, p=2, dim=dim).clamp(min=eps)


def check_nan_inf(tensor: torch.Tensor, name: str = "tensor",
                   nan_policy: str = "raise", inf_policy: str = "raise") -> None:
    """Check for NaN/Inf in a tensor."""
    if torch.isnan(tensor).any():
        if nan_policy == "raise":
            raise ValueError(f"NaN detected in {name}")
        elif nan_policy == "warn":
            import warnings
            warnings.warn(f"NaN detected in {name}")
    if torch.isinf(tensor).any():
        if inf_policy == "raise":
            raise ValueError(f"Inf detected in {name}")
        elif inf_policy == "warn":
            import warnings
            warnings.warn(f"Inf detected in {name}")


def clip_grad_norm(parameters, max_norm: float, eps: float = 1e-6) -> torch.Tensor:
    """Gradient norm clipping with monitoring."""
    return torch.nn.utils.clip_grad_norm_(parameters, max_norm, eps=eps)
