"""Dimension and value validation utilities."""

from __future__ import annotations

import torch


def validate_hidden_shape(
    tensor: torch.Tensor,
    expected_ndim: int = 2,
    *,
    name: str = "tensor",
) -> None:
    """Raise if *tensor* does not have the expected number of dimensions."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor)}")
    if tensor.ndim != expected_ndim:
        raise ValueError(
            f"{name} must be {expected_ndim}-D, got {tensor.ndim}-D "
            f"with shape {list(tensor.shape)}"
        )


def safe_row_normalize(
    matrix: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Row-normalize a matrix so each row sums to 1.

    Adds a small epsilon to the denominator to avoid division by zero.
    """
    row_sums = matrix.sum(dim=-1, keepdim=True).clamp(min=eps)
    return matrix / row_sums
