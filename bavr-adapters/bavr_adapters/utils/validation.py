"""Validation utilities for the adapter layer."""

from __future__ import annotations

import torch


def validate_hidden_tensor(
    tensor: torch.Tensor,
    *,
    name: str = "tensor",
    expected_ndim: int = 2,
) -> None:
    """Validate that a tensor is suitable for BAVR hidden state.

    Args:
        tensor:         The tensor to validate.
        name:           Name for error messages.
        expected_ndim:  Expected number of dimensions (default 2).

    Raises:
        TypeError:  If tensor is not a torch.Tensor.
        ValueError: If shape does not meet requirements.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor)}")
    if tensor.ndim != expected_ndim:
        raise ValueError(
            f"{name} must be {expected_ndim}-D, got {tensor.ndim}-D "
            f"with shape {list(tensor.shape)}"
        )
    if tensor.shape[0] == 0 or tensor.shape[-1] == 0:
        raise ValueError(
            f"{name} must have non-zero dimensions, got {list(tensor.shape)}"
        )
