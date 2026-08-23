"""Tensor and device utilities for the adapter boundary."""

from __future__ import annotations

import torch
from typing import Any

from bavr_adapters.core.errors import DeviceError, ShapeError


def validate_device(
    tensor: torch.Tensor,
    expected_device: torch.device | str | None = None,
    name: str = "tensor",
) -> None:
    """Validate that a tensor is on the expected device."""
    if expected_device is None:
        return
    expected = torch.device(expected_device) if isinstance(expected_device, str) else expected_device
    if tensor.device != expected:
        raise DeviceError(
            f"{name} is on device {tensor.device}, expected {expected}"
        )


def validate_dtype(
    tensor: torch.Tensor,
    expected_dtype: torch.dtype | None = None,
    name: str = "tensor",
) -> None:
    """Validate that a tensor has the expected dtype."""
    if expected_dtype is None:
        return
    if tensor.dtype != expected_dtype:
        raise DeviceError(
            f"{name} has dtype {tensor.dtype}, expected {expected_dtype}"
        )


def move_to_device(
    tensor: torch.Tensor,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Move tensor to target device if specified."""
    if device is None:
        return tensor
    return tensor.to(device)


def validate_hidden_tensor(
    tensor: torch.Tensor,
    *,
    name: str = "tensor",
    allow_3d: bool = True,
) -> None:
    """Validate a hidden tensor has correct shape."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor)}")
    if not allow_3d and tensor.ndim != 2:
        raise ShapeError(
            f"{name} must be 2-D [N, d], got {tensor.ndim}-D with shape {list(tensor.shape)}"
        )
    if tensor.ndim not in (2, 3):
        raise ShapeError(
            f"{name} must be 2-D [N, d] or 3-D [B, N, d], got {tensor.ndim}-D with shape {list(tensor.shape)}"
        )
    if tensor.shape[-2] == 0 or tensor.shape[-1] == 0:
        raise ShapeError(
            f"{name} has zero dimensions: {list(tensor.shape)}"
        )


def check_nan_inf(tensor: torch.Tensor, name: str = "tensor") -> None:
    """Check for NaN/Inf in a tensor."""
    if torch.isnan(tensor).any():
        raise DeviceError(f"NaN detected in {name}")
    if torch.isinf(tensor).any():
        raise DeviceError(f"Inf detected in {name}")


def safe_clone(tensor: torch.Tensor, *, clone: bool = True) -> torch.Tensor:
    """Optionally clone a tensor."""
    if clone:
        return tensor.detach().clone()
    return tensor
