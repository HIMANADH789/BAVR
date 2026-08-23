"""Base encoding utilities.

Shared helpers for state encoders.
"""

from __future__ import annotations

import torch

from bavr.core.types import BAVRState
from bavr_adapters.utils.validation import validate_hidden_tensor


def tensor_to_bavr_state(
    tensor: torch.Tensor,
    *,
    step: int = 0,
    active_mask: torch.Tensor | None = None,
) -> BAVRState:
    """Validate and wrap a tensor as a BAVRState.

    Supports [N, d] and [B, N, d] tensors.

    Args:
        tensor:       A 2-D [N, d] or 3-D [B, N, d] tensor.
        step:         Initial recurrence step.
        active_mask:  Optional boolean mask.

    Returns:
        A ``BAVRState`` wrapping the tensor.
    """
    validate_hidden_tensor(tensor, name="external_state")
    return BAVRState(hidden=tensor, step=step, active_mask=active_mask)
