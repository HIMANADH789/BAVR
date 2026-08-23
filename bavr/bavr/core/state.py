"""State utility helpers."""

from __future__ import annotations

import torch
from bavr.core.types import BAVRState


def initial_state(
    num_units: int,
    hidden_dim: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> BAVRState:
    """Create an initial BAVR state with small random values.

    Args:
        num_units:  Number of interacting units N.
        hidden_dim: Dimensionality d of each unit's latent state.
        device:     Target device (defaults to CPU).
        dtype:      Floating-point dtype.

    Returns:
        A fresh ``BAVRState`` at step 0.
    """
    hidden = torch.randn(num_units, hidden_dim, device=device, dtype=dtype) * 0.02
    return BAVRState(hidden=hidden, step=0)


def clone_state(state: BAVRState) -> BAVRState:
    """Return a detached copy of a BAVRState (gradients severed)."""
    return BAVRState(
        hidden=state.hidden.detach().clone(),
        step=state.step,
    )
