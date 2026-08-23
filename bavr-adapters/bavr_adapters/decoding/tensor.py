"""Tensor state decoder — supports [N,d] and [B,N,d].

Returns the BAVR hidden state as a tensor, optionally with clone.
"""

from __future__ import annotations

from typing import Any

import torch

from bavr.core.types import BAVRState
from bavr_adapters.core.interfaces import StateDecoder
from bavr_adapters.core.types import AdapterContext, AdapterFeedback
from bavr_adapters.utils.tensor import safe_clone


class TensorStateDecoder(StateDecoder):
    """Decodes a BAVRState back into a plain tensor.

    By default returns ``state.hidden`` without copying.
    Configure ``clone=True`` to return a detached copy.

    Supports both [N, d] and [B, N, d].

    Args:
        clone: Whether to detach and clone the hidden tensor.
    """

    def __init__(self, *, clone: bool = False) -> None:
        self.clone = clone

    def decode(
        self,
        state: BAVRState,
        feedback: AdapterFeedback,
        context: AdapterContext | None = None,
    ) -> torch.Tensor:
        """Decode BAVRState into a tensor.

        Args:
            state:    The corrected BAVR state.
            feedback: BAVR feedback.
            context:  Optional context (unused).

        Returns:
            A tensor of shape [N, d] or [B, N, d].
        """
        return safe_clone(state.hidden, clone=self.clone)
