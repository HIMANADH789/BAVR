"""Tensor state decoder — simplest reference adapter.

Returns the BAVR hidden state as a tensor.

Round-trip:

    tensor
      → TensorStateEncoder
      → BAVR
      → TensorStateDecoder
      → tensor
"""

from __future__ import annotations

from typing import Any

import torch

from bavr.core.types import BAVRState
from bavr_adapters.core.interfaces import StateDecoder
from bavr_adapters.core.types import AdapterContext, AdapterFeedback


class TensorStateDecoder(StateDecoder):
    """Decodes a BAVRState back into a plain tensor.

    By default returns ``state.hidden`` without copying.
    Configure ``clone=True`` to return a detached copy.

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
            A tensor of shape [N, d].
        """
        if self.clone:
            return state.hidden.detach().clone()
        return state.hidden
