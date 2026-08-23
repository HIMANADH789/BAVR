"""Structured state decoder — decodes per-unit hidden states.

Maps H' ∈ R^{N × d} back to N outputs using a per-unit decoder.
"""

from __future__ import annotations

from typing import Any

import torch

from bavr.core.types import BAVRState
from bavr_adapters.core.interfaces import StateDecoder, UnitDecoder
from bavr_adapters.core.types import AdapterContext, AdapterFeedback


class StructuredStateDecoder(StateDecoder):
    """Decodes BAVR hidden states into a list of per-unit outputs.

    Uses a corresponding UnitDecoder for each unit.

    Args:
        unit_decoder: The per-unit decoder.
    """

    def __init__(self, unit_decoder: UnitDecoder) -> None:
        self.unit_decoder = unit_decoder

    def decode(
        self,
        state: BAVRState,
        feedback: AdapterFeedback,
        context: AdapterContext | None = None,
    ) -> list[Any]:
        """Decode each unit's hidden state into an external representation.

        Args:
            state:    The corrected BAVR state H' ∈ R^{N × d}.
            feedback: BAVR feedback.
            context:  Optional context.

        Returns:
            A list of N decoded values, one per unit.
        """
        N = state.num_units
        results: list[Any] = []
        for i in range(N):
            h_i = state.hidden[i]  # [d]
            decoded = self.unit_decoder.decode_unit(h_i, feedback, i, context)
            results.append(decoded)
        return results
