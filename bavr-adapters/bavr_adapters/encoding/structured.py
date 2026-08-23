"""Structured state encoder — encodes sequences of external units.

A future external state may conceptually contain a list of N units, where
each unit x_i is encoded into h_i ∈ R^d.  The StructuredStateEncoder
stacks these into H ∈ R^{N × d} and returns a BAVRState.

DO NOT attempt to create a universal semantic embedding model.
The per-unit encoding is delegated to a UnitEncoder implementation.
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from bavr.core.types import BAVRState
from bavr_adapters.core.interfaces import StateEncoder, UnitEncoder
from bavr_adapters.core.types import AdapterContext
from bavr_adapters.core.results import EncodedState
from bavr_adapters.core.mapping import StateMapping
from bavr_adapters.encoding.base import tensor_to_bavr_state
from bavr_adapters.utils.validation import validate_hidden_tensor


# ---------------------------------------------------------------------------
# CallableUnitEncoder
# ---------------------------------------------------------------------------

class CallableUnitEncoder(UnitEncoder):
    """Wraps a user-provided callable as a UnitEncoder.

    This is the primary extension point for future domain adapters.
    A security adapter, coding adapter, or retrieval adapter can each
    provide its own callable that maps a domain object to a vector.

    Args:
        fn: A callable ``fn(unit, context) -> torch.Tensor`` where the
            output is a 1-D tensor.
    """

    def __init__(self, fn: Callable[[Any, AdapterContext | None], torch.Tensor]) -> None:
        self._fn = fn

    def encode_unit(
        self,
        unit: Any,
        context: AdapterContext | None = None,
    ) -> torch.Tensor:
        """Encode a unit using the wrapped callable.

        Args:
            unit:    A single external unit.
            context: Optional contextual information.

        Returns:
            A 1-D tensor h_i ∈ R^d.
        """
        result = self._fn(unit, context)
        if not isinstance(result, torch.Tensor):
            raise TypeError(
                f"Unit encoder callable must return a torch.Tensor, "
                f"got {type(result)}"
            )
        if result.ndim != 1:
            raise ValueError(
                f"Unit encoder must return a 1-D tensor, "
                f"got {result.ndim}-D with shape {list(result.shape)}"
            )
        return result


# ---------------------------------------------------------------------------
# StructuredStateEncoder
# ---------------------------------------------------------------------------

class StructuredStateEncoder(StateEncoder):
    """Encodes a sequence of external units into a BAVRState.

    Each unit is independently encoded via a UnitEncoder, and the results
    are stacked into H ∈ R^{N × d}.

    Constructs a StateMapping linking external IDs to BAVR unit indices.

    Args:
        unit_encoder:  The per-unit encoder.
        default_step:  Default recurrence step.
        external_ids:  Optional external IDs for each unit.
    """

    def __init__(
        self,
        unit_encoder: UnitEncoder,
        *,
        default_step: int = 0,
        external_ids: list[str] | None = None,
    ) -> None:
        self.unit_encoder = unit_encoder
        self.default_step = default_step
        self.external_ids = external_ids

    def encode(
        self,
        external_state: Any,
        context: AdapterContext | None = None,
    ) -> BAVRState:
        """Encode a sequence of units into a BAVRState.

        Args:
            external_state: A sequence (list or tuple) of external units.
            context:        Optional context.

        Returns:
            A ``BAVRState`` with H ∈ R^{N × d}.

        Raises:
            TypeError:  If external_state is not a sequence.
            ValueError: If units produce mismatched dimensions or N < 1.
        """
        if not isinstance(external_state, (list, tuple)):
            raise TypeError(
                f"StructuredStateEncoder expects a list or tuple of units, "
                f"got {type(external_state)}"
            )

        units = list(external_state)
        if len(units) == 0:
            raise ValueError(
                "StructuredStateEncoder requires at least one unit (N >= 1)"
            )

        embeddings: list[torch.Tensor] = []
        for i, unit in enumerate(units):
            h_i = self.unit_encoder.encode_unit(unit, context)
            if h_i.ndim != 1:
                raise ValueError(
                    f"Unit {i} produced a {h_i.ndim}-D tensor, expected 1-D"
                )
            embeddings.append(h_i)

        # Validate all dimensions match
        d = embeddings[0].shape[0]
        for i, h_i in enumerate(embeddings):
            if h_i.shape[0] != d:
                raise ValueError(
                    f"Unit 0 produced dimension {d}, but unit {i} "
                    f"produced dimension {h_i.shape[0]}. "
                    f"All units must have equal dimension."
                )

        # Stack into [N, d]
        H = torch.stack(embeddings, dim=0)

        step = self.default_step
        if context is not None and context.step is not None:
            step = context.step

        # Build mapping
        if self.external_ids is not None:
            if len(self.external_ids) != len(units):
                raise ValueError(
                    f"external_ids length ({len(self.external_ids)}) must match "
                    f"units length ({len(units)})"
                )
            mapping = StateMapping.from_ids(self.external_ids)
        else:
            mapping = StateMapping(
                external_ids=[f"unit_{i}" for i in range(len(units))],
                bavr_indices=list(range(len(units))),
            )

        bavr_state = tensor_to_bavr_state(H, step=step)
        return EncodedState(
            bavr_state=bavr_state,
            external_to_unit_mapping=mapping,
        )
