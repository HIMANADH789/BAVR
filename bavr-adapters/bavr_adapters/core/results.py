"""EncodedState — BAVR state plus mapping metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from bavr.core.types import BAVRState
from bavr_adapters.core.mapping import StateMapping


@dataclass
class EncodedState:
    """BAVR state plus adapter metadata.

    Wraps BAVRState with mapping and mask information for
    transparent encoding tracking.

    Attributes:
        bavr_state:              The underlying BAVR state [N, d] or [B, N, d].
        external_to_unit_mapping: Mapping from external IDs to BAVR unit indices.
        unit_metadata:           Per-unit metadata from the encoder.
        active_mask:             Boolean mask [N] or [B, N]. True=active.
        context_metadata:        Metadata from the encoding context.
    """

    bavr_state: BAVRState
    external_to_unit_mapping: StateMapping | None = None
    unit_metadata: dict[str, Any] = field(default_factory=dict)
    active_mask: torch.Tensor | None = None
    context_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def hidden(self) -> torch.Tensor:
        return self.bavr_state.hidden

    @property
    def num_units(self) -> int:
        return self.bavr_state.num_units

    @property
    def hidden_dim(self) -> int:
        return self.bavr_state.hidden_dim

    @property
    def device(self) -> torch.device:
        return self.bavr_state.device

    @property
    def dtype(self) -> torch.dtype:
        return self.bavr_state.dtype

    @property
    def is_batched(self) -> bool:
        return self.bavr_state.is_batched

    @property
    def batch_size(self) -> int:
        return self.bavr_state.batch_size


@dataclass
class ExternalTransitionResult:
    """Result of an external transition between BAVR recurrences.

    Attributes:
        next_external_state: The next external state to be encoded.
        metadata:            Transition metadata.
        changed_units:       IDs of units that changed, if known.
    """

    next_external_state: Any
    metadata: dict[str, Any] = field(default_factory=dict)
    changed_units: list[str] | None = None
