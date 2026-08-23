"""Tensor state encoder — supports [N,d] and [B,N,d] with active masks.

Input: torch.Tensor of shape [N, d] or [B, N, d]
Output: BAVRState or EncodedState

This provides the simplest reference adapter round-trip.
"""

from __future__ import annotations

from typing import Any

import torch

from bavr.core.types import BAVRState
from bavr_adapters.core.interfaces import StateEncoder
from bavr_adapters.core.types import AdapterContext
from bavr_adapters.core.results import EncodedState
from bavr_adapters.core.mapping import StateMapping
from bavr_adapters.utils.tensor import validate_hidden_tensor, check_nan_inf


class TensorStateEncoder(StateEncoder):
    """Encodes a torch.Tensor directly into a BAVRState.

    Supports:
        [N, d] — unbatched
        [B, N, d] — batched

    Optionally wraps in EncodedState with mapping metadata.

    Args:
        default_step: Default recurrence step if not supplied via context.
        wrap_encoded: If True, return EncodedState with metadata. If False, return BAVRState.
        validate_nan: If True, check for NaN/Inf in input.
    """

    def __init__(
        self,
        *,
        default_step: int = 0,
        wrap_encoded: bool = False,
        validate_nan: bool = False,
    ) -> None:
        self.default_step = default_step
        self.wrap_encoded = wrap_encoded
        self.validate_nan = validate_nan

    def encode(
        self,
        external_state: Any,
        context: AdapterContext | None = None,
    ) -> BAVRState | EncodedState:
        """Encode a tensor into a BAVRState (or EncodedState).

        Args:
            external_state: A torch.Tensor of shape [N, d] or [B, N, d].
            context:        Optional context (step may override default_step).

        Returns:
            A ``BAVRState`` or ``EncodedState`` depending on wrap_encoded.

        Raises:
            TypeError:  If external_state is not a tensor.
            ValueError: If tensor has wrong rank or zero dimensions.
        """
        if not isinstance(external_state, torch.Tensor):
            raise TypeError(
                f"TensorStateEncoder expects a torch.Tensor, "
                f"got {type(external_state)}"
            )

        validate_hidden_tensor(external_state, name="external_state")

        if self.validate_nan:
            check_nan_inf(external_state, name="external_state")

        step = self.default_step
        if context is not None and context.step is not None:
            step = context.step

        device = None
        if context is not None and context.device is not None:
            device = context.device

        hidden = external_state
        if device is not None:
            hidden = hidden.to(device)

        bavr_state = BAVRState(hidden=hidden, step=step)

        if not self.wrap_encoded:
            return bavr_state

        # Build mapping
        N = bavr_state.num_units
        if bavr_state.is_batched:
            N = bavr_state.hidden.shape[1]
        mapping = StateMapping(
            external_ids=[str(i) for i in range(N)],
            bavr_indices=list(range(N)),
        )

        return EncodedState(
            bavr_state=bavr_state,
            external_to_unit_mapping=mapping,
            context_metadata=context.metadata if context else {},
        )
