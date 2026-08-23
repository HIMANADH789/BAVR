"""BAVRAdapter — composition object for encode/decode/control.

This does NOT own a BAVR engine.  It owns:
- encoder (StateEncoder)
- state_decoder (StateDecoder)
- control_decoder (ControlDecoder)

It provides a unified interface for the adapter pipeline.
"""

from __future__ import annotations

from typing import Any

from bavr.core.types import BAVRState
from bavr_adapters.core.interfaces import (
    StateEncoder,
    StateDecoder,
    ControlDecoder,
)
from bavr_adapters.core.types import (
    AdapterContext,
    AdapterFeedback,
    DecodedOutput,
)


class BAVRAdapter:
    """Composes encoder, state decoder, and control decoder.

    This adapter translates representations and control information
    between external systems and BAVR-compatible types.

    Args:
        encoder:         Converts external state → BAVRState.
        state_decoder:   Converts BAVRState + feedback → external representation.
        control_decoder: Converts feedback → structured control.
    """

    def __init__(
        self,
        *,
        encoder: StateEncoder,
        state_decoder: StateDecoder,
        control_decoder: ControlDecoder,
    ) -> None:
        self.encoder = encoder
        self.state_decoder = state_decoder
        self.control_decoder = control_decoder

    def encode(
        self,
        external_state: Any,
        context: AdapterContext | None = None,
    ) -> BAVRState:
        """Encode external state into a BAVRState.

        Args:
            external_state: The external system's current state.
            context:        Optional contextual information.

        Returns:
            A ``BAVRState``.
        """
        return self.encoder.encode(external_state, context)

    def decode(
        self,
        state: BAVRState,
        feedback: AdapterFeedback,
        context: AdapterContext | None = None,
    ) -> DecodedOutput:
        """Decode BAVR state + feedback into a DecodedOutput.

        Args:
            state:    The corrected BAVR state.
            feedback: BAVR feedback.
            context:  Optional context.

        Returns:
            A ``DecodedOutput`` with the decoded value and feedback.
        """
        value = self.state_decoder.decode(state, feedback, context)
        return DecodedOutput(value=value, feedback=feedback)

    def decode_control(
        self,
        feedback: AdapterFeedback,
        context: AdapterContext | None = None,
    ) -> Any:
        """Decode feedback into structured control information.

        Args:
            feedback: BAVR feedback.
            context:  Optional context.

        Returns:
            Generic control information.
        """
        return self.control_decoder.decode_control(feedback, context)
