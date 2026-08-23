"""Abstract interfaces for the adapter layer.

These define the contract that every adapter component must satisfy.
Future domain-specific adapters may replace any module independently.
"""

from __future__ import annotations

import abc
from typing import Any

import torch

from bavr.core.types import BAVRState
from bavr_adapters.core.types import AdapterContext, AdapterFeedback


# ---------------------------------------------------------------------------
# A. StateEncoder
# ---------------------------------------------------------------------------

class StateEncoder(abc.ABC):
    """Converts external state into a BAVR-compatible continuous state.

    Mathematically:

        E: X → R^{N × d}
    """

    @abc.abstractmethod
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
            A ``BAVRState`` with hidden ∈ R^{N × d}.
        """
        ...


# ---------------------------------------------------------------------------
# B. StateDecoder
# ---------------------------------------------------------------------------

class StateDecoder(abc.ABC):
    """Converts a corrected BAVR state + feedback back to external representation.

    Mathematically:

        D: (R^{N × d}, feedback) → Y
    """

    @abc.abstractmethod
    def decode(
        self,
        state: BAVRState,
        feedback: AdapterFeedback,
        context: AdapterContext | None = None,
    ) -> Any:
        """Decode BAVR state into external representation.

        Args:
            state:    The corrected BAVR state H^{(k+1)}.
            feedback: Structured BAVR feedback.
            context:  Optional contextual information.

        Returns:
            An external representation.
        """
        ...


# ---------------------------------------------------------------------------
# C. ControlDecoder
# ---------------------------------------------------------------------------

class ControlDecoder(abc.ABC):
    """Decodes BAVR recurrence feedback into generic structured control information.

    This is distinct from StateDecoder.  Its purpose is to convert BAVR's
    internal feedback into a control signal that the external system can use.

    Future applications may convert control into:
    - retry information
    - revision instructions
    - structured constraints
    - a neural control tensor
    - an agent message
    - a workflow signal
    """

    @abc.abstractmethod
    def decode_control(
        self,
        feedback: AdapterFeedback,
        context: AdapterContext | None = None,
    ) -> Any:
        """Decode feedback into structured control information.

        Args:
            feedback: BAVR feedback.
            context:  Optional contextual information.

        Returns:
            Generic control information (application-defined type).
        """
        ...


# ---------------------------------------------------------------------------
# D. UnitEncoder
# ---------------------------------------------------------------------------

class UnitEncoder(abc.ABC):
    """Encodes a single external unit into a continuous vector.

    Used by StructuredStateEncoder to process sequences of units.
    """

    @abc.abstractmethod
    def encode_unit(
        self,
        unit: Any,
        context: AdapterContext | None = None,
    ) -> torch.Tensor:
        """Encode one unit into a 1-D tensor.

        Args:
            unit:    A single external unit.
            context: Optional contextual information.

        Returns:
            A 1-D tensor h_i ∈ R^d.
        """
        ...


# ---------------------------------------------------------------------------
# E. UnitDecoder
# ---------------------------------------------------------------------------

class UnitDecoder(abc.ABC):
    """Decodes a single BAVR hidden unit back into an external representation.

    Used by StructuredStateDecoder to process sequences of units.
    """

    @abc.abstractmethod
    def decode_unit(
        self,
        hidden: torch.Tensor,
        feedback: AdapterFeedback,
        unit_index: int,
        context: AdapterContext | None = None,
    ) -> Any:
        """Decode one unit's hidden state into an external representation.

        Args:
            hidden:      The unit's hidden vector h_i ∈ R^d.
            feedback:    BAVR feedback.
            unit_index:  Index i of this unit.
            context:     Optional contextual information.

        Returns:
            An external representation for this unit.
        """
        ...


# ---------------------------------------------------------------------------
# F. ExternalTransition
# ---------------------------------------------------------------------------

class ExternalTransition(abc.ABC):
    """Optional callback for adapter-managed recurrence.

    Called between BAVR recurrences when the adapter manages the loop.
    Allows the external system to transform its state between recurrences.

    Examples of what future systems might do:
    - LLM re-reasons
    - Agent revises a plan
    - Workflow updates its state
    - Neural system applies another transformation
    """

    @abc.abstractmethod
    def transition(
        self,
        external_state: Any,
        decoded_output: Any,
        control: Any,
        context: AdapterContext | None = None,
    ) -> Any:
        """Compute the next external state for re-encoding.

        Args:
            external_state:  The previous external state.
            decoded_output:  The decoded BAVR output.
            control:         The decoded control signal.
            context:         Optional contextual information.

        Returns:
            The next external state to be encoded.
        """
        ...
