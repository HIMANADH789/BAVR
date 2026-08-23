"""Core adapter data types.

Every object in the adapter pipeline is represented by an explicit typed
dataclass.  No untyped dictionaries are passed through.
"""

from __future__ import annotations

import torch
from dataclasses import dataclass, field
from typing import Any

from bavr.core.types import BAVRState, Discrepancy, AttributionResult


# ---------------------------------------------------------------------------
# AdapterContext
# ---------------------------------------------------------------------------

@dataclass
class AdapterContext:
    """Optional contextual information supplied by the external system.

    The adapter must tolerate context being None.
    This dataclass makes context explicit when provided.

    Attributes:
        metadata:    Arbitrary metadata.
        step:        Recurrence step index.
        device:      Target device for encoding (e.g., 'cpu', 'cuda').
        dtype:       Target dtype for encoding (e.g., 'float32').
        batch_index: Sample index in a batch, if applicable.
    """

    metadata: dict[str, Any] = field(default_factory=dict)
    step: int | None = None
    device: str | torch.device | None = None
    dtype: torch.dtype | None = None
    batch_index: int | None = None


# ---------------------------------------------------------------------------
# AdapterFeedback
# ---------------------------------------------------------------------------

@dataclass
class AdapterFeedback:
    """Structured feedback extracted from a BAVR step.

    Mirrors what the actual BAVR StepResult produces, without inventing
    values that BAVR does not return on the accepted path.

    Attributes:
        accepted:               Whether the protocol accepted.
        step:                   The recurrence step index.
        terminated_by_budget:   Whether budget was exhausted.
        discrepancy:            The structured discrepancy (always present).
        discrepancy_embedding:  Continuous embedding of discrepancy (rejected only).
        attribution:            Responsibility attribution (rejected only).
        correction_seed:        Initial correction seeds (rejected only).
        transported_correction:  Transported corrections (rejected only).
        metadata:               Extra information from the protocol result.
    """

    accepted: bool
    step: int
    terminated_by_budget: bool = False

    # Always present
    discrepancy: Discrepancy | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # Only present on rejected path
    discrepancy_embedding: torch.Tensor | None = None
    attribution: AttributionResult | None = None
    correction_seed: torch.Tensor | None = None
    transported_correction: torch.Tensor | None = None

    # Provisional and corrected state (for transparency)
    provisional_hidden: torch.Tensor | None = None
    corrected_hidden: torch.Tensor | None = None

    @classmethod
    def from_step_result(cls, step_result: Any) -> AdapterFeedback:
        """Construct AdapterFeedback from a bavr StepResult.

        Args:
            step_result: A ``bavr.core.types.StepResult`` instance.

        Returns:
            An ``AdapterFeedback`` populated from the actual BAVR output.
        """
        prov_hidden = None
        if (step_result.propagation_result is not None
                and step_result.propagation_result.provisional_hidden is not None):
            prov_hidden = step_result.propagation_result.provisional_hidden

        return cls(
            accepted=step_result.accepted,
            step=step_result.state.step,
            terminated_by_budget=False,  # set by runner from RunResult context
            discrepancy=step_result.protocol_result.discrepancy,
            metadata=step_result.protocol_result.metadata,
            discrepancy_embedding=step_result.discrepancy_embedding,
            attribution=step_result.attribution,
            correction_seed=step_result.correction_seed,
            transported_correction=step_result.transported_correction,
            provisional_hidden=prov_hidden,
            corrected_hidden=step_result.state.hidden,
        )


# ---------------------------------------------------------------------------
# DecodedOutput
# ---------------------------------------------------------------------------

@dataclass
class DecodedOutput:
    """Generic decoded result from the adapter.

    Attributes:
        value:    The decoded external representation.
        feedback: BAVR feedback associated with this decoding.
        metadata: Extra information.
    """

    value: Any
    feedback: AdapterFeedback
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# AdapterStepResult
# ---------------------------------------------------------------------------

@dataclass
class AdapterStepResult:
    """Result of a single adapter-managed step.

    Contains the decoded external value, control information, and full
    BAVR internals for transparency.
    """

    external_value: Any
    control: Any
    feedback: AdapterFeedback
    bavr_state: BAVRState
    raw_step_result: Any  # bavr StepResult — kept for transparency


# ---------------------------------------------------------------------------
# AdapterRunResult
# ---------------------------------------------------------------------------

@dataclass
class AdapterRunResult:
    """Result of a complete adapter-managed run.

    Attributes:
        accepted:             Whether the final state was accepted.
        terminated_by_budget: Whether budget was exhausted.
        steps:                All intermediate AdapterStepResult objects.
        final_external_value: The final decoded external value.
        final_control:        The final control output.
        final_state:          The final BAVRState.
        raw_run_result:       The raw bavr RunResult for transparency.
    """

    accepted: bool
    terminated_by_budget: bool
    steps: list[AdapterStepResult] = field(default_factory=list)
    final_external_value: Any = None
    final_control: Any = None
    final_state: BAVRState | None = None
    raw_run_result: Any = None  # bavr RunResult


# ---------------------------------------------------------------------------
# AdapterSession
# ---------------------------------------------------------------------------

@dataclass
class AdapterSession:
    """Lifecycle state for adapter-managed recurrence.

    Tracks external state across an adapter-managed session without
    interpreting memory or history semantically.
    """

    external_state: Any = None
    bavr_state: BAVRState | None = None
    context: AdapterContext | None = None
    history: list[AdapterStepResult] = field(default_factory=list)
    current_step: int = 0
