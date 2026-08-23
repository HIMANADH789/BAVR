"""Default control representation and decoder.

BAVRControl is a neutral, structured representation of what happened
inside BAVR.  It is NOT application-specific control — it is simply
a typed container for BAVR's recurrence feedback.

DefaultControlDecoder converts AdapterFeedback into BAVRControl.

Rules:
- should_continue is False if accepted
- should_continue is False if terminated_by_budget
- otherwise should_continue=True
- never claim acceptance unless BAVR actually accepted
- never create correction tensors for an accepted path
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from bavr_adapters.core.interfaces import ControlDecoder
from bavr_adapters.core.types import AdapterContext, AdapterFeedback


# ---------------------------------------------------------------------------
# BAVRControl
# ---------------------------------------------------------------------------

@dataclass
class BAVRControl:
    """Structured representation of BAVR recurrence feedback.

    This is NOT application-specific.  It is a typed container for what
    BAVR produced, usable by any future system that needs to inspect
    the recurrence state.

    Attributes:
        accepted:               Whether the protocol accepted.
        should_continue:        Whether the recurrence should continue.
        recurrence_step:        The current step index.
        terminated_by_budget:   Whether budget was exhausted.
        discrepancy:            The structured discrepancy (always present).
        node_responsibility:    Per-unit responsibility scores (rejected only).
        edge_responsibility:    Pairwise responsibility (rejected only).
        correction_seed:        Initial correction seeds (rejected only).
        transported_correction:  Transported corrections (rejected only).
        metadata:               Extra information.
    """

    accepted: bool
    should_continue: bool
    recurrence_step: int
    terminated_by_budget: bool

    # Always present
    discrepancy: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # Only on rejected path
    node_responsibility: torch.Tensor | None = None
    edge_responsibility: torch.Tensor | None = None
    correction_seed: torch.Tensor | None = None
    transported_correction: torch.Tensor | None = None


# ---------------------------------------------------------------------------
# DefaultControlDecoder
# ---------------------------------------------------------------------------

class DefaultControlDecoder(ControlDecoder):
    """Converts AdapterFeedback into a BAVRControl.

    This is the reference implementation.  Future applications may
    provide their own ControlDecoder that produces domain-specific
    control objects.
    """

    def decode_control(
        self,
        feedback: AdapterFeedback,
        context: AdapterContext | None = None,
    ) -> BAVRControl:
        """Decode feedback into a BAVRControl.

        Args:
            feedback: BAVR feedback.
            context:  Optional context (unused in default implementation).

        Returns:
            A ``BAVRControl`` summarising the recurrence state.
        """
        # Determine should_continue
        if feedback.accepted:
            should_continue = False
        elif feedback.terminated_by_budget:
            should_continue = False
        else:
            should_continue = True

        # Extract node/edge responsibility from attribution
        node_resp = None
        edge_resp = None
        if feedback.attribution is not None:
            node_resp = feedback.attribution.node_scores
            edge_resp = feedback.attribution.edge_scores

        return BAVRControl(
            accepted=feedback.accepted,
            should_continue=should_continue,
            recurrence_step=feedback.step,
            terminated_by_budget=feedback.terminated_by_budget,
            discrepancy=feedback.discrepancy,
            metadata=feedback.metadata,
            node_responsibility=node_resp,
            edge_responsibility=edge_resp,
            correction_seed=feedback.correction_seed,
            transported_correction=feedback.transported_correction,
        )
