"""Core data types for the BAVR architecture.

Every architectural object in the BAVR recurrence is represented by an explicit
typed dataclass.  No untyped dictionaries are passed through the pipeline.
"""

from __future__ import annotations

import torch
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

@dataclass
class BAVRState:
    """Continuous latent state system.

    Represents H ∈ R^{N × d} (unbatched) or H ∈ R^{B × N × d} (batched)
    together with a recurrence step counter.

    Attributes:
        hidden: Tensor of shape [N, hidden_dim] or [B, N, hidden_dim].
        step:   Current outer recurrence index k.
        active_mask: Optional boolean mask [N] or [B, N]. False = inactive/padded.
    """
    hidden: torch.Tensor
    step: int = 0
    active_mask: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.hidden, torch.Tensor):
            raise TypeError(f"hidden must be a torch.Tensor, got {type(self.hidden)}")
        if self.hidden.ndim not in (2, 3):
            raise ValueError(
                f"hidden must be 2-D [N, d] or 3-D [B, N, d], got {self.hidden.ndim}-D tensor "
                f"with shape {list(self.hidden.shape)}"
            )
        if self.hidden.shape[-2] == 0 or self.hidden.shape[-1] == 0:
            raise ValueError(
                f"hidden must have non-zero N and d, got {list(self.hidden.shape)}"
            )
        if self.active_mask is not None:
            expected_ndim = self.hidden.ndim - 1  # [N] or [B, N]
            if self.active_mask.ndim != expected_ndim:
                raise ValueError(
                    f"active_mask must be {expected_ndim}-D, got {self.active_mask.ndim}-D"
                )
            if self.active_mask.shape != self.hidden.shape[:-1]:
                raise ValueError(
                    f"active_mask shape {list(self.active_mask.shape)} must match "
                    f"hidden batch/unit dims {list(self.hidden.shape[:-1])}"
                )

    @property
    def is_batched(self) -> bool:
        return self.hidden.ndim == 3

    @property
    def batch_size(self) -> int:
        return self.hidden.shape[0] if self.is_batched else 0

    @property
    def num_units(self) -> int:
        return self.hidden.shape[-2]

    @property
    def hidden_dim(self) -> int:
        return self.hidden.shape[-1]

    @property
    def device(self) -> torch.device:
        return self.hidden.device

    @property
    def dtype(self) -> torch.dtype:
        return self.hidden.dtype


# ---------------------------------------------------------------------------
# Propagation result
# ---------------------------------------------------------------------------

@dataclass
class PropagationResult:
    """Output of the state propagation (message flow) step.

    Attributes:
        provisional_hidden: H_hat^{(k+1)} ∈ R^{N × d} or R^{B × N × d}
        influence_matrix:   A^{(k)} ∈ R^{N × N} or R^{B × N × N}
    """
    provisional_hidden: torch.Tensor
    influence_matrix: torch.Tensor

    def __post_init__(self) -> None:
        # Validate shapes match
        if self.provisional_hidden.ndim == 2:
            N = self.provisional_hidden.shape[0]
            if self.influence_matrix.shape != (N, N):
                raise ValueError(
                    f"influence_matrix must be [{N}, {N}], "
                    f"got {list(self.influence_matrix.shape)}"
                )
        elif self.provisional_hidden.ndim == 3:
            B, N, d = self.provisional_hidden.shape
            if self.influence_matrix.shape != (B, N, N):
                raise ValueError(
                    f"influence_matrix must be [{B}, {N}, {N}], "
                    f"got {list(self.influence_matrix.shape)}"
                )


# ---------------------------------------------------------------------------
# Discrepancy
# ---------------------------------------------------------------------------

@dataclass
class Discrepancy:
    """Deterministic discrepancy vector Δ ∈ R^M or R^{B × M}.

    Attributes:
        values:  Non-negative tensor of shape [M] or [B, M].
        labels:  Optional human-readable labels for each constraint.
    """
    values: torch.Tensor
    labels: list[str] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.values, torch.Tensor):
            raise TypeError(f"values must be a torch.Tensor, got {type(self.values)}")
        if self.values.ndim not in (1, 2):
            raise ValueError(
                f"values must be 1-D [M] or 2-D [B, M], got {self.values.ndim}-D tensor"
            )
        if self.values.numel() == 0:
            raise ValueError("values must have at least one element (M >= 1)")
        if self.labels is not None and self.values.ndim == 1 and len(self.labels) != self.values.numel():
            raise ValueError(
                f"labels length ({len(self.labels)}) must match "
                f"values length ({self.values.numel()})"
            )

    @property
    def is_batched(self) -> bool:
        return self.values.ndim == 2

    @property
    def num_violations(self) -> int:
        return int(self.values.shape[-1])

    @property
    def total_magnitude(self) -> float:
        return float(self.values.sum().item())


# ---------------------------------------------------------------------------
# Protocol result
# ---------------------------------------------------------------------------

@dataclass
class ProtocolResult:
    """Result of the deterministic protocol evaluation.

    Attributes:
        accepted:   Whether the candidate state satisfies the protocol.
        discrepancy: The structured discrepancy (always present).
        metadata:   Arbitrary extra information (weight vector, diagnostics, …).
    """
    accepted: bool
    discrepancy: Discrepancy
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Attribution result
# ---------------------------------------------------------------------------

@dataclass
class AttributionResult:
    """Responsibility attribution output.

    Attributes:
        node_scores: r_i for each unit i. Shape [N] or [B, N]. Non-negative, sums ≈ 1.
        edge_scores: Optional r_{ij} pair-wise scores. Shape [N, N] or [B, N, N].
    """
    node_scores: torch.Tensor
    edge_scores: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.node_scores.ndim not in (1, 2):
            raise ValueError(
                f"node_scores must be 1-D [N] or 2-D [B, N], got {self.node_scores.ndim}-D"
            )


# ---------------------------------------------------------------------------
# Step result
# ---------------------------------------------------------------------------

@dataclass
class StepResult:
    """Full output of a single BAVR step.

    Populated fields depend on whether the protocol accepted the state.
    When accepted, only the state-level results are populated.
    When rejected, the full correction pipeline outputs are included.
    """
    state: BAVRState
    accepted: bool
    protocol_result: ProtocolResult
    propagation_result: PropagationResult | None = None

    # Correction pipeline (only when rejected)
    discrepancy_embedding: torch.Tensor | None = None
    attribution: AttributionResult | None = None
    correction_seed: torch.Tensor | None = None
    transported_correction: torch.Tensor | None = None

    # Diagnostics
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Run result
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    """Output of a complete BAVR run (one or more outer recurrences).

    Attributes:
        final_state:         The last BAVRState produced.
        accepted:            Whether the final state passed the protocol.
        terminated_by_budget: True when max_steps was exhausted.
        steps:               All intermediate StepResult objects.
    """
    final_state: BAVRState
    accepted: bool
    terminated_by_budget: bool
    steps: list[StepResult] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Trajectory (for unrolling)
# ---------------------------------------------------------------------------

@dataclass
class Trajectory:
    """Complete trajectory from a BAVR unroll.

    Contains all intermediate states, discrepancies, responsibilities,
    and corrections across K recurrence steps.

    Attributes:
        states:                H^{(0)} ... H^{(K)}, list of BAVRState.
        provisional_states:    H_hat^{(1)} ... H_hat^{(K)}, list of tensors.
        discrepancies:         Δ^{(0)} ... Δ^{(K-1)}, list of Discrepancy.
        responsibilities:      R^{(0)} ... R^{(K-1)}, list of AttributionResult.
        correction_seeds:      C^{(0,0)} ... C^{(K-1,0)}, list of tensors.
        transported_corrections: C^{(0,L)} ... C^{(K-1,L)}, list of tensors.
        accepted_flags:        bool per step.
        diagnostics:           Per-step diagnostic dictionaries.
    """
    states: list[BAVRState] = field(default_factory=list)
    provisional_states: list[torch.Tensor] = field(default_factory=list)
    discrepancies: list[Discrepancy] = field(default_factory=list)
    responsibilities: list[AttributionResult | None] = field(default_factory=list)
    correction_seeds: list[torch.Tensor | None] = field(default_factory=list)
    transported_corrections: list[torch.Tensor | None] = field(default_factory=list)
    accepted_flags: list[bool] = field(default_factory=list)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)

    @property
    def num_steps(self) -> int:
        return len(self.states) - 1

    @property
    def final_accepted(self) -> bool:
        return self.accepted_flags[-1] if self.accepted_flags else False

    def to_dict(self) -> dict[str, Any]:
        """Export scalar diagnostics as JSON-serializable dict."""
        return {
            "num_steps": self.num_steps,
            "final_accepted": self.final_accepted,
            "accepted_flags": self.accepted_flags,
            "diagnostics": self.diagnostics,
        }
