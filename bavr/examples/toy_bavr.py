#!/usr/bin/env python3
"""Toy BAVR example — demonstrates the complete recurrence on a synthetic system.

System:
    N = 4 interacting units
    d = 16 latent dimensionality
    Deterministic protocol: sum of unit norms must be within a target range.

This example exercises:
    1. Propagation (attention + GRU)
    2. Deterministic protocol evaluation
    3. Discrepancy encoding
    4. Gradient responsibility attribution
    5. Correction injection
    6. Bidirectional correction transport
    7. Gated state correction
    8. Outer recurrence loop with acceptance / budget exhaustion
"""

from __future__ import annotations

import sys
import os

# Ensure the package root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from bavr import BAVR, BAVRState, Discrepancy, ProtocolResult
from bavr.core.state import initial_state
from bavr.propagation import AttentionStatePropagator
from bavr.discrepancy import MLPDiscrepancyEncoder
from bavr.attribution import GradientResponsibilityAttributor
from bavr.correction import (
    WeightedCorrectionInjector,
    BidirectionalCorrectionTransport,
    GatedStateCorrector,
)
from bavr.control import MaxStepStoppingController
from bavr.protocol import DeterministicProtocol, DifferentiableProtocolMixin


# ---------------------------------------------------------------------------
# Toy Protocol
# ---------------------------------------------------------------------------

class ToyProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
    """Toy protocol: sum of unit norms must be below a threshold.

    Acceptance:  Σ_i ‖h_i‖_2  ≤  threshold
    Differentiable objective:  max(0, Σ_i ‖h_i‖_2 − threshold)
    """

    def __init__(self, threshold: float = 5.0) -> None:
        self.threshold = threshold

    def evaluate(
        self, provisional_hidden: torch.Tensor
    ) -> ProtocolResult:
        norms = provisional_hidden.norm(dim=-1)  # [N]
        total_norm = norms.sum()
        accepted = float(total_norm.detach()) <= self.threshold
        delta = torch.tensor(
            [max(0.0, float(total_norm.detach()) - self.threshold)],
            dtype=provisional_hidden.dtype,
        )
        return ProtocolResult(
            accepted=accepted,
            discrepancy=Discrepancy(
                values=delta,
                labels=["total_norm_excess"],
            ),
            metadata={"total_norm": float(total_norm.detach())},
        )

    def differentiable_objective(
        self, provisional_hidden: torch.Tensor
    ) -> torch.Tensor:
        norms = provisional_hidden.norm(dim=-1)
        total = norms.sum()
        return torch.relu(total - self.threshold)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Hyperparameters
    N = 4
    d = 16
    max_steps = 20
    threshold = 5.0

    print("=" * 60)
    print("BAVR Toy Example")
    print("=" * 60)
    print(f"  Units:      N = {N}")
    print(f"  Hidden dim: d = {d}")
    print(f"  Max steps:  {max_steps}")
    print(f"  Threshold:  {threshold}")
    print()

    # Instantiate components
    protocol = ToyProtocol(threshold=threshold)

    bavr = BAVR(
        propagator=AttentionStatePropagator(d, num_heads=4),
        protocol=protocol,
        discrepancy_encoder=MLPDiscrepancyEncoder(discrepancy_dim=1, hidden_dim=16, d_delta=16),
        attributor=GradientResponsibilityAttributor(protocol),
        injector=WeightedCorrectionInjector(d_delta=16, hidden_dim=d),
        transporter=BidirectionalCorrectionTransport(d, num_steps=3),
        corrector=GatedStateCorrector(d, d_delta=16),
        stopping_controller=MaxStepStoppingController(max_steps=max_steps),
    )

    # Initial state with large values to trigger violations
    state = initial_state(N, d)
    state = BAVRState(
        hidden=torch.randn(N, d) * 2.0,  # intentionally large
        step=0,
    )

    print("Running BAVR recurrence...")
    print("-" * 60)

    result = bavr.run(state, max_steps=max_steps)

    for i, step_result in enumerate(result.steps):
        total_norm = step_result.protocol_result.metadata.get("total_norm", 0.0)
        status = "ACCEPTED" if step_result.accepted else "REJECTED"

        print(f"Recurrence {i}:")
        print(f"  Status:   {status}")
        print(f"  Total norm: {total_norm:.4f}  (threshold: {threshold})")
        print(f"  Discrepancy: {step_result.protocol_result.discrepancy.values.tolist()}")

        if step_result.attribution is not None:
            scores = step_result.attribution.node_scores.detach()
            print(f"  Responsibility: {scores.tolist()}")
        print()

    print("-" * 60)
    if result.accepted:
        print(f"Result: ACCEPTED after {len(result.steps)} recurrences")
    else:
        reason = "budget exhausted" if result.terminated_by_budget else "unknown"
        print(f"Result: NOT ACCEPTED ({reason} after {len(result.steps)} recurrences)")
    print("=" * 60)


if __name__ == "__main__":
    main()
