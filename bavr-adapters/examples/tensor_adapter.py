#!/usr/bin/env python3
"""Tensor adapter example — demonstrates BAVRAdapterRunner with tensor I/O.

Flow:

    tensor
      → TensorStateEncoder
      → BAVRAdapterRunner (core-owned recurrence)
      → TensorStateDecoder
      → tensor

Uses a norm-threshold protocol compatible with bavr-core.
"""

from __future__ import annotations

import sys
import os

# Ensure imports work from this directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bavr"))

import torch

from bavr import BAVR, BAVRState, Discrepancy, ProtocolResult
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

from bavr_adapters.encoding.tensor import TensorStateEncoder
from bavr_adapters.decoding.base import TensorStateDecoder
from bavr_adapters.decoding.control import DefaultControlDecoder
from bavr_adapters.integration.adapter import BAVRAdapter
from bavr_adapters.integration.runner import BAVRAdapterRunner
from bavr_adapters.core.types import AdapterContext


# ---------------------------------------------------------------------------
# Toy Protocol
# ---------------------------------------------------------------------------

class NormThresholdProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
    """Protocol: sum of unit norms must be below threshold."""

    def __init__(self, threshold: float = 5.0) -> None:
        self.threshold = threshold

    def evaluate(self, provisional_hidden: torch.Tensor) -> ProtocolResult:
        norms = provisional_hidden.norm(dim=-1)
        total = norms.sum()
        accepted = float(total.detach()) <= self.threshold
        delta = torch.tensor(
            [max(0.0, float(total.detach()) - self.threshold)],
            dtype=provisional_hidden.dtype,
        )
        return ProtocolResult(
            accepted=accepted,
            discrepancy=Discrepancy(values=delta, labels=["total_norm_excess"]),
            metadata={"total_norm": float(total.detach())},
        )

    def differentiable_objective(self, provisional_hidden: torch.Tensor) -> torch.Tensor:
        norms = provisional_hidden.norm(dim=-1)
        return torch.relu(norms.sum() - self.threshold)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("BAVR Adapter Example — Tensor I/O")
    print("=" * 60)

    # Build BAVR engine
    d = 16
    threshold = 5.0
    protocol = NormThresholdProtocol(threshold=threshold)

    engine = BAVR(
        propagator=AttentionStatePropagator(d, num_heads=4),
        protocol=protocol,
        discrepancy_encoder=MLPDiscrepancyEncoder(discrepancy_dim=1, hidden_dim=16, d_delta=16),
        attributor=GradientResponsibilityAttributor(protocol),
        injector=WeightedCorrectionInjector(d_delta=16, hidden_dim=d),
        transporter=BidirectionalCorrectionTransport(d, num_steps=2),
        corrector=GatedStateCorrector(d, d_delta=16),
        stopping_controller=MaxStepStoppingController(max_steps=10),
    )

    # Build adapter
    adapter = BAVRAdapter(
        encoder=TensorStateEncoder(),
        state_decoder=TensorStateDecoder(),
        control_decoder=DefaultControlDecoder(),
    )

    # Build runner (core-owned recurrence)
    runner = BAVRAdapterRunner(engine=engine, adapter=adapter)

    # External state: a tensor with large values (will violate threshold)
    external_state = torch.randn(4, d) * 2.0

    print(f"Input shape:  {external_state.shape}")
    print(f"Input norm:   {external_state.norm():.4f}")
    print(f"Threshold:    {threshold}")
    print()

    # Run (core-owned recurrence)
    result = runner.run(external_state, max_steps=10)

    print(f"Accepted:     {result.accepted}")
    print(f"Budget used:  {len(result.raw_run_result.steps)} steps")
    print(f"Final norm:   {result.final_external_value.norm():.4f}")
    print(f"Control should_continue: {result.final_control.should_continue}")
    print(f"Control accepted: {result.final_control.accepted}")
    print(f"Terminated by budget: {result.terminated_by_budget}")
    print()

    # Step-by-step breakdown
    print("Step breakdown:")
    for i, step in enumerate(result.raw_run_result.steps):
        total_norm = step.protocol_result.metadata.get("total_norm", 0.0)
        status = "ACCEPTED" if step.accepted else "REJECTED"
        print(f"  Step {i}: {status}  total_norm={total_norm:.4f}")

    print()
    print("=" * 60)
    print("Tensor adapter example complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
