#!/usr/bin/env python3
"""Structured adapter example — demonstrates BAVRAdapterRunner with structured I/O.

Flow:

    list of units
      → CallableUnitEncoder
      → StructuredStateEncoder
      → BAVR
      → StructuredStateDecoder
      → list of decoded units

Uses a norm-threshold protocol compatible with bavr-core.
"""

from __future__ import annotations

import sys
import os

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

from bavr_adapters.core.interfaces import UnitDecoder
from bavr_adapters.core.types import AdapterContext, AdapterFeedback
from bavr_adapters.encoding.structured import CallableUnitEncoder, StructuredStateEncoder
from bavr_adapters.decoding.structured import StructuredStateDecoder
from bavr_adapters.decoding.control import DefaultControlDecoder
from bavr_adapters.integration.adapter import BAVRAdapter
from bavr_adapters.integration.runner import BAVRAdapterRunner


# ---------------------------------------------------------------------------
# Toy Protocol
# ---------------------------------------------------------------------------

class NormThresholdProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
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
# Domain-specific unit encoder / decoder
# ---------------------------------------------------------------------------

def my_unit_encoder(unit: str, context: AdapterContext | None) -> torch.Tensor:
    """Map a string unit to a vector via hashing."""
    torch.manual_seed(hash(unit) % (2**31))
    return torch.randn(8) * 0.5


class SimpleUnitDecoder(UnitDecoder):
    """Decode a hidden vector back into a string label."""

    def decode_unit(
        self,
        hidden: torch.Tensor,
        feedback: AdapterFeedback,
        unit_index: int,
        context: AdapterContext | None = None,
    ) -> str:
        norm = hidden.norm().item()
        return f"unit_{unit_index}(norm={norm:.3f})"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("BAVR Adapter Example — Structured I/O")
    print("=" * 60)

    d = 8
    threshold = 100.0  # generous threshold for demonstration
    protocol = NormThresholdProtocol(threshold=threshold)

    engine = BAVR(
        propagator=AttentionStatePropagator(d, num_heads=2),
        protocol=protocol,
        discrepancy_encoder=MLPDiscrepancyEncoder(discrepancy_dim=1, hidden_dim=16, d_delta=8),
        attributor=GradientResponsibilityAttributor(protocol),
        injector=WeightedCorrectionInjector(d_delta=8, hidden_dim=d),
        transporter=BidirectionalCorrectionTransport(d, num_steps=2),
        corrector=GatedStateCorrector(d, d_delta=8),
        stopping_controller=MaxStepStoppingController(max_steps=10),
    )

    # Build adapter with structured encoding
    adapter = BAVRAdapter(
        encoder=StructuredStateEncoder(
            unit_encoder=CallableUnitEncoder(my_unit_encoder),
        ),
        state_decoder=StructuredStateDecoder(unit_decoder=SimpleUnitDecoder()),
        control_decoder=DefaultControlDecoder(),
    )

    runner = BAVRAdapterRunner(engine=engine, adapter=adapter)

    # External state: a list of string units
    units = ["alpha", "beta", "gamma", "delta"]

    print(f"Input units: {units}")
    print(f"Threshold:   {threshold}")
    print()

    result = runner.run(units, max_steps=10)

    print(f"Accepted:     {result.accepted}")
    print(f"Steps:        {len(result.raw_run_result.steps)}")
    print(f"Control:      should_continue={result.final_control.should_continue}")
    print(f"Final decoded units:")
    for i, val in enumerate(result.final_external_value):
        print(f"  [{i}] {val}")
    print()
    print("=" * 60)
    print("Structured adapter example complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
