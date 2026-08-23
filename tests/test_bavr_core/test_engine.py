"""Tests for the BAVR engine — single step and full run."""

import pytest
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
# Toy protocols
# ---------------------------------------------------------------------------

class AlwaysAcceptProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
    """Always accepts — for testing the accepted path."""

    def evaluate(self, provisional_hidden: torch.Tensor) -> ProtocolResult:
        return ProtocolResult(
            accepted=True,
            discrepancy=Discrepancy(values=torch.tensor([0.0])),
        )

    def differentiable_objective(self, provisional_hidden: torch.Tensor) -> torch.Tensor:
        return torch.tensor(0.0)


class AlwaysRejectProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
    """Always rejects with a fixed discrepancy — for testing the rejected path."""

    def evaluate(self, provisional_hidden: torch.Tensor) -> ProtocolResult:
        return ProtocolResult(
            accepted=False,
            discrepancy=Discrepancy(values=torch.tensor([2.0, 1.0, 0.5])),
        )

    def differentiable_objective(self, provisional_hidden: torch.Tensor) -> torch.Tensor:
        # Must depend on provisional_hidden so gradients can flow
        return provisional_hidden.norm() + 3.5


class NormThresholdProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
    """Protocol that eventually accepts as norms decrease."""

    def __init__(self, threshold: float = 5.0) -> None:
        self.threshold = threshold

    def evaluate(self, provisional_hidden: torch.Tensor) -> ProtocolResult:
        norms = provisional_hidden.norm(dim=-1)
        total = norms.sum()
        accepted = float(total.detach()) <= self.threshold
        delta = torch.tensor([max(0.0, float(total.detach()) - self.threshold)])
        return ProtocolResult(
            accepted=accepted,
            discrepancy=Discrepancy(values=delta, labels=["excess"]),
            metadata={"total_norm": float(total.detach())},
        )

    def differentiable_objective(self, provisional_hidden: torch.Tensor) -> torch.Tensor:
        norms = provisional_hidden.norm(dim=-1)
        return torch.relu(norms.sum() - self.threshold)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_bavr(protocol: DeterministicProtocol, d: int = 16) -> BAVR:
    """Build a small BAVR system with the given protocol."""
    return BAVR(
        propagator=AttentionStatePropagator(d, num_heads=4),
        protocol=protocol,
        discrepancy_encoder=MLPDiscrepancyEncoder(discrepancy_dim=3, hidden_dim=16, d_delta=16),
        attributor=GradientResponsibilityAttributor(protocol),
        injector=WeightedCorrectionInjector(d_delta=16, hidden_dim=d),
        transporter=BidirectionalCorrectionTransport(d, num_steps=2),
        corrector=GatedStateCorrector(d, d_delta=16),
        stopping_controller=MaxStepStoppingController(max_steps=10),
    )


# ---------------------------------------------------------------------------
# Tests: single step
# ---------------------------------------------------------------------------

class TestBAVRStep:
    def test_accepted_bypasses_correction(self) -> None:
        """When accepted, no correction outputs should be populated."""
        torch.manual_seed(0)
        bavr = _build_bavr(AlwaysAcceptProtocol(), d=16)
        state = initial_state(4, 16)

        result = bavr.step(state)

        assert result.accepted is True
        assert result.propagation_result is not None
        assert result.attribution is None
        assert result.correction_seed is None
        assert result.transported_correction is None
        assert result.discrepancy_embedding is None

    def test_rejected_executes_full_pipeline(self) -> None:
        """When rejected, the full correction pipeline should execute."""
        torch.manual_seed(0)
        bavr = _build_bavr(AlwaysRejectProtocol(), d=16)
        state = initial_state(4, 16)

        result = bavr.step(state)

        assert result.accepted is False
        assert result.propagation_result is not None
        assert result.attribution is not None
        assert result.correction_seed is not None
        assert result.transported_correction is not None
        assert result.discrepancy_embedding is not None

    def test_step_increments(self) -> None:
        torch.manual_seed(0)
        bavr = _build_bavr(AlwaysRejectProtocol(), d=16)
        state = initial_state(4, 16)
        assert state.step == 0

        result = bavr.step(state)
        assert result.state.step == 1


# ---------------------------------------------------------------------------
# Tests: full run
# ---------------------------------------------------------------------------

class TestBAVRRun:
    def test_terminates_on_acceptance(self) -> None:
        """The run should stop when the protocol accepts."""
        torch.manual_seed(42)
        bavr = _build_bavr(AlwaysAcceptProtocol(), d=16)
        state = initial_state(4, 16)

        result = bavr.run(state, max_steps=10)

        assert result.accepted is True
        assert result.terminated_by_budget is False
        assert len(result.steps) == 1

    def test_terminates_on_budget(self) -> None:
        """The run should stop after max_steps when never accepted."""
        torch.manual_seed(42)
        bavr = _build_bavr(AlwaysRejectProtocol(), d=16)
        state = initial_state(4, 16)

        result = bavr.run(state, max_steps=5)

        assert result.accepted is False
        assert result.terminated_by_budget is True
        assert len(result.steps) == 5

    def test_never_false_acceptance(self) -> None:
        """Even with many steps, budget exhaustion should not be called accepted."""
        torch.manual_seed(0)
        bavr = _build_bavr(AlwaysRejectProtocol(), d=16)
        state = initial_state(3, 16)

        result = bavr.run(state, max_steps=20)

        assert result.accepted is False

    def test_norm_threshold_converges(self) -> None:
        """With a generous threshold the system should converge within budget."""
        torch.manual_seed(7)
        d = 8
        bavr = _build_bavr(NormThresholdProtocol(threshold=100.0), d=d)
        state = BAVRState(
            hidden=torch.randn(4, d) * 0.01,
            step=0,
        )
        result = bavr.run(state, max_steps=20)
        assert result.accepted is True
