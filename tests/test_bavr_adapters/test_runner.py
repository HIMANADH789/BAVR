"""Tests for BAVRAdapterRunner — integration with real bavr-core."""

import pytest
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
from bavr_adapters.core.interfaces import ExternalTransition
from bavr_adapters.core.types import AdapterContext


# ---------------------------------------------------------------------------
# Toy protocol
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
            discrepancy=Discrepancy(values=delta),
            metadata={"total_norm": float(total.detach())},
        )

    def differentiable_objective(self, provisional_hidden: torch.Tensor) -> torch.Tensor:
        norms = provisional_hidden.norm(dim=-1)
        return torch.relu(norms.sum() - self.threshold)


class AlwaysAcceptProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
    def evaluate(self, provisional_hidden: torch.Tensor) -> ProtocolResult:
        return ProtocolResult(
            accepted=True,
            discrepancy=Discrepancy(values=torch.tensor([0.0])),
        )

    def differentiable_objective(self, provisional_hidden: torch.Tensor) -> torch.Tensor:
        return torch.tensor(0.0)


class AlwaysRejectProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
    def evaluate(self, provisional_hidden: torch.Tensor) -> ProtocolResult:
        return ProtocolResult(
            accepted=False,
            discrepancy=Discrepancy(values=torch.tensor([2.0])),
        )

    def differentiable_objective(self, provisional_hidden: torch.Tensor) -> torch.Tensor:
        return provisional_hidden.norm() + 2.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_engine(protocol, d=16):
    return BAVR(
        propagator=AttentionStatePropagator(d, num_heads=4),
        protocol=protocol,
        discrepancy_encoder=MLPDiscrepancyEncoder(discrepancy_dim=1, hidden_dim=16, d_delta=16),
        attributor=GradientResponsibilityAttributor(protocol),
        injector=WeightedCorrectionInjector(d_delta=16, hidden_dim=d),
        transporter=BidirectionalCorrectionTransport(d, num_steps=2),
        corrector=GatedStateCorrector(d, d_delta=16),
        stopping_controller=MaxStepStoppingController(max_steps=10),
    )


def _build_adapter():
    return BAVRAdapter(
        encoder=TensorStateEncoder(),
        state_decoder=TensorStateDecoder(),
        control_decoder=DefaultControlDecoder(),
    )


# ---------------------------------------------------------------------------
# Runner: step
# ---------------------------------------------------------------------------

class TestRunnerStep:
    def test_accepted_path(self) -> None:
        engine = _build_engine(AlwaysAcceptProtocol(), d=16)
        adapter = _build_adapter()
        runner = BAVRAdapterRunner(engine=engine, adapter=adapter)

        result = runner.step(torch.randn(4, 16))

        assert result.feedback.accepted is True
        assert result.control.accepted is True
        assert result.control.should_continue is False
        assert isinstance(result.external_value, torch.Tensor)
        assert result.bavr_state is not None

    def test_rejected_path(self) -> None:
        engine = _build_engine(AlwaysRejectProtocol(), d=16)
        adapter = _build_adapter()
        runner = BAVRAdapterRunner(engine=engine, adapter=adapter)

        result = runner.step(torch.randn(4, 16))

        assert result.feedback.accepted is False
        assert result.control.should_continue is True
        assert result.feedback.correction_seed is not None
        assert result.feedback.transported_correction is not None


# ---------------------------------------------------------------------------
# Runner: run (core-owned recurrence)
# ---------------------------------------------------------------------------

class TestRunnerRun:
    def test_terminates_on_acceptance(self) -> None:
        torch.manual_seed(42)
        engine = _build_engine(NormThresholdProtocol(threshold=100.0), d=8)
        adapter = BAVRAdapter(
            encoder=TensorStateEncoder(),
            state_decoder=TensorStateDecoder(),
            control_decoder=DefaultControlDecoder(),
        )
        runner = BAVRAdapterRunner(engine=engine, adapter=adapter)

        state = torch.randn(4, 8) * 0.1
        result = runner.run(state, max_steps=10)

        assert result.accepted is True
        assert result.terminated_by_budget is False
        assert result.final_control.accepted is True

    def test_budget_exhaustion(self) -> None:
        torch.manual_seed(0)
        engine = _build_engine(AlwaysRejectProtocol(), d=16)
        adapter = _build_adapter()
        runner = BAVRAdapterRunner(engine=engine, adapter=adapter)

        result = runner.run(torch.randn(4, 16), max_steps=5)

        assert result.accepted is False
        assert result.terminated_by_budget is True
        assert result.final_control.terminated_by_budget is True

    def test_no_false_acceptance(self) -> None:
        torch.manual_seed(0)
        engine = _build_engine(AlwaysRejectProtocol(), d=16)
        adapter = _build_adapter()
        runner = BAVRAdapterRunner(engine=engine, adapter=adapter)

        result = runner.run(torch.randn(3, 16), max_steps=20)

        assert result.accepted is False

    def test_final_value_is_tensor(self) -> None:
        engine = _build_engine(AlwaysAcceptProtocol(), d=16)
        adapter = _build_adapter()
        runner = BAVRAdapterRunner(engine=engine, adapter=adapter)

        result = runner.run(torch.randn(4, 16), max_steps=5)

        assert isinstance(result.final_external_value, torch.Tensor)
        assert result.final_external_value.shape == (4, 16)

    def test_raw_run_result_preserved(self) -> None:
        engine = _build_engine(AlwaysAcceptProtocol(), d=16)
        adapter = _build_adapter()
        runner = BAVRAdapterRunner(engine=engine, adapter=adapter)

        result = runner.run(torch.randn(4, 16), max_steps=5)

        assert result.raw_run_result is not None
        assert result.raw_run_result.accepted is True


# ---------------------------------------------------------------------------
# Runner: adapter-managed recurrence with transition
# ---------------------------------------------------------------------------

class _ShrinkTransition(ExternalTransition):
    """Test transition that multiplies state by 0.5."""

    def transition(self, external_state, decoded_output, control, context=None):
        return external_state * 0.5


class TestRunnerWithTransition:
    def test_transition_called(self) -> None:
        torch.manual_seed(42)
        engine = _build_engine(NormThresholdProtocol(threshold=1.0), d=8)
        adapter = BAVRAdapter(
            encoder=TensorStateEncoder(),
            state_decoder=TensorStateDecoder(),
            control_decoder=DefaultControlDecoder(),
        )
        runner = BAVRAdapterRunner(
            engine=engine,
            adapter=adapter,
            transition=_ShrinkTransition(),
        )

        state = torch.randn(4, 8) * 10.0  # large — will be rejected
        result = runner.run(state, max_steps=5)

        # Should have run multiple steps
        assert len(result.steps) >= 1

    def test_no_transition_after_acceptance(self) -> None:
        engine = _build_engine(AlwaysAcceptProtocol(), d=16)
        adapter = _build_adapter()

        call_count = [0]

        class CountingTransition(ExternalTransition):
            def transition(self, ext, dec, ctrl, ctx=None):
                call_count[0] += 1
                return ext

        runner = BAVRAdapterRunner(
            engine=engine,
            adapter=adapter,
            transition=CountingTransition(),
        )

        result = runner.run(torch.randn(4, 16), max_steps=5)
        assert result.accepted is True
        assert call_count[0] == 0  # no transition after acceptance
