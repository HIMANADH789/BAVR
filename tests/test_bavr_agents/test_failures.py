"""Tests for failure scenarios."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch

from bavr.core.engine import BAVR
from bavr.core.types import BAVRState, Discrepancy, ProtocolResult
from bavr.propagation.attention import AttentionStatePropagator
from bavr.discrepancy.encoder import MLPDiscrepancyEncoder
from bavr.attribution.gradient import GradientResponsibilityAttributor
from bavr.correction.injection import WeightedCorrectionInjector
from bavr.correction.transport import BidirectionalCorrectionTransport
from bavr.correction.update import GatedStateCorrector
from bavr.control.stopping import MaxStepStoppingController
from bavr.protocol.base import DeterministicProtocol, DifferentiableProtocolMixin


from bavr_agents.agents.functional import FunctionalAgent
from bavr_agents.core.types import AgentIdentity
from bavr_agents.control.policies import FailurePolicy
from bavr_agents.integration.evaluator import BAVREvaluator
from bavr_agents.orchestration.coordinator import BAVROrchestrator


class ToyNormProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
    def __init__(self, threshold=5.0, num_units=4):
        self.threshold = threshold
        self.num_units = num_units

    def evaluate(self, provisional_hidden):
        norms = provisional_hidden.norm(dim=-1)
        violations = torch.relu(norms - self.threshold)
        return ProtocolResult(
            accepted=violations.sum().item() < 1e-6,
            discrepancy=Discrepancy(values=violations.detach()),
        )

    def differentiable_objective(self, provisional_hidden):
        norms = provisional_hidden.norm(dim=-1)
        return torch.relu(norms - self.threshold).sum()


def build_engine():
    n, d = 4, 16
    protocol = ToyNormProtocol(threshold=5.0, num_units=n)
    return BAVR(
        propagator=AttentionStatePropagator(hidden_dim=d),
        protocol=protocol,
        discrepancy_encoder=MLPDiscrepancyEncoder(discrepancy_dim=n, d_delta=d),
        attributor=GradientResponsibilityAttributor(protocol=protocol),
        injector=WeightedCorrectionInjector(d_delta=d, hidden_dim=d),
        transporter=BidirectionalCorrectionTransport(hidden_dim=d),
        corrector=GatedStateCorrector(hidden_dim=d, d_delta=d),
        stopping_controller=MaxStepStoppingController(max_steps=5),
    )


def test_agent_fail_fast():
    """Fail-fast policy raises on agent error during initialization."""
    engine = build_engine()
    evaluator = BAVREvaluator(engine=engine)

    def fail_fn(req):
        raise ValueError("boom")

    orchestrator = BAVROrchestrator(
        agents=[
            FunctionalAgent(AgentIdentity(agent_id="a1", name="A"), fail_fn),
        ],
        evaluator=evaluator,
        task="test",
        failure_policy=FailurePolicy.FAIL_FAST,
    )

    with pytest.raises(Exception):
        orchestrator.orchestrate()


def test_agent_retain_previous():
    """Retain-previous preserves result when revision fails."""
    engine = build_engine()
    evaluator = BAVREvaluator(engine=engine)

    def fn(req):
        if req.cycle > 0:
            raise RuntimeError("revision failed")
        return {"output": "ok", "state": "s"}

    orchestrator = BAVROrchestrator(
        agents=[
            FunctionalAgent(AgentIdentity(agent_id="a1", name="A"), fn),
        ],
        evaluator=evaluator,
        task="test",
        failure_policy=FailurePolicy.RETAIN_PREVIOUS,
        max_agent_cycles=3,
    )
    result = orchestrator.orchestrate()
    # Should complete without raising
    assert result.termination_reason is not None


def test_evaluator_error():
    """BAVR evaluator error propagates correctly."""
    # Use a converter that always raises
    def failing_converter(results):
        raise RuntimeError("conversion failed")

    engine = build_engine()
    evaluator = BAVREvaluator(engine=engine, state_converter=failing_converter)
    orchestrator = BAVROrchestrator(
        agents=[
            FunctionalAgent(AgentIdentity(agent_id="a1", name="A"), lambda r: {"output": "o", "state": "s"}),
        ],
        evaluator=evaluator,
        task="test",
        max_agent_cycles=3,
    )

    with pytest.raises(Exception):
        orchestrator.orchestrate()
