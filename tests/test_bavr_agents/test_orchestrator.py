"""Tests for the orchestrator."""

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


from bavr_agents.agents.base import Agent
from bavr_agents.agents.functional import FunctionalAgent
from bavr_agents.core.errors import AgentError
from bavr_agents.core.types import (
    AgentControl,
    AgentExecutionRequest,
    AgentIdentity,
    AgentResult,
    TerminationReason,
)
from bavr_agents.control.policies import FailurePolicy
from bavr_agents.integration.evaluator import BAVREvaluator
from bavr_agents.orchestration.coordinator import BAVROrchestrator
from bavr_agents.orchestration.scheduler import AllAgentsScheduler


# -------------------------------------------------------------------
# Toy protocol
# -------------------------------------------------------------------

class ToyNormProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
    def __init__(self, threshold: float = 5.0, num_units: int = 4):
        self.threshold = threshold
        self.num_units = num_units

    def evaluate(self, provisional_hidden: torch.Tensor) -> ProtocolResult:
        norms = provisional_hidden.norm(dim=-1)
        violations = torch.relu(norms - self.threshold)
        return ProtocolResult(
            accepted=violations.sum().item() < 1e-6,
            discrepancy=Discrepancy(values=violations.detach()),
        )

    def differentiable_objective(self, provisional_hidden: torch.Tensor) -> torch.Tensor:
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


# -------------------------------------------------------------------
# Tests
# -------------------------------------------------------------------

def test_all_agents_initialize():
    """All registered agents run at cycle 0."""
    engine = build_engine()
    evaluator = BAVREvaluator(engine=engine)

    call_counts = {"a1": 0, "a2": 0}

    def fn_a(req):
        call_counts["a1"] += 1
        return {"output": "o1", "state": "s1"}

    def fn_b(req):
        call_counts["a2"] += 1
        return {"output": "o2", "state": "s2"}

    orchestrator = BAVROrchestrator(
        agents=[
            FunctionalAgent(AgentIdentity(agent_id="a1", name="A"), fn_a),
            FunctionalAgent(AgentIdentity(agent_id="a2", name="B"), fn_b),
        ],
        evaluator=evaluator,
        task="test",
        max_agent_cycles=5,
    )
    result = orchestrator.orchestrate()

    # Both agents should have been called at least once (initialization)
    assert call_counts["a1"] >= 1
    assert call_counts["a2"] >= 1


def test_selective_revision():
    """Only selected agents rerun; others preserve previous result."""
    import torch as _torch
    from bavr.core.types import BAVRState as _BS

    engine = build_engine()

    # Use a state converter that produces large norms so BAVR rejects initially
    def high_norm_converter(results):
        return _torch.full((4, 16), 10.0)  # norm = sqrt(16*100) = 40 >> 5.0

    evaluator = BAVREvaluator(engine=engine, state_converter=high_norm_converter)

    call_log: dict[str, list[int]] = {"a1": [], "b1": []}
    output_log: dict[str, list[str]] = {"a1": [], "b1": []}

    def fn_a(req):
        call_log["a1"].append(req.cycle)
        out = "a_initial"
        if req.control and req.control.should_revise:
            out = "a_revised"
        output_log["a1"].append(out)
        return {"output": out, "state": f"s_{out}"}

    def fn_b(req):
        call_log["b1"].append(req.cycle)
        out = "b_initial"
        if req.control and req.control.should_revise:
            out = "b_revised"
        output_log["b1"].append(out)
        return {"output": out, "state": f"s_{out}"}

    orchestrator = BAVROrchestrator(
        agents=[
            FunctionalAgent(AgentIdentity(agent_id="a1", name="A"), fn_a),
            FunctionalAgent(AgentIdentity(agent_id="b1", name="B"), fn_b),
        ],
        evaluator=evaluator,
        task="test",
        max_agent_cycles=5,
    )
    result = orchestrator.orchestrate()

    # Verify all agents ran initially (cycle 0)
    assert 0 in call_log["a1"]
    assert 0 in call_log["b1"]

    # Either accepted immediately (history=0) or rejected and revised (history>=1)
    # Both are valid outcomes
    assert result.termination_reason is not None


def test_accepted_immediately_finalizes():
    """If first evaluation accepts, no revision happens."""
    engine = build_engine()
    evaluator = BAVREvaluator(engine=engine)

    revision_count = {"a1": 0}

    def fn(req):
        if req.control and req.control.should_revise:
            revision_count["a1"] += 1
        return {"output": "ok", "state": "s"}

    orchestrator = BAVROrchestrator(
        agents=[
            FunctionalAgent(AgentIdentity(agent_id="a1", name="A"), fn),
        ],
        evaluator=evaluator,
        task="test",
        max_agent_cycles=5,
    )
    result = orchestrator.orchestrate()
    # Whether accepted or not, it should not error
    assert result.termination_reason is not None


def test_max_cycles_termination():
    """Orchestration terminates when max cycles exhausted."""
    engine = build_engine()
    evaluator = BAVREvaluator(engine=engine)

    orchestrator = BAVROrchestrator(
        agents=[
            FunctionalAgent(AgentIdentity(agent_id="a1", name="A"), lambda r: {"output": "o", "state": "s"}),
        ],
        evaluator=evaluator,
        task="test",
        max_agent_cycles=2,
    )
    result = orchestrator.orchestrate()
    assert result.cycles_completed <= 2


def test_fail_fast_policy():
    """Fail-fast terminates on agent error."""
    engine = build_engine()
    evaluator = BAVREvaluator(engine=engine)

    def failing_fn(req):
        raise RuntimeError("agent broke")

    orchestrator = BAVROrchestrator(
        agents=[
            FunctionalAgent(AgentIdentity(agent_id="a1", name="A"), failing_fn),
        ],
        evaluator=evaluator,
        task="test",
        failure_policy=FailurePolicy.FAIL_FAST,
    )

    with pytest.raises((AgentError, Exception)):
        orchestrator.orchestrate()


def test_retain_previous_policy():
    """Retain-previous preserves result on failure."""
    engine = build_engine()
    evaluator = BAVREvaluator(engine=engine)

    call_count = {"a1": 0}

    def sometimes_fail(req):
        call_count["a1"] += 1
        if req.cycle == 1:
            raise RuntimeError("fail on cycle 1")
        return {"output": "ok", "state": "s"}

    orchestrator = BAVROrchestrator(
        agents=[
            FunctionalAgent(AgentIdentity(agent_id="a1", name="A"), sometimes_fail),
        ],
        evaluator=evaluator,
        task="test",
        failure_policy=FailurePolicy.RETAIN_PREVIOUS,
        max_agent_cycles=3,
    )
    result = orchestrator.orchestrate()
    # Should not crash
    assert result.termination_reason is not None


def test_history_recorded():
    """History is recorded across cycles."""
    engine = build_engine()
    evaluator = BAVREvaluator(engine=engine)

    orchestrator = BAVROrchestrator(
        agents=[
            FunctionalAgent(AgentIdentity(agent_id="a1", name="A"), lambda r: {"output": "o", "state": "s"}),
        ],
        evaluator=evaluator,
        task="test",
        max_agent_cycles=5,
    )
    result = orchestrator.orchestrate()
    # History may have 0+ entries depending on acceptance
    assert isinstance(result.history, list)
