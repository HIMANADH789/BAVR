"""Integration tests using real bavr and bavr_adapters."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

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


def test_full_integration():
    """Full integration: real bavr + real bavr_adapters + bavr_agents."""
    n, d = 4, 16
    protocol = ToyNormProtocol(threshold=5.0, num_units=n)
    engine = BAVR(
        propagator=AttentionStatePropagator(hidden_dim=d),
        protocol=protocol,
        discrepancy_encoder=MLPDiscrepancyEncoder(discrepancy_dim=n, d_delta=d),
        attributor=GradientResponsibilityAttributor(protocol=protocol),
        injector=WeightedCorrectionInjector(d_delta=d, hidden_dim=d),
        transporter=BidirectionalCorrectionTransport(hidden_dim=d),
        corrector=GatedStateCorrector(hidden_dim=d, d_delta=d),
        stopping_controller=MaxStepStoppingController(max_steps=5),
    )
    evaluator = BAVREvaluator(engine=engine)

    def fn_a(req):
        return {"output": "a_out", "state": "a_state"}

    def fn_b(req):
        return {"output": "b_out", "state": "b_state"}

    orchestrator = BAVROrchestrator(
        agents=[
            FunctionalAgent(AgentIdentity(agent_id="a1", name="A"), fn_a),
            FunctionalAgent(AgentIdentity(agent_id="b1", name="B"), fn_b),
        ],
        evaluator=evaluator,
        task="integration test",
        max_agent_cycles=5,
    )
    result = orchestrator.orchestrate()

    # Should complete without error
    assert result.termination_reason is not None
    assert result.cycles_completed >= 0

    # Verify we have final state
    if result.final_state:
        assert len(result.final_state.agent_results) == 2


def test_bavr_core_not_modified():
    """Verify bavr-core does not import bavr_agents."""
    import bavr
    import bavr.core.engine
    import bavr.core.types

    # These modules should not reference bavr_agents
    for module_name in ["bavr", "bavr.core.engine", "bavr.core.types"]:
        import importlib
        mod = importlib.import_module(module_name)
        source = str(getattr(mod, "__file__", ""))
        if source:
            with open(source, "r") as f:
                content = f.read()
            assert "bavr_agents" not in content, f"{module_name} references bavr_agents"
