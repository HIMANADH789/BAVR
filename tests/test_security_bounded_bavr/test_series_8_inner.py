"""Focused Series 8 inner recurrence test."""
import torch
from bavr import BAVR, Discrepancy, ProtocolResult
from bavr.attribution import GradientResponsibilityAttributor
from bavr.control import MaxStepStoppingController
from bavr.correction import BidirectionalCorrectionTransport, GatedStateCorrector, WeightedCorrectionInjector
from bavr.discrepancy import MLPDiscrepancyEncoder
from bavr.propagation import AttentionStatePropagator
from bavr.protocol import DeterministicProtocol, DifferentiableProtocolMixin
from security_bounded_bavr.core.system import SecurityBoundedBAVR
from security_bounded_bavr.core.types import RecurrenceConfig
from security_bounded_bavr.security.budget import ExposureBudget
from tests.experiments.common.environment import build_3agent_3node_env


class _Accept(DeterministicProtocol, DifferentiableProtocolMixin):
    def evaluate(self, hidden):
        return ProtocolResult(True, Discrepancy(torch.zeros(1)))
    def differentiable_objective(self, hidden):
        return torch.zeros(())


def test_inner_enabled_executes_real_bavr():
    protocol = _Accept()
    engine = BAVR(
        propagator=AttentionStatePropagator(8, num_heads=2), protocol=protocol,
        discrepancy_encoder=MLPDiscrepancyEncoder(1, 8, 8),
        attributor=GradientResponsibilityAttributor(protocol),
        injector=WeightedCorrectionInjector(8, 8),
        transporter=BidirectionalCorrectionTransport(8, num_steps=1),
        corrector=GatedStateCorrector(8, 8),
        stopping_controller=MaxStepStoppingController(max_steps=2),
    )
    env = build_3agent_3node_env()
    system = SecurityBoundedBAVR(
        agents=env["agents"], nodes=env["nodes"], evidence_requirements=env["requirements"],
        retrieval_backends=env["backends"], budget=ExposureBudget(total_budget=50),
        recurrence=RecurrenceConfig(max_outer_cycles=1, inner_enabled=True, max_inner_steps=2),
        agent_functions=env["agent_functions"], bavr_engine=engine,
        state_encoder=lambda results: torch.zeros((len(results), 8)),
    )
    result = system.run("inner")
    assert result.inner_bavr_invocations == 1
    assert result.inner_bavr_steps > 0
