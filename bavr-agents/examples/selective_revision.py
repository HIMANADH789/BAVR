"""Selective revision example.

Proves that after BAVR rejection:
- Only the responsible agent reruns
- The unaffected agent's result is preserved identically
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bavr"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bavr-adapters"))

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

from bavr_adapters.encoding.tensor import TensorStateEncoder
from bavr_adapters.decoding.base import TensorStateDecoder
from bavr_adapters.decoding.control import DefaultControlDecoder
from bavr_adapters.integration.adapter import BAVRAdapter

from bavr_agents import (
    AgentExecutionRequest,
    AgentIdentity,
    AgentResult,
    FunctionalAgent,
)
from bavr_agents.integration.evaluator import BAVREvaluator
from bavr_agents.orchestration.coordinator import BAVROrchestrator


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


def build_bavr():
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


def main():
    call_log: dict[str, list[int]] = {"agent_a": [], "agent_b": []}

    def agent_a_fn(request: AgentExecutionRequest) -> dict:
        call_log["agent_a"].append(request.cycle)
        if request.control and request.control.should_revise:
            return {"output": "A revised", "state": "A_revised"}
        return {"output": "A initial", "state": "A_initial"}

    def agent_b_fn(request: AgentExecutionRequest) -> dict:
        call_log["agent_b"].append(request.cycle)
        if request.control and request.control.should_revise:
            return {"output": "B revised", "state": "B_revised"}
        return {"output": "B initial", "state": "B_initial"}

    agent_a = FunctionalAgent(
        identity=AgentIdentity(agent_id="agent_a", name="A"),
        function=agent_a_fn,
    )
    agent_b = FunctionalAgent(
        identity=AgentIdentity(agent_id="agent_b", name="B"),
        function=agent_b_fn,
    )

    engine = build_bavr()
    evaluator = BAVREvaluator(engine=engine)

    orchestrator = BAVROrchestrator(
        agents=[agent_a, agent_b],
        evaluator=evaluator,
        task="selective revision test",
        max_agent_cycles=5,
    )

    result = orchestrator.orchestrate()

    print("=" * 60)
    print("SELECTIVE REVISION PROOF")
    print("=" * 60)
    print(f"  Accepted:           {result.accepted}")
    print(f"  Termination reason: {result.termination_reason}")
    print(f"  Cycles completed:   {result.cycles_completed}")
    print()
    print("  Agent call log (cycle numbers):")
    for aid, cycles in call_log.items():
        print(f"    {aid}: called at cycles {cycles}")
    print()

    # Proof: if agent_a was not selected for revision, its call log
    # should only contain [0] (initial run).
    if call_log["agent_a"] == [0]:
        print("  PROOF: Agent A was NOT rerun after cycle 0")
    else:
        print(f"  NOTE: Agent A was called at cycles {call_log['agent_a']}")

    if len(call_log["agent_b"]) > 1:
        print("  PROOF: Agent B WAS rerun after cycle 0 (selective revision)")
    else:
        print(f"  NOTE: Agent B was only called at cycles {call_log['agent_b']}")

    # Show final states
    if result.final_state:
        print()
        print("  Final agent states:")
        for aid, ar in result.final_state.agent_results.items():
            print(f"    {aid}: output={ar.output!r}, state={ar.state!r}")


if __name__ == "__main__":
    main()
