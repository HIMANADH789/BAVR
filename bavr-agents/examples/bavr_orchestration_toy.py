"""BAVR orchestration toy example.

Demonstrates:
- 2 FunctionalAgents
- Real bavr engine
- Real bavr-adapters integration
- BAVROrchestrator controlling the outer recurrence
- Selective agent revision
"""

import sys
import os

# Add parent directories to path for local imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bavr"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bavr-adapters"))

import torch

# BAVR core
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

# bavr-adapters
from bavr_adapters.core.types import AdapterFeedback
from bavr_adapters.encoding.tensor import TensorStateEncoder
from bavr_adapters.decoding.base import TensorStateDecoder
from bavr_adapters.decoding.control import DefaultControlDecoder
from bavr_adapters.integration.adapter import BAVRAdapter

# bavr-agents
from bavr_agents import (
    AgentExecutionRequest,
    AgentIdentity,
    AgentResult,
    FunctionalAgent,
)
from bavr_agents.control.types import AgentControlInterpreter
from bavr_agents.integration.evaluator import BAVREvaluator
from bavr_agents.orchestration.coordinator import BAVROrchestrator


# -------------------------------------------------------------------
# Toy protocol
# -------------------------------------------------------------------

class ToyNormProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
    """Protocol: all unit norms must be below a threshold."""

    def __init__(self, threshold: float = 5.0, num_units: int = 4):
        self.threshold = threshold
        self.num_units = num_units

    def evaluate(self, provisional_hidden: torch.Tensor) -> ProtocolResult:
        norms = provisional_hidden.norm(dim=-1)
        violations = torch.relu(norms - self.threshold)
        total = violations.sum()
        accepted = total.item() < 1e-6
        return ProtocolResult(
            accepted=accepted,
            discrepancy=Discrepancy(
                values=violations.detach(),
                labels=[f"norm_unit_{i}" for i in range(self.num_units)],
            ),
        )

    def differentiable_objective(self, provisional_hidden: torch.Tensor) -> torch.Tensor:
        norms = provisional_hidden.norm(dim=-1)
        return torch.relu(norms - self.threshold).sum()


# -------------------------------------------------------------------
# Build BAVR engine
# -------------------------------------------------------------------

def build_bavr_engine(num_units: int = 4, hidden_dim: int = 16) -> BAVR:
    protocol = ToyNormProtocol(threshold=5.0, num_units=num_units)
    return BAVR(
        propagator=AttentionStatePropagator(hidden_dim=hidden_dim),
        protocol=protocol,
        discrepancy_encoder=MLPDiscrepancyEncoder(
            discrepancy_dim=num_units, d_delta=hidden_dim
        ),
        attributor=GradientResponsibilityAttributor(protocol=protocol),
        injector=WeightedCorrectionInjector(d_delta=hidden_dim, hidden_dim=hidden_dim),
        transporter=BidirectionalCorrectionTransport(hidden_dim=hidden_dim),
        corrector=GatedStateCorrector(hidden_dim=hidden_dim, d_delta=hidden_dim),
        stopping_controller=MaxStepStoppingController(max_steps=5),
    )


# -------------------------------------------------------------------
# Build adapter
# -------------------------------------------------------------------

def build_adapter(hidden_dim: int = 16) -> BAVRAdapter:
    return BAVRAdapter(
        encoder=TensorStateEncoder(),
        state_decoder=TensorStateDecoder(),
        control_decoder=DefaultControlDecoder(),
    )


# -------------------------------------------------------------------
# Agent functions
# -------------------------------------------------------------------

def agent_a_fn(request: AgentExecutionRequest) -> dict:
    """Agent A: tries to keep state small."""
    control = request.control
    if control is not None and control.should_revise:
        # Reduce output
        return {
            "output": "revised output A (smaller)",
            "state": "state_A_revised",
        }
    return {
        "output": "initial output A",
        "state": "state_A_initial",
    }


def agent_b_fn(request: AgentExecutionRequest) -> dict:
    """Agent B: also tries to keep state small."""
    control = request.control
    if control is not None and control.should_revise:
        return {
            "output": "revised output B (smaller)",
            "state": "state_B_revised",
        }
    return {
        "output": "initial output B",
        "state": "state_B_initial",
    }


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main():
    num_units = 4
    hidden_dim = 16

    # Create agents
    agent_a = FunctionalAgent(
        identity=AgentIdentity(agent_id="agent_a", name="Agent A", role="analysis"),
        function=agent_a_fn,
    )
    agent_b = FunctionalAgent(
        identity=AgentIdentity(agent_id="agent_b", name="Agent B", role="synthesis"),
        function=agent_b_fn,
    )

    # Build BAVR engine
    engine = build_bavr_engine(num_units=num_units, hidden_dim=hidden_dim)

    # Build evaluator
    evaluator = BAVREvaluator(engine=engine)

    # Build orchestrator
    orchestrator = BAVROrchestrator(
        agents=[agent_a, agent_b],
        evaluator=evaluator,
        task="Collaborative analysis task",
        max_agent_cycles=5,
    )

    # Run
    result = orchestrator.orchestrate()

    # Print results
    print("=" * 60)
    print("BAVR ORCHESTRATION RESULT")
    print("=" * 60)
    print(f"  Accepted:              {result.accepted}")
    print(f"  Termination reason:    {result.termination_reason}")
    print(f"  Cycles completed:      {result.cycles_completed}")
    print(f"  History steps:         {len(result.history)}")
    print()

    if result.final_state:
        print("  Final agent results:")
        for aid, ar in result.final_state.agent_results.items():
            print(f"    {aid}: output={ar.output!r}, state={ar.state!r}")
    print()

    if result.final_output:
        print("  Final output:")
        for k, v in result.final_output.items():
            print(f"    {k}: {v}")


if __name__ == "__main__":
    main()
