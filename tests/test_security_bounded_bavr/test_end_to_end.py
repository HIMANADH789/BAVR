"""End-to-end integration test with 3 nodes, 3 agents, evidence lifecycle, retraction."""
from security_bounded_bavr.core.system import SecurityBoundedBAVR
from security_bounded_bavr.agents import SecurityAgentConfig
from security_bounded_bavr.nodes.types import NodeConfig
from security_bounded_bavr.nodes.node import RetrievalBackend
from security_bounded_bavr.evidence.types import EvidenceRequirement, EvidenceRecord, EvidenceStatus
from security_bounded_bavr.security.budget import ExposureBudget
from security_bounded_bavr.config.schema import OrchestrationSBConfig
from security_bounded_bavr.influence import InfluenceRecord


class MockBackend(RetrievalBackend):
    def __init__(self, items=None):
        self._items = items or [{"data": "mock_data"}]
    def retrieve(self, node_id, operation, query, filters=None):
        return self._items


def test_end_to_end_3_agents():
    """3 nodes, 3 agents, evidence lifecycle, retraction."""
    agents = [SecurityAgentConfig(agent_id=f"agent_{i}", node_id=f"node_{i}",
                                   role=f"role_{i}")
              for i in range(3)]
    nodes = [NodeConfig(node_id=f"node_{i}") for i in range(3)]
    backends = {f"node_{i}": MockBackend([{"sensor": f"reading_{i}"}])
                for i in range(3)}

    requirements = [
        EvidenceRequirement(
            requirement_id="req_sensor",
            evidence_types=frozenset({"sensor"}),
            description="Need sensor data",
        ),
    ]

    system = SecurityBoundedBAVR(
        agents=agents,
        nodes=nodes,
        evidence_requirements=requirements,
        retrieval_backends=backends,
        budget=ExposureBudget(total_budget=50.0),
        orchestration_config=OrchestrationSBConfig(max_cycles=5, require_grounding=False),
    )

    # Run 1: basic execution
    result = system.run("monitor equipment")
    assert result.cycles >= 1
    assert result.agent_invocations >= 3

    # Manual evidence promotion
    ev = EvidenceRecord(
        evidence_id="ev_manual", node_id="node_0",
        evidence_type="sensor", provenance="node_0;op=read",
    )
    system._evidence_registry.add_candidate(ev)
    system._evidence_validator.promote_if_valid(ev)

    # Update frontier
    system._controller.update_frontier()

    # Influence tracking
    system._controller.record_influence(InfluenceRecord(
        influence_id="inf1", source_evidence_id="ev_manual",
        source_agent_id="agent_0", target_agent_id="agent_1", cycle=0,
    ))

    # Revoke and retract
    retraction = system.revoke("ev_manual")
    assert retraction.recomputation_required

    # Verify revoked
    assert system._evidence_registry.get("ev_manual").status == EvidenceStatus.REVOKED

    # Reset
    system.reset()
    result2 = system.run("second query")
    assert result2.cycles >= 1


def test_end_to_end_retrieval_policy():
    """Test retrieval -> policy -> evidence -> frontier."""
    from security_bounded_bavr.core.types import SecurityActionProposal

    agents = [SecurityAgentConfig(agent_id="a1", node_id="n1")]
    nodes = [NodeConfig(node_id="n1")]
    backends = {"n1": MockBackend([{"reading": 42}])}

    system = SecurityBoundedBAVR(
        agents=agents,
        nodes=nodes,
        retrieval_backends=backends,
        budget=ExposureBudget(total_budget=10.0),
        orchestration_config=OrchestrationSBConfig(max_cycles=2, require_grounding=False),
    )

    # Evaluate action
    proposal = SecurityActionProposal(
        action_id="p1", agent_id="a1", node_id="n1",
        action_type="read", parameters={"query": "status"},
    )
    decision = system.evaluate_action(proposal)
    assert decision.decision.value == 1  # ACCEPT

    # Execute retrieval
    from security_bounded_bavr.retrieval.request import RetrievalRequest
    request = RetrievalRequest(node_id="n1", operation="read", query="status")
    result = system.retrieve(request)
    assert result.count == 1

    # Rejected proposal
    bad_proposal = SecurityActionProposal(
        action_id="p2", agent_id="a1", node_id="unknown",
        action_type="read",
    )
    decision2 = system.evaluate_action(bad_proposal)
    assert decision2.decision.value == 3  # REJECT
