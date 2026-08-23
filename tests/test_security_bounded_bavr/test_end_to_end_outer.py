"""End-to-end outer-only scenario: 3 agents, 3 nodes, full lifecycle."""
from security_bounded_bavr.core.system import SecurityBoundedBAVR
from security_bounded_bavr.agents import SecurityAgentConfig
from security_bounded_bavr.nodes.types import NodeConfig
from security_bounded_bavr.nodes.node import RetrievalBackend
from security_bounded_bavr.evidence.types import EvidenceRequirement, EvidenceRecord, EvidenceStatus
from security_bounded_bavr.security.budget import ExposureBudget
from security_bounded_bavr.core.types import (
    RecurrenceConfig, SecurityActionProposal, InformationPacket,
    ControlFusionMode, SchedulerType,
)
from security_bounded_bavr.influence import InfluenceRecord


class MockBackend(RetrievalBackend):
    def __init__(self, items=None):
        self._items = items or [{"sensor": "reading_1"}]
    def retrieve(self, node_id, operation, query, filters=None):
        return self._items


def _make_system():
    agents = [
        SecurityAgentConfig(agent_id="analyst", node_id="sensor_data", role="analyst"),
        SecurityAgentConfig(agent_id="reviewer", node_id="maintenance_logs", role="reviewer"),
        SecurityAgentConfig(agent_id="specialist", node_id="expert_knowledge", role="specialist"),
    ]
    nodes = [
        NodeConfig(node_id="sensor_data"),
        NodeConfig(node_id="maintenance_logs"),
        NodeConfig(node_id="expert_knowledge"),
    ]
    backends = {
        "sensor_data": MockBackend([{"sensor": "temp=72"}]),
        "maintenance_logs": MockBackend([{"log": "pump_inspected_2024"}]),
        "expert_knowledge": MockBackend([{"expert": "standard_procedure_v3"}]),
    }
    requirements = [
        EvidenceRequirement(
            requirement_id="sensor_evidence",
            evidence_types=frozenset({"sensor"}),
            source_constraints=frozenset({"sensor_data"}),
            description="Need sensor data",
        ),
        EvidenceRequirement(
            requirement_id="log_evidence",
            evidence_types=frozenset({"log"}),
            source_constraints=frozenset({"maintenance_logs"}),
            description="Need maintenance log",
        ),
    ]
    return SecurityBoundedBAVR(
        agents=agents,
        nodes=nodes,
        evidence_requirements=requirements,
        retrieval_backends=backends,
        budget=ExposureBudget(total_budget=50.0),
        recurrence=RecurrenceConfig(max_outer_cycles=5, inner_enabled=False),
        scheduler_type=SchedulerType.FRONTIER_DRIVEN,
        control_fusion_mode=ControlFusionMode.SECURITY_ONLY,
    )


class TestOuterOnlyEndToEnd:
    def test_full_lifecycle(self):
        system = _make_system()
        result = system.run("analyze equipment status")

        # Basic execution happened
        assert result.agent_invocations >= 3
        assert result.cycles >= 1
        assert result.inner_bavr_invocations == 0  # outer-only

    def test_policy_enforcement(self):
        system = _make_system()
        proposal = SecurityActionProposal(
            action_id="p1", agent_id="analyst", node_id="sensor_data",
            action_type="read", parameters={"query": "temp"},
        )
        decision = system.evaluate_action(proposal)
        from security_bounded_bavr.core.types import SecurityDecisionType
        assert decision.decision == SecurityDecisionType.ACCEPT

    def test_policy_rejection(self):
        system = _make_system()
        proposal = SecurityActionProposal(
            action_id="p1", agent_id="analyst", node_id="unknown_node",
            action_type="read",
        )
        decision = system.evaluate_action(proposal)
        from security_bounded_bavr.core.types import SecurityDecisionType
        assert decision.decision == SecurityDecisionType.REJECT

    def test_retrieval_produces_evidence(self):
        system = _make_system()
        proposal = SecurityActionProposal(
            action_id="p1", agent_id="analyst", node_id="sensor_data",
            action_type="read", parameters={"query": "temp", "evidence_type": "sensor"},
        )
        decision = system.evaluate_action(proposal)
        assert decision.decision.value == 1  # ACCEPT

        # Execute retrieval manually
        from security_bounded_bavr.retrieval.request import RetrievalRequest
        request = RetrievalRequest(node_id="sensor_data", operation="read", query="temp")
        result = system.retrieve(request)
        assert result.count >= 1

    def test_cross_node_communication(self):
        system = _make_system()
        packet = InformationPacket(
            packet_id="msg1",
            source_agent_id="analyst",
            source_node_id="sensor_data",
            destination_agent_id="reviewer",
            destination_node_id="maintenance_logs",
            semantic_content="found anomaly in sensor data",
        )
        decision = system.send_message(packet)
        from security_bounded_bavr.core.types import SecurityDecisionType
        assert decision.decision == SecurityDecisionType.ACCEPT

        # Reviewer should receive the message
        msgs = system._comm_router.receive("reviewer")
        assert len(msgs) == 1

    def test_retraction_scenario(self):
        system = _make_system()

        # Add evidence manually
        ev = EvidenceRecord(
            evidence_id="ev1", node_id="sensor_data",
            evidence_type="sensor", provenance="sensor_data;op=read",
        )
        system._evidence_registry.add_candidate(ev)
        system._evidence_validator.promote_if_valid(ev)

        # Record influence
        system._influence_graph.record(InfluenceRecord(
            influence_id="inf1", source_evidence_id="ev1",
            source_agent_id="analyst", target_agent_id="reviewer", cycle=0,
        ))

        # Revoke
        result = system.revoke("ev1")
        assert system._evidence_registry.get("ev1").status == EvidenceStatus.REVOKED
        assert result.recomputation_required

    def test_outer_only_proves_zero_inner(self):
        system = _make_system()
        result = system.run("query")
        assert result.inner_bavr_invocations == 0
        assert result.inner_bavr_steps == 0

    def test_output_verification(self):
        from security_bounded_bavr.output import OutputCandidate
        system = _make_system()
        candidate = OutputCandidate(content="test output")
        verification = system.verify_output(candidate)
        assert verification.accepted

    def test_budget_enforcement(self):
        system = _make_system()
        assert system._budget.can_afford(10.0)
        system._budget.deduct(45.0)
        assert system._budget.can_afford(5.0)
        assert not system._budget.can_afford(10.0)

    def test_multiple_independent_runs(self):
        system = _make_system()
        r1 = system.run("query1")
        system.reset()
        r2 = system.run("query2")
        assert r1.cycles >= 1
        assert r2.cycles >= 1
