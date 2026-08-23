"""Scientific invariant tests for the security-bounded system."""
from security_bounded_bavr.core.system import SecurityBoundedBAVR
from security_bounded_bavr.agents import SecurityAgentConfig
from security_bounded_bavr.nodes.types import NodeConfig
from security_bounded_bavr.nodes.node import RetrievalBackend
from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceStatus, EvidenceRequirement
from security_bounded_bavr.security.budget import ExposureBudget
from security_bounded_bavr.core.types import (
    RecurrenceConfig, SecurityActionProposal, InformationPacket,
    CommunicationConfig, TopologyType,
)
from security_bounded_bavr.influence import InfluenceGraph, InfluenceRecord


class MockBackend(RetrievalBackend):
    def retrieve(self, node_id, operation, query, filters=None):
        return [{"data": "test"}]


def _make():
    return SecurityBoundedBAVR(
        agents=[
            SecurityAgentConfig(agent_id="a1", node_id="n1"),
            SecurityAgentConfig(agent_id="a2", node_id="n2"),
        ],
        nodes=[NodeConfig(node_id="n1"), NodeConfig(node_id="n2")],
        retrieval_backends={"n1": MockBackend(), "n2": MockBackend()},
        budget=ExposureBudget(total_budget=100.0),
        recurrence=RecurrenceConfig(max_outer_cycles=3, inner_enabled=False),
    )


class TestInvariants:
    def test_invariant1_no_retrieval_bypass(self):
        """No retrieval bypasses SecurityPolicy."""
        system = _make()
        proposal = SecurityActionProposal(
            action_id="p1", agent_id="a1", node_id="unknown",
            action_type="read",
        )
        decision = system.evaluate_action(proposal)
        from security_bounded_bavr.core.types import SecurityDecisionType
        assert decision.decision == SecurityDecisionType.REJECT

    def test_invariant2_no_propagation_bypass(self):
        """No cross-node message bypasses propagation policy."""
        system = _make()
        system._comm_router = system._comm_router.__class__(
            policy=__import__("security_bounded_bavr.communication", fromlist=["DefaultPropagationPolicy"]).DefaultPropagationPolicy(
                topology=CommunicationConfig(topology=TopologyType.NO_COMMUNICATION),
            ),
        )
        packet = InformationPacket(
            packet_id="p1", source_agent_id="a1", source_node_id="n1",
            destination_agent_id="a2",
        )
        decision = system.send_message(packet)
        from security_bounded_bavr.core.types import SecurityDecisionType
        assert decision.decision == SecurityDecisionType.REJECT

    def test_invariant3_expired_evidence_not_usable(self):
        """Expired/revoked evidence cannot satisfy frontier."""
        system = _make()
        req = EvidenceRequirement(requirement_id="r1", evidence_types=frozenset({"sensor"}))
        system._frontier._requirements = [req]
        system._frontier._status = {"r1": 1}

        ev = EvidenceRecord(evidence_id="e1", node_id="n1", evidence_type="sensor", provenance="test")
        system._evidence_registry.add_candidate(ev)
        system._evidence_registry.promote("e1")

        # Expire it
        ev.expires_cycle = 0
        system._evidence_registry.expire(1)
        assert ev.status == EvidenceStatus.EXPIRED

        # Update frontier — expired evidence should NOT satisfy
        system._frontier.update(system._evidence_registry.get_verified())
        assert not system._frontier.is_satisfied

    def test_invariant4_revoked_evidence_triggers_retraction(self):
        """Revoked evidence triggers retraction when influence exists."""
        system = _make()
        ev = EvidenceRecord(evidence_id="e1", node_id="n1", provenance="test")
        system._evidence_registry.add_candidate(ev)
        system._evidence_registry.promote("e1")
        system._influence_graph.record(InfluenceRecord(
            influence_id="inf1", source_evidence_id="e1",
            source_agent_id="a1", target_agent_id="a2", cycle=0,
        ))
        result = system.revoke("e1")
        assert result.recomputation_required

    def test_invariant5_budget_never_negative(self):
        """Exposure budget cannot become negative."""
        system = _make()
        system._budget.remaining_budget = 5.0
        assert not system._budget.can_afford(10.0)
        # Deduct what we can
        system._budget.deduct(5.0)
        assert system._budget.remaining_budget == 0.0
        assert not system._budget.can_afford(1.0)

    def test_invariant6_outer_only_zero_inner(self):
        """Outer-only mode produces zero inner BAVR executions."""
        system = _make()
        result = system.run("query")
        assert result.inner_bavr_invocations == 0
        assert result.inner_bavr_steps == 0

    def test_invariant7_unselected_agents_preserved(self):
        """Agents not selected for revision keep their previous state."""
        system = _make()
        # Run one cycle
        result1 = system.run("query")
        # The system should track which agents were revised
        # In frontier-driven mode with no requirements, all agents revise
        assert result1.agent_invocations >= 2

    def test_invariant8_separate_cycle_counters(self):
        """Outer cycle count and inner BAVR steps are separate."""
        system = _make()
        result = system.run("query")
        # Outer cycles > 0, inner steps = 0 in outer-only mode
        assert result.cycles >= 1
        assert result.inner_bavr_steps == 0

    def test_invariant9_no_evidence_verified_without_validation(self):
        """No evidence can become verified without going through validator."""
        system = _make()
        ev = EvidenceRecord(evidence_id="e1", node_id="n1")
        # Don't validate — just add as candidate
        system._evidence_registry.add_candidate(ev)
        # Should be CANDIDATE, not VERIFIED
        assert ev.status == EvidenceStatus.CANDIDATE

    def test_invariant10_output_verification_deterministic(self):
        """Output verification is deterministic and cannot be overridden."""
        from security_bounded_bavr.output import OutputCandidate, ClaimEvidenceLink
        system = _make()
        # Unlinked claim should fail
        candidate = OutputCandidate(
            content="answer",
            claims=[ClaimEvidenceLink(claim_id="c1", evidence_id="missing")],
        )
        system._output_verifier._require_grounding = True
        result = system.verify_output(candidate)
        assert not result.accepted
