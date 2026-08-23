"""Tests for the main SecurityBoundedBAVR system."""
import pytest
from security_bounded_bavr.core.system import SecurityBoundedBAVR
from security_bounded_bavr.agents import SecurityAgentConfig
from security_bounded_bavr.nodes.types import NodeConfig, NodeCapabilities
from security_bounded_bavr.nodes.node import RetrievalBackend
from security_bounded_bavr.evidence.types import EvidenceRequirement
from security_bounded_bavr.security.budget import ExposureBudget
from security_bounded_bavr.security.policy import DefaultSecurityPolicy
from security_bounded_bavr.config.schema import (
    SecurityBoundedConfig, PolicyConfig, BudgetConfig, EvidenceConfig, OrchestrationSBConfig,
)
from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceStatus


class MockRetrievalBackend(RetrievalBackend):
    def __init__(self, items=None):
        self._items = items or [{"data": "sensor_reading_1"}]
    def retrieve(self, node_id, operation, query, filters=None):
        return self._items


def _make_system(n_agents=2, n_nodes=2, requirements=None):
    agents = [SecurityAgentConfig(agent_id=f"a{i}", node_id=f"n{i}") for i in range(n_agents)]
    nodes = [NodeConfig(node_id=f"n{i}") for i in range(n_nodes)]
    backends = {f"n{i}": MockRetrievalBackend() for i in range(n_nodes)}
    return SecurityBoundedBAVR(
        agents=agents,
        nodes=nodes,
        evidence_requirements=requirements or [],
        retrieval_backends=backends,
        budget=ExposureBudget(total_budget=100.0),
        orchestration_config=OrchestrationSBConfig(max_cycles=3, require_grounding=False),
    )


class TestSecurityBoundedBAVR:
    def test_construction(self):
        system = _make_system()
        assert len(system._agent_registry.list_ids()) == 2
        assert len(system._node_registry.list_ids()) == 2

    def test_construction_3_agents(self):
        system = _make_system(n_agents=3, n_nodes=3)
        assert len(system._agent_registry.list_ids()) == 3

    def test_construction_5_agents(self):
        system = _make_system(n_agents=5, n_nodes=5)
        assert len(system._agent_registry.list_ids()) == 5

    def test_run_basic(self):
        system = _make_system()
        result = system.run("test query")
        assert result.cycles > 0
        assert result.agent_invocations > 0

    def test_run_with_requirements_not_satisfied(self):
        req = EvidenceRequirement(
            requirement_id="r1", evidence_types=frozenset({"sensor"}),
        )
        system = _make_system(requirements=[req])
        result = system.run("test query")
        # Without retrieval proposals, frontier won't be satisfied
        assert not result.accepted
        assert result.termination_reason == "max_cycles"

    def test_evaluate_action_accept(self):
        from security_bounded_bavr.core.types import SecurityActionProposal
        system = _make_system()
        proposal = SecurityActionProposal(
            action_id="a1", agent_id="a0", node_id="n0", action_type="read"
        )
        decision = system.evaluate_action(proposal)
        assert decision.decision.value == 1  # ACCEPT

    def test_evaluate_action_reject(self):
        from security_bounded_bavr.core.types import SecurityActionProposal
        system = _make_system()
        proposal = SecurityActionProposal(
            action_id="a1", agent_id="a0", node_id="unknown", action_type="read"
        )
        decision = system.evaluate_action(proposal)
        assert decision.decision.value == 3  # REJECT

    def test_verify_evidence(self):
        system = _make_system()
        rec = EvidenceRecord(evidence_id="e1", node_id="n1", provenance="test")
        ok, errors = system.verify_evidence(rec)
        assert ok
        assert rec.status == EvidenceStatus.VERIFIED

    def test_revoke_evidence(self):
        system = _make_system()
        rec = EvidenceRecord(evidence_id="e1", node_id="n1", provenance="test")
        system._evidence_registry.add_candidate(rec)
        result = system.revoke("e1")
        assert system._evidence_registry.get("e1").status == EvidenceStatus.REVOKED

    def test_verify_output(self):
        from security_bounded_bavr.output import OutputCandidate
        system = _make_system()
        candidate = OutputCandidate(content="test")
        result = system.verify_output(candidate)
        assert result.accepted

    def test_reset(self):
        system = _make_system()
        system.run("test")
        system.reset()
        assert len(system._evidence_registry) == 0

    def test_from_config(self):
        config = SecurityBoundedConfig(
            agents=[SecurityAgentConfig(agent_id="a1", node_id="n1")],
            nodes=[NodeConfig(node_id="n1")],
            budget=BudgetConfig(total_budget=50.0),
            orchestration=OrchestrationSBConfig(max_cycles=2),
        )
        system = SecurityBoundedBAVR.from_config(config)
        result = system.run("test")
        assert result.cycles > 0

    def test_from_dict(self):
        d = {
            "agents": [{"agent_id": "a1", "node_id": "n1"}],
            "nodes": [{"node_id": "n1"}],
        }
        system = SecurityBoundedBAVR.from_dict(d)
        result = system.run("test")
        assert result.cycles > 0

    def test_multiple_independent_runs(self):
        system = _make_system()
        r1 = system.run("query1")
        system.reset()
        r2 = system.run("query2")
        assert r1.cycles >= 1
        assert r2.cycles >= 1

    def test_retrieval_direct(self):
        from security_bounded_bavr.retrieval.request import RetrievalRequest
        system = _make_system()
        request = RetrievalRequest(node_id="n0", operation="read", query="test")
        result = system.retrieve(request)
        assert result.count >= 1
