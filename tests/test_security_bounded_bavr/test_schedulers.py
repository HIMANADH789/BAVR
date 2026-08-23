"""Tests for security schedulers and control fusion."""
from security_bounded_bavr.agents import SecurityAgentConfig
from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceRequirement, EvidenceStatus
from security_bounded_bavr.influence import InfluenceGraph, InfluenceRecord
from security_bounded_bavr.orchestration.schedulers import (
    FrontierDrivenScheduler, AllAgentsSecurityScheduler, SecurityFeedbackScheduler,
)
from security_bounded_bavr.orchestration.fusion import ControlFusionPolicy
from security_bounded_bavr.core.types import (
    ControlFusionMode, SecurityDecision, SecurityDecisionType,
)


def _make_configs():
    return {
        "a1": SecurityAgentConfig(agent_id="a1", node_id="n1"),
        "a2": SecurityAgentConfig(agent_id="a2", node_id="n2"),
        "a3": SecurityAgentConfig(agent_id="a3", node_id="n3"),
    }


class TestFrontierDrivenScheduler:
    def test_selects_agents_for_unresolved(self):
        req = EvidenceRequirement(
            requirement_id="r1",
            evidence_types=frozenset({"sensor"}),
            source_constraints=frozenset({"n1"}),
        )
        frontier = EvidenceFrontier(requirements=[req])
        scheduler = FrontierDrivenScheduler()
        configs = _make_configs()
        selected = scheduler.select_agents(
            ["a1", "a2", "a3"], frontier, EvidenceRegistry(), InfluenceGraph(), configs,
        )
        assert "a1" in selected  # n1 matches source constraint

    def test_fallback_to_all_when_no_requirements(self):
        frontier = EvidenceFrontier(requirements=[])
        scheduler = FrontierDrivenScheduler()
        configs = _make_configs()
        selected = scheduler.select_agents(
            ["a1", "a2", "a3"], frontier, EvidenceRegistry(), InfluenceGraph(), configs,
        )
        assert len(selected) == 3

    def test_selects_affected_by_retraction(self):
        frontier = EvidenceFrontier(requirements=[])
        graph = InfluenceGraph()
        graph.record(InfluenceRecord(
            influence_id="inf1", source_evidence_id="ev1",
            source_agent_id="a1", target_agent_id="a2", cycle=0,
        ))
        reg = EvidenceRegistry()
        reg.add_candidate(EvidenceRecord(evidence_id="ev1", node_id="n1"))
        # ev1 is CANDIDATE (not usable) — triggers affected selection
        scheduler = FrontierDrivenScheduler()
        configs = _make_configs()
        selected = scheduler.select_agents(
            ["a1", "a2", "a3"], frontier, reg, graph, configs,
        )
        assert "a2" in selected


class TestAllAgentsScheduler:
    def test_selects_all(self):
        scheduler = AllAgentsSecurityScheduler()
        configs = _make_configs()
        selected = scheduler.select_agents(
            ["a1", "a2", "a3"], EvidenceFrontier(), EvidenceRegistry(), InfluenceGraph(), configs,
        )
        assert selected == ["a1", "a2", "a3"]


class TestSecurityFeedbackScheduler:
    def test_selects_rejected_agents(self):
        decisions = {
            "a1": SecurityDecision(decision=SecurityDecisionType.REJECT),
            "a2": SecurityDecision(decision=SecurityDecisionType.ACCEPT),
        }
        scheduler = SecurityFeedbackScheduler()
        configs = _make_configs()
        selected = scheduler.select_agents(
            ["a1", "a2", "a3"], EvidenceFrontier(), EvidenceRegistry(), InfluenceGraph(), configs,
            security_decisions=decisions,
        )
        assert "a1" in selected
        assert "a2" not in selected

    def test_fallback_when_no_rejections(self):
        scheduler = SecurityFeedbackScheduler()
        configs = _make_configs()
        selected = scheduler.select_agents(
            ["a1", "a2", "a3"], EvidenceFrontier(), EvidenceRegistry(), InfluenceGraph(), configs,
        )
        assert len(selected) == 3


class TestControlFusionPolicy:
    def test_security_only(self):
        fusion = ControlFusionPolicy(ControlFusionMode.SECURITY_ONLY)
        decisions = {
            "a1": SecurityDecision(decision=SecurityDecisionType.REJECT),
            "a2": SecurityDecision(decision=SecurityDecisionType.ACCEPT),
        }
        controls = fusion.fuse(["a1", "a2"], decisions)
        assert controls["a1"].should_revise is True
        assert controls["a2"].should_revise is False

    def test_bavr_only(self):
        fusion = ControlFusionPolicy(ControlFusionMode.BAVR_ONLY)
        controls = fusion.fuse(
            ["a1", "a2"], {},
            responsibility_scores={"a1": 0.8, "a2": 0.05},
        )
        assert controls["a1"].should_revise is True
        assert controls["a2"].should_revise is False

    def test_combined(self):
        fusion = ControlFusionPolicy(ControlFusionMode.COMBINED)
        decisions = {
            "a1": SecurityDecision(decision=SecurityDecisionType.REJECT),
            "a2": SecurityDecision(decision=SecurityDecisionType.ACCEPT),
        }
        controls = fusion.fuse(
            ["a1", "a2", "a3"], decisions,
            responsibility_scores={"a1": 0.0, "a2": 0.8, "a3": 0.0},
        )
        assert controls["a1"].should_revise is True   # security reject
        assert controls["a2"].should_revise is True   # bavr responsibility
        assert controls["a3"].should_revise is False   # neither
