"""Focused Series 7 retraction regression tests."""
from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceRequirement, EvidenceStatus
from security_bounded_bavr.influence import InfluenceGraph, InfluenceRecord
from security_bounded_bavr.retraction import RetractionEngine


def test_retraction_reopens_frontier_and_preserves_unrelated_influence():
    registry = EvidenceRegistry()
    frontier = EvidenceFrontier(requirements=[EvidenceRequirement(
        requirement_id="r", evidence_types=frozenset({"sensor"}),
    )])
    evidence = EvidenceRecord("e", "node", evidence_type="sensor", status=EvidenceStatus.VERIFIED)
    registry.add_candidate(evidence)
    registry.promote("e")
    frontier.update(registry.get_verified())
    graph = InfluenceGraph()
    graph.record(InfluenceRecord("i", "e", "source", "affected", 0))
    engine = RetractionEngine(graph, registry, frontier)
    result = engine.retract("e")
    assert result.affected_agent_ids == ["affected"]
    assert not frontier.is_satisfied
    assert result.recomputation_required
    assert registry.get("e").status == EvidenceStatus.REVOKED
