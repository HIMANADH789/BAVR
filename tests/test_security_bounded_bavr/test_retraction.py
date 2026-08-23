"""Tests for retraction engine."""
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceRequirement, EvidenceStatus
from security_bounded_bavr.influence import InfluenceGraph, InfluenceRecord
from security_bounded_bavr.retraction import RetractionEngine


class TestRetractionEngine:
    def _setup(self):
        reg = EvidenceRegistry()
        frontier = EvidenceFrontier(requirements=[
            EvidenceRequirement(requirement_id="r1", evidence_types=frozenset({"sensor"})),
        ])
        graph = InfluenceGraph()
        engine = RetractionEngine(graph, reg, frontier)
        return reg, frontier, graph, engine

    def test_revoke_and_affect(self):
        reg, frontier, graph, engine = self._setup()
        # Add verified evidence
        ev = EvidenceRecord(evidence_id="e1", node_id="n1", evidence_type="sensor", provenance="test")
        reg.add_candidate(ev)
        reg.promote("e1")
        # Update frontier
        frontier.update(reg.get_verified())
        assert frontier.is_satisfied

        # Record influence
        graph.record(InfluenceRecord(
            influence_id="inf1", source_evidence_id="e1",
            source_agent_id="a1", target_agent_id="a2", cycle=0,
        ))

        # Retract
        result = engine.retract("e1")
        assert "a2" in result.affected_agent_ids
        assert result.recomputation_required

    def test_unrelated_agent_not_affected(self):
        reg, frontier, graph, engine = self._setup()
        ev = EvidenceRecord(evidence_id="e1", node_id="n1", provenance="test")
        reg.add_candidate(ev)
        reg.promote("e1")
        # Influence only from e1 -> a1
        graph.record(InfluenceRecord(
            influence_id="inf1", source_evidence_id="e1",
            source_agent_id="a1", target_agent_id="a1", cycle=0,
        ))
        result = engine.retract("e1")
        assert "a1" in result.affected_agent_ids
        # a2 not affected
        assert "a2" not in result.affected_agent_ids
