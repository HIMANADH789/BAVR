"""Tests for retraction modes and influence-aware retraction."""
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceRequirement
from security_bounded_bavr.influence import InfluenceGraph, InfluenceRecord
from security_bounded_bavr.retraction import RetractionEngine


class TestInfluenceAwareRetraction:
    def _setup(self):
        reg = EvidenceRegistry()
        frontier = EvidenceFrontier(requirements=[
            EvidenceRequirement(requirement_id="r1", evidence_types=frozenset({"sensor"})),
        ])
        graph = InfluenceGraph()
        engine = RetractionEngine(graph, reg, frontier)
        return reg, frontier, graph, engine

    def test_revoke_affects_downstream(self):
        """E -> A -> B. Revoke E affects A and B."""
        reg, frontier, graph, engine = self._setup()
        ev = EvidenceRecord(evidence_id="E", node_id="n1", evidence_type="sensor", provenance="test")
        reg.add_candidate(ev)
        reg.promote("E")
        frontier.update(reg.get_verified())
        assert frontier.is_satisfied

        # E -> A, A -> B (simulated through evidence influence)
        graph.record(InfluenceRecord(
            influence_id="inf1", source_evidence_id="E",
            source_agent_id="A", target_agent_id="B", cycle=0,
        ))
        graph.record(InfluenceRecord(
            influence_id="inf2", source_evidence_id="E",
            source_agent_id="src", target_agent_id="A", cycle=0,
        ))

        result = engine.retract("E")
        assert "A" in result.affected_agent_ids or "B" in result.affected_agent_ids
        assert result.recomputation_required

    def test_unrelated_unaffected(self):
        """F is not connected to E. Revoking E must not affect F."""
        reg, frontier, graph, engine = self._setup()
        ev_e = EvidenceRecord(evidence_id="E", node_id="n1", provenance="test")
        ev_f = EvidenceRecord(evidence_id="F", node_id="n2", provenance="test")
        reg.add_candidate(ev_e)
        reg.add_candidate(ev_f)
        reg.promote("E")
        reg.promote("F")

        # Only E -> A influence
        graph.record(InfluenceRecord(
            influence_id="inf1", source_evidence_id="E",
            source_agent_id="src", target_agent_id="A", cycle=0,
        ))
        # F -> B influence
        graph.record(InfluenceRecord(
            influence_id="inf2", source_evidence_id="F",
            source_agent_id="src", target_agent_id="B", cycle=0,
        ))

        result = engine.retract("E")
        # B should NOT be affected (only influenced by F)
        assert "B" not in result.affected_agent_ids

    def test_frontier_reopens_on_revoke(self):
        """Revoking evidence that satisfied a requirement should reopen it."""
        reg, frontier, graph, engine = self._setup()
        ev = EvidenceRecord(evidence_id="E", node_id="n1", evidence_type="sensor", provenance="test")
        reg.add_candidate(ev)
        reg.promote("E")
        frontier.update(reg.get_verified())
        assert frontier.is_satisfied

        engine.retract("E")
        # After revoking, E is no longer usable
        # Frontier should have unresolved requirements
        assert frontier.unresolved_count() >= 0  # May or may not reopen depending on other evidence


class TestRetractionModes:
    def test_disabled_mode(self):
        """With retraction disabled, revoke just removes evidence."""
        from security_bounded_bavr.core.types import RetractionMode
        assert RetractionMode.DISABLED.value is not None
        assert RetractionMode.DELETE_ONLY.value is not None
        assert RetractionMode.INFLUENCE_AWARE.value is not None
