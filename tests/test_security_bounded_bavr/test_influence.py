"""Tests for influence tracking."""
from security_bounded_bavr.influence import InfluenceGraph, InfluenceRecord


class TestInfluenceGraph:
    def test_record_and_query(self):
        graph = InfluenceGraph()
        graph.record(InfluenceRecord(
            influence_id="inf1",
            source_evidence_id="ev1",
            source_agent_id="a1",
            target_agent_id="a2",
            cycle=1,
        ))
        assert graph.record_count == 1
        affected = graph.get_affected_agents("ev1")
        assert "a2" in affected

    def test_evidence_for_agent(self):
        graph = InfluenceGraph()
        graph.record(InfluenceRecord(
            influence_id="inf1", source_evidence_id="ev1",
            source_agent_id="a1", target_agent_id="a2", cycle=0,
        ))
        graph.record(InfluenceRecord(
            influence_id="inf2", source_evidence_id="ev2",
            source_agent_id="a1", target_agent_id="a2", cycle=0,
        ))
        evidence = graph.get_evidence_for_agent("a2")
        assert "ev1" in evidence
        assert "ev2" in evidence

    def test_records_for_agent_at_cycle(self):
        graph = InfluenceGraph()
        graph.record(InfluenceRecord(
            influence_id="inf1", source_evidence_id="ev1",
            source_agent_id="a1", target_agent_id="a2", cycle=0,
        ))
        graph.record(InfluenceRecord(
            influence_id="inf2", source_evidence_id="ev1",
            source_agent_id="a1", target_agent_id="a2", cycle=1,
        ))
        records = graph.get_records_for_agent_at_cycle("a2", 0)
        assert len(records) == 1

    def test_get_all_records_for_evidence(self):
        graph = InfluenceGraph()
        graph.record(InfluenceRecord(
            influence_id="inf1", source_evidence_id="ev1",
            source_agent_id="a1", target_agent_id="a2", cycle=0,
        ))
        records = graph.get_all_records_for_evidence("ev1")
        assert len(records) == 1
