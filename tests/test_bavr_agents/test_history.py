"""Tests for CycleRecord and history data structures."""
from bavr_agents.core.history import CycleRecord
from bavr_agents.core.types import AgentResult, AgentControl, RevisionDecision


class TestCycleRecord:
    def _make_result(self, agent_id: str = "a1") -> AgentResult:
        return AgentResult(agent_id=agent_id, output="out", state="s", cycle=0)

    def test_basic_construction(self):
        rec = CycleRecord(cycle=0)
        assert rec.cycle == 0
        assert rec.agent_results == {}
        assert rec.accepted is False
        assert rec.selected_agents == []
        assert rec.executed_agents == []

    def test_agent_count_empty(self):
        rec = CycleRecord(cycle=0)
        assert rec.agent_count == 0

    def test_agent_count_with_results(self):
        rec = CycleRecord(
            cycle=0,
            agent_results={"a1": self._make_result("a1"), "a2": self._make_result("a2")},
        )
        assert rec.agent_count == 2

    def test_revision_count_empty(self):
        rec = CycleRecord(cycle=0)
        assert rec.revision_count == 0

    def test_revision_count_with_selected(self):
        rec = CycleRecord(cycle=0, selected_agents=["a1", "a2"])
        assert rec.revision_count == 2

    def test_selective_revision_ratio_no_agents(self):
        rec = CycleRecord(cycle=0)
        assert rec.selective_revision_ratio == 0.0

    def test_selective_revision_ratio_partial(self):
        rec = CycleRecord(
            cycle=0,
            agent_results={"a1": self._make_result("a1"), "a2": self._make_result("a2")},
            selected_agents=["a1"],
        )
        assert rec.selective_revision_ratio == 0.5

    def test_selective_revision_ratio_all(self):
        rec = CycleRecord(
            cycle=0,
            agent_results={
                "a1": self._make_result("a1"),
                "a2": self._make_result("a2"),
                "a3": self._make_result("a3"),
            },
            selected_agents=["a1", "a2", "a3"],
        )
        assert rec.selective_revision_ratio == 1.0

    def test_messages_sent_default(self):
        rec = CycleRecord(cycle=0)
        assert rec.messages_sent == 0

    def test_metadata_default(self):
        rec = CycleRecord(cycle=0)
        assert rec.metadata == {}

    def test_controls_mapping(self):
        ctrl = AgentControl(agent_id="a1", should_revise=True)
        rec = CycleRecord(cycle=0, controls={"a1": ctrl})
        assert rec.controls["a1"].should_revise is True

    def test_revision_decision(self):
        decision = RevisionDecision(selected_agent_ids=["a1"])
        rec = CycleRecord(cycle=0, revision_decision=decision)
        assert rec.revision_decision is not None
        assert rec.revision_decision.selected_agent_ids == ["a1"]
