"""Tests for evaluation metrics."""
from bavr_agents.core.history import CycleRecord
from bavr_agents.core.types import AgentResult
from bavr_agents.evaluation.metrics import OrchestrationMetrics, compute_metrics


class TestOrchestrationMetrics:
    def test_defaults(self):
        m = OrchestrationMetrics()
        assert m.accepted is False
        assert m.outer_cycles == 0
        assert m.total_agent_invocations == 0
        assert m.selective_revision_ratio == 0.0

    def test_to_dict(self):
        m = OrchestrationMetrics(accepted=True, outer_cycles=3)
        d = m.to_dict()
        assert d["accepted"] is True
        assert d["outer_cycles"] == 3


class TestComputeMetrics:
    def _make_result(self, agent_id: str) -> AgentResult:
        return AgentResult(agent_id=agent_id, output="o", state="s", cycle=0)

    def test_empty_history(self):
        m = compute_metrics([], accepted=True, termination_reason="ACCEPTED")
        assert m.accepted is True
        assert m.outer_cycles == 0

    def test_single_cycle_accepted(self):
        rec = CycleRecord(
            cycle=0,
            agent_results={"a1": self._make_result("a1")},
            executed_agents=["a1"],
            accepted=True,
        )
        m = compute_metrics([rec], accepted=True, termination_reason="ACCEPTED")
        assert m.outer_cycles == 1
        assert m.total_agent_invocations == 1
        assert m.unique_agents_used == 1

    def test_multiple_cycles(self):
        rec0 = CycleRecord(
            cycle=0,
            agent_results={
                "a1": self._make_result("a1"),
                "a2": self._make_result("a2"),
            },
            executed_agents=["a1", "a2"],
            selected_agents=["a1"],
        )
        rec1 = CycleRecord(
            cycle=1,
            agent_results={
                "a1": self._make_result("a1"),
                "a2": self._make_result("a2"),
            },
            executed_agents=["a1"],
            selected_agents=["a1"],
        )
        m = compute_metrics([rec0, rec1], accepted=True)
        assert m.outer_cycles == 2
        assert m.unique_agents_used == 2
        # revision_count comes from len(selected_agents) across cycles
        assert m.revision_count >= 1
        assert m.selective_revision_ratio > 0

    def test_messages_counted(self):
        rec = CycleRecord(cycle=0, messages_sent=3)
        m = compute_metrics([rec], accepted=False)
        assert m.total_messages_sent == 3

    def test_failures_counted(self):
        result = AgentResult(agent_id="a1", output=None, state=None, cycle=0, metadata={"error": "boom"})
        rec = CycleRecord(cycle=0, agent_results={"a1": result})
        m = compute_metrics([rec], accepted=False)
        assert m.failure_count == 1

    def test_selective_revision_ratio_computed(self):
        rec0 = CycleRecord(
            cycle=0,
            agent_results={
                "a1": self._make_result("a1"),
                "a2": self._make_result("a2"),
                "a3": self._make_result("a3"),
            },
            executed_agents=["a1", "a2", "a3"],
            selected_agents=["a1"],
        )
        m = compute_metrics([rec0], accepted=False)
        # 1 revision out of 3 invocations
        assert abs(m.selective_revision_ratio - 1/3) < 1e-6
