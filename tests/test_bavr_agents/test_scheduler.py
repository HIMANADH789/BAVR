"""Tests for revision schedulers."""

from bavr_agents.core.types import AgentControl, AgentResult, RevisionDecision
from bavr_agents.orchestration.scheduler import (
    FeedbackDrivenScheduler,
    AllAgentsScheduler,
    TopKResponsibilityScheduler,
)


def test_feedback_driven_with_should_revise():
    scheduler = FeedbackDrivenScheduler()
    state = {"a1": AgentResult(agent_id="a1", output="o1", state="s1")}
    controls = {
        "a1": AgentControl(agent_id="a1", should_revise=True, responsibility=0.7),
    }
    decision = scheduler.select_agents(state, feedback=None, controls=controls, agents=[])
    assert "a1" in decision.selected_agent_ids


def test_feedback_driven_no_revision():
    scheduler = FeedbackDrivenScheduler()
    controls = {
        "a1": AgentControl(agent_id="a1", should_revise=False),
    }
    decision = scheduler.select_agents({}, feedback=None, controls=controls, agents=[])
    assert len(decision.selected_agent_ids) == 0


def test_all_agents_scheduler():
    from bavr_agents.agents.base import Agent
    from bavr_agents.core.types import AgentIdentity

    class DummyAgent(Agent):
        def act(self, request):
            pass

    agents = [
        DummyAgent(AgentIdentity(agent_id="a1", name="A")),
        DummyAgent(AgentIdentity(agent_id="a2", name="B")),
    ]
    scheduler = AllAgentsScheduler()
    decision = scheduler.select_agents({}, feedback=None, controls={}, agents=agents)
    assert set(decision.selected_agent_ids) == {"a1", "a2"}


def test_top_k_scheduler():
    scheduler = TopKResponsibilityScheduler(k=1)
    controls = {
        "a1": AgentControl(agent_id="a1", should_revise=True, responsibility=0.3),
        "a2": AgentControl(agent_id="a2", should_revise=True, responsibility=0.9),
        "a3": AgentControl(agent_id="a3", should_revise=True, responsibility=0.1),
    }
    decision = scheduler.select_agents({}, feedback=None, controls=controls, agents=[])
    assert decision.selected_agent_ids == ("a2",)


def test_top_k_scheduler_deterministic_ties():
    scheduler = TopKResponsibilityScheduler(k=1)
    controls = {
        "a1": AgentControl(agent_id="a1", should_revise=True, responsibility=0.5),
        "a2": AgentControl(agent_id="a2", should_revise=True, responsibility=0.5),
    }
    decision = scheduler.select_agents({}, feedback=None, controls=controls, agents=[])
    assert len(decision.selected_agent_ids) == 1
    assert decision.selected_agent_ids[0] in ("a1", "a2")


def test_empty_revision_set():
    scheduler = FeedbackDrivenScheduler()
    decision = scheduler.select_agents({}, feedback=None, controls={}, agents=[])
    assert len(decision.selected_agent_ids) == 0
