"""Tests for initialization policy."""

from bavr_agents.agents.base import Agent
from bavr_agents.core.types import AgentIdentity
from bavr_agents.orchestration.initialization import AllAgentsInitializationPolicy


class DummyAgent(Agent):
    def act(self, request):
        pass


def test_all_agents_initialization():
    policy = AllAgentsInitializationPolicy()
    agents = [
        DummyAgent(AgentIdentity(agent_id="a1", name="A")),
        DummyAgent(AgentIdentity(agent_id="a2", name="B")),
        DummyAgent(AgentIdentity(agent_id="a3", name="C")),
    ]
    ids = policy.select_initial_agents(agents, task="test")
    assert ids == ["a1", "a2", "a3"]


def test_all_agents_initialization_empty():
    policy = AllAgentsInitializationPolicy()
    ids = policy.select_initial_agents([], task="test")
    assert ids == []
