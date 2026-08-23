"""Tests for agents."""

import pytest
from bavr_agents.agents.base import Agent
from bavr_agents.agents.functional import FunctionalAgent
from bavr_agents.core.types import (
    AgentExecutionRequest,
    AgentIdentity,
    AgentResult,
)


def test_agent_is_abstract():
    """Agent cannot be instantiated directly."""
    with pytest.raises(TypeError):
        Agent(AgentIdentity(agent_id="x", name="X"))


def test_functional_agent_basic():
    def fn(request):
        return {"output": "hello", "state": "s1"}

    agent = FunctionalAgent(
        identity=AgentIdentity(agent_id="f1", name="Func"),
        function=fn,
    )
    result = agent.act(AgentExecutionRequest(task="test"))
    assert isinstance(result, AgentResult)
    assert result.agent_id == "f1"
    assert result.output == "hello"
    assert result.state == "s1"


def test_functional_agent_with_agent_result():
    def fn(request):
        return AgentResult(
            agent_id="f1",
            output="direct",
            state="s2",
            cycle=request.cycle,
        )

    agent = FunctionalAgent(
        identity=AgentIdentity(agent_id="f1", name="Func"),
        function=fn,
    )
    result = agent.act(AgentExecutionRequest(task="test", cycle=3))
    assert result.output == "direct"
    assert result.cycle == 3


def test_functional_agent_identity():
    agent = FunctionalAgent(
        identity=AgentIdentity(agent_id="id1", name="Test", role="tester"),
        function=lambda r: {"output": "x", "state": "y"},
    )
    assert agent.agent_id == "id1"
    assert agent.identity.name == "Test"


def test_functional_agent_with_control():
    def fn(request):
        if request.control and request.control.should_revise:
            return {"output": "revised", "state": "r1"}
        return {"output": "initial", "state": "i1"}

    agent = FunctionalAgent(
        identity=AgentIdentity(agent_id="f1", name="F"),
        function=fn,
    )
    r1 = agent.act(AgentExecutionRequest(task="test"))
    assert r1.output == "initial"

    from bavr_agents.core.types import AgentControl

    ctrl = AgentControl(agent_id="f1", should_revise=True)
    r2 = agent.act(AgentExecutionRequest(task="test", control=ctrl))
    assert r2.output == "revised"
