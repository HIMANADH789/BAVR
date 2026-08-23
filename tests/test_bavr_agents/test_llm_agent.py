"""Tests for LLMAgent with MockReasoningBackend."""

from bavr_agents.agents.llm import LLMAgent
from bavr_agents.backends.mock import MockReasoningBackend
from bavr_agents.core.types import (
    AgentControl,
    AgentExecutionRequest,
    AgentIdentity,
    AgentMessage,
)


def test_llm_agent_basic():
    backend = MockReasoningBackend(default_response="LLM says hello")
    agent = LLMAgent(
        identity=AgentIdentity(agent_id="llm1", name="LLM Agent"),
        backend=backend,
    )
    result = agent.act(AgentExecutionRequest(task="say hello"))
    assert result.output == "LLM says hello"
    assert result.agent_id == "llm1"


def test_llm_agent_with_messages():
    backend = MockReasoningBackend(default_response="response")
    agent = LLMAgent(
        identity=AgentIdentity(agent_id="llm1", name="LLM"),
        backend=backend,
    )
    messages = [
        AgentMessage(message_id="m1", sender_id="other", content="hi"),
    ]
    result = agent.act(AgentExecutionRequest(
        task="continue",
        messages=messages,
    ))
    assert result.output == "response"


def test_llm_agent_with_control():
    def response_fn(req):
        # Check that control is reflected in user input
        return f"Got control for {req.metadata.get('agent_id', 'unknown')}"

    backend = MockReasoningBackend(response_fn=response_fn)
    agent = LLMAgent(
        identity=AgentIdentity(agent_id="llm1", name="LLM"),
        backend=backend,
    )
    ctrl = AgentControl(agent_id="llm1", should_revise=True, feedback="revise please")
    result = agent.act(AgentExecutionRequest(
        task="test",
        control=ctrl,
    ))
    assert "llm1" in result.output


def test_llm_agent_prompt_construction():
    backend = MockReasoningBackend(default_response="ok")
    agent = LLMAgent(
        identity=AgentIdentity(agent_id="a", name="Agent", role="analysis"),
        backend=backend,
        system_prompt="You are a test agent.",
    )
    req = AgentExecutionRequest(task="do stuff")
    system = agent.build_system_prompt(req)
    assert "test agent" in system

    user = agent.build_user_input(req)
    assert "do stuff" in user
