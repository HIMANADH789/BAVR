"""Tests for core types."""

from bavr_agents.core.types import (
    AgentIdentity,
    AgentResult,
    AgentControl,
    AgentMessage,
    AgentExecutionRequest,
    OrchestrationState,
    TerminationReason,
    RevisionDecision,
    OrchestrationResult,
)


def test_agent_identity():
    ident = AgentIdentity(agent_id="a1", name="Agent One", role="analyst")
    assert ident.agent_id == "a1"
    assert ident.name == "Agent One"
    assert ident.role == "analyst"


def test_agent_identity_frozen():
    ident = AgentIdentity(agent_id="a1", name="A")
    try:
        ident.agent_id = "a2"
        assert False, "Should be frozen"
    except AttributeError:
        pass


def test_agent_result():
    result = AgentResult(agent_id="a1", output="hello", state={"x": 1}, cycle=0)
    assert result.agent_id == "a1"
    assert result.output == "hello"
    assert result.cycle == 0


def test_agent_message():
    msg = AgentMessage(
        message_id="m1",
        sender_id="a1",
        content="test",
        recipients=("a2",),
    )
    assert msg.recipients == ("a2",)


def test_agent_control():
    ctrl = AgentControl(agent_id="a1", should_revise=True, responsibility=0.7)
    assert ctrl.should_revise is True
    assert ctrl.responsibility == 0.7


def test_agent_execution_request():
    req = AgentExecutionRequest(task="do something", cycle=2)
    assert req.task == "do something"
    assert req.cycle == 2
    assert req.messages == ()
    assert req.control is None


def test_termination_reasons():
    assert TerminationReason.DETERMINISTIC_ACCEPTED.value is not None
    assert TerminationReason.MAX_AGENT_CYCLES.value is not None
    assert TerminationReason.NO_REVISION_CANDIDATE.value is not None


def test_revision_decision():
    rd = RevisionDecision(
        selected_agent_ids=("a1", "a2"),
        priorities={"a1": 0.9, "a2": 0.5},
        reasons={"a1": "high responsibility"},
    )
    assert len(rd.selected_agent_ids) == 2
    assert rd.priorities["a1"] == 0.9
