"""Tests for communication."""

import pytest
from bavr_agents.communication.router import CommunicationRouter
from bavr_agents.communication.types import NoCommunicationPolicy, RevisionBroadcastPolicy
from bavr_agents.core.types import AgentMessage


def test_router_route_and_get():
    router = CommunicationRouter()
    msg = AgentMessage(
        message_id="m1",
        sender_id="a1",
        content="hello",
        recipients=("a2",),
    )
    router.route([msg])
    messages = router.get_messages("a2")
    assert len(messages) == 1
    assert messages[0].content == "hello"


def test_router_no_messages_for_unknown():
    router = CommunicationRouter()
    assert router.get_messages("unknown") == []


def test_router_multiple_recipients():
    router = CommunicationRouter()
    msg = AgentMessage(
        message_id="m1",
        sender_id="a1",
        content="broadcast",
        recipients=("a2", "a3"),
    )
    router.route([msg])
    assert len(router.get_messages("a2")) == 1
    assert len(router.get_messages("a3")) == 1


def test_router_clear_inbox():
    router = CommunicationRouter()
    msg = AgentMessage(message_id="m1", sender_id="a1", content="x", recipients=("a2",))
    router.route([msg])
    assert len(router.get_messages("a2")) == 1
    router.clear_inbox("a2")
    assert len(router.get_messages("a2")) == 0


def test_router_total_messages():
    router = CommunicationRouter()
    msgs = [
        AgentMessage(message_id=f"m{i}", sender_id="a1", content=f"c{i}", recipients=("a2",))
        for i in range(3)
    ]
    router.route(msgs)
    assert router.total_messages == 3


def test_no_communication_policy():
    policy = NoCommunicationPolicy()
    msgs = policy.generate()
    assert len(msgs) == 0


def test_revision_broadcast_policy():
    from bavr_agents.core.types import AgentResult, RevisionDecision, OrchestrationState

    policy = RevisionBroadcastPolicy()
    state = OrchestrationState(
        task="test",
        agent_results={
            "a1": AgentResult(agent_id="a1", output="out1", state="s1"),
            "a2": AgentResult(agent_id="a2", output="out2", state="s2"),
        },
    )
    decision = RevisionDecision(selected_agent_ids=("a1",))
    msgs = policy.generate(new_state=state, revision_decision=decision)
    assert len(msgs) == 1
    assert msgs[0].sender_id == "a1"
    assert "a2" in msgs[0].recipients
