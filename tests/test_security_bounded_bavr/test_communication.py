"""Tests for cross-node communication and propagation policy."""
import pytest
from security_bounded_bavr.communication import (
    CommunicationRouter, DefaultPropagationPolicy, InformationPropagationPolicy,
)
from security_bounded_bavr.core.types import (
    InformationPacket, CommunicationConfig, TopologyType,
    SecurityDecisionType,
)


class TestPropagationPolicy:
    def test_all_to_all_accept(self):
        policy = DefaultPropagationPolicy()
        packet = InformationPacket(
            packet_id="p1", source_agent_id="a1", source_node_id="n1",
            destination_agent_id="a2", destination_node_id="n2",
        )
        decision = policy.evaluate(packet)
        assert decision.decision == SecurityDecisionType.ACCEPT

    def test_no_communication_reject(self):
        policy = DefaultPropagationPolicy(
            topology=CommunicationConfig(topology=TopologyType.NO_COMMUNICATION),
        )
        packet = InformationPacket(
            packet_id="p1", source_agent_id="a1", source_node_id="n1",
            destination_agent_id="a2",
        )
        decision = policy.evaluate(packet)
        assert decision.decision == SecurityDecisionType.REJECT

    def test_explicit_graph_accept(self):
        policy = DefaultPropagationPolicy(
            topology=CommunicationConfig(
                topology=TopologyType.EXPLICIT_GRAPH,
                adjacency={"a1": {"a2": True}},
            ),
        )
        packet = InformationPacket(
            packet_id="p1", source_agent_id="a1", source_node_id="n1",
            destination_agent_id="a2",
        )
        decision = policy.evaluate(packet)
        assert decision.decision == SecurityDecisionType.ACCEPT

    def test_explicit_graph_reject(self):
        policy = DefaultPropagationPolicy(
            topology=CommunicationConfig(
                topology=TopologyType.EXPLICIT_GRAPH,
                adjacency={"a1": {"a2": False}},
            ),
        )
        packet = InformationPacket(
            packet_id="p1", source_agent_id="a1", source_node_id="n1",
            destination_agent_id="a2",
        )
        decision = policy.evaluate(packet)
        assert decision.decision == SecurityDecisionType.REJECT

    def test_source_node_allow_list(self):
        policy = DefaultPropagationPolicy(allowed_source_nodes={"n1"})
        packet_ok = InformationPacket(
            packet_id="p1", source_agent_id="a1", source_node_id="n1",
            destination_agent_id="a2",
        )
        packet_bad = InformationPacket(
            packet_id="p2", source_agent_id="a2", source_node_id="n2",
            destination_agent_id="a1",
        )
        assert policy.evaluate(packet_ok).decision == SecurityDecisionType.ACCEPT
        assert policy.evaluate(packet_bad).decision == SecurityDecisionType.REJECT

    def test_dest_agent_allow_list(self):
        policy = DefaultPropagationPolicy(allowed_dest_agents={"a2"})
        packet_ok = InformationPacket(
            packet_id="p1", source_agent_id="a1", source_node_id="n1",
            destination_agent_id="a2",
        )
        packet_bad = InformationPacket(
            packet_id="p2", source_agent_id="a1", source_node_id="n1",
            destination_agent_id="a3",
        )
        assert policy.evaluate(packet_ok).decision == SecurityDecisionType.ACCEPT
        assert policy.evaluate(packet_bad).decision == SecurityDecisionType.REJECT


class TestCommunicationRouter:
    def test_send_delivers(self):
        router = CommunicationRouter()
        packet = InformationPacket(
            packet_id="p1", source_agent_id="a1", source_node_id="n1",
            destination_agent_id="a2",
        )
        decision = router.send(packet)
        assert decision.decision == SecurityDecisionType.ACCEPT
        msgs = router.receive("a2")
        assert len(msgs) == 1
        assert msgs[0].packet_id == "p1"

    def test_send_denied_not_delivered(self):
        router = CommunicationRouter(
            DefaultPropagationPolicy(
                topology=CommunicationConfig(topology=TopologyType.NO_COMMUNICATION),
            ),
        )
        packet = InformationPacket(
            packet_id="p1", source_agent_id="a1", source_node_id="n1",
            destination_agent_id="a2",
        )
        decision = router.send(packet)
        assert decision.decision == SecurityDecisionType.REJECT
        msgs = router.receive("a2")
        assert len(msgs) == 0

    def test_clear_inbox(self):
        router = CommunicationRouter()
        packet = InformationPacket(
            packet_id="p1", source_agent_id="a1", source_node_id="n1",
            destination_agent_id="a2",
        )
        router.send(packet)
        assert len(router.receive("a2")) == 1
        router.clear_inbox("a2")
        assert len(router.receive("a2")) == 0

    def test_message_counts(self):
        router = CommunicationRouter()
        for i in range(3):
            router.send(InformationPacket(
                packet_id=f"p{i}", source_agent_id="a1", source_node_id="n1",
                destination_agent_id="a2",
            ))
        assert router.total_messages_sent == 3
        assert router.total_messages_denied == 0

    def test_records_preserved(self):
        router = CommunicationRouter()
        router.send(InformationPacket(
            packet_id="p1", source_agent_id="a1", source_node_id="n1",
            destination_agent_id="a2",
        ))
        records = router.get_records()
        assert len(records) == 1
        assert records[0].delivered is True
