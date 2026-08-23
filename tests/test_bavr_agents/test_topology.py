"""Tests for communication topology."""
import pytest
from bavr_agents.communication.topology import (
    CommunicationTopology,
    TopologyType,
)


class TestCommunicationTopology:
    def test_all_to_all_self_not_allowed(self):
        topo = CommunicationTopology.all_to_all()
        assert topo.can_communicate("a", "b") is True
        assert topo.can_communicate("a", "a") is False

    def test_all_to_all_recipients(self):
        topo = CommunicationTopology.all_to_all()
        recipients = topo.get_recipients("a", ["a", "b", "c"])
        assert "b" in recipients
        assert "c" in recipients
        assert "a" not in recipients

    def test_no_communication(self):
        topo = CommunicationTopology.no_communication()
        assert topo.can_communicate("a", "b") is False
        assert topo.can_communicate("b", "a") is False

    def test_no_communication_empty_recipients(self):
        topo = CommunicationTopology.no_communication()
        recipients = topo.get_recipients("a", ["a", "b", "c"])
        assert recipients == []

    def test_broadcast(self):
        topo = CommunicationTopology(topology_type=TopologyType.BROADCAST)
        assert topo.can_communicate("a", "b") is True
        assert topo.can_communicate("a", "a") is True  # Broadcast includes self

    def test_explicit_graph(self):
        topo = CommunicationTopology(
            topology_type=TopologyType.EXPLICIT_GRAPH,
            adjacency={
                "a": {"b": True, "c": False},
                "b": {"a": True},
                "c": {"a": True, "b": True},
            },
        )
        assert topo.can_communicate("a", "b") is True
        assert topo.can_communicate("a", "c") is False
        assert topo.can_communicate("b", "a") is True
        assert topo.can_communicate("c", "a") is True

    def test_explicit_graph_missing_edge(self):
        topo = CommunicationTopology(
            topology_type=TopologyType.EXPLICIT_GRAPH,
            adjacency={"a": {"b": True}},
        )
        # c not in adjacency at all
        assert topo.can_communicate("a", "c") is False
        assert topo.can_communicate("c", "a") is False

    def test_explicit_graph_recipients(self):
        topo = CommunicationTopology(
            topology_type=TopologyType.EXPLICIT_GRAPH,
            adjacency={"a": {"b": True, "c": False}},
        )
        recipients = topo.get_recipients("a", ["a", "b", "c"])
        assert recipients == ["b"]

    def test_factory_method_all_to_all(self):
        topo = CommunicationTopology.all_to_all()
        assert topo.topology_type == TopologyType.ALL_TO_ALL

    def test_factory_method_no_communication(self):
        topo = CommunicationTopology.no_communication()
        assert topo.topology_type == TopologyType.NO_COMMUNICATION

    def test_directional_asymmetry(self):
        """Explicit graph can be asymmetric (A->B but not B->A)."""
        topo = CommunicationTopology(
            topology_type=TopologyType.EXPLICIT_GRAPH,
            adjacency={"a": {"b": True}, "b": {"a": False}},
        )
        assert topo.can_communicate("a", "b") is True
        assert topo.can_communicate("b", "a") is False
