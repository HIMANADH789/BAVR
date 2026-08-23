"""Tests for nodes."""
import pytest
from security_bounded_bavr.nodes.types import NodeConfig, NodeCapabilities
from security_bounded_bavr.nodes.node import Node, RetrievalBackend
from security_bounded_bavr.nodes.registry import NodeRegistry
from security_bounded_bavr.core.errors import ConfigurationError, NodeError


class MockRetrievalBackend(RetrievalBackend):
    def __init__(self, items=None):
        self._items = items or ["item1", "item2"]
    def retrieve(self, node_id, operation, query, filters=None):
        return self._items


class TestNodeRegistry:
    def test_register_and_get(self):
        reg = NodeRegistry()
        config = NodeConfig(node_id="n1")
        node = reg.register(config, MockRetrievalBackend())
        assert node.node_id == "n1"
        assert reg.get("n1") is node

    def test_duplicate_raises(self):
        reg = NodeRegistry()
        reg.register(NodeConfig(node_id="n1"))
        with pytest.raises(ConfigurationError, match="Duplicate"):
            reg.register(NodeConfig(node_id="n1"))

    def test_unknown_raises(self):
        reg = NodeRegistry()
        with pytest.raises(NodeError, match="Unknown"):
            reg.get("missing")

    def test_list_ids(self):
        reg = NodeRegistry()
        reg.register(NodeConfig(node_id="a"))
        reg.register(NodeConfig(node_id="b"))
        assert sorted(reg.list_ids()) == ["a", "b"]

    def test_validate_agent_nodes_ok(self):
        reg = NodeRegistry()
        reg.register(NodeConfig(node_id="a"))
        reg.validate_agent_nodes(["a"])  # No error

    def test_validate_agent_nodes_fails(self):
        reg = NodeRegistry()
        reg.register(NodeConfig(node_id="a"))
        with pytest.raises(ConfigurationError, match="unknown node"):
            reg.validate_agent_nodes(["b"])

    def test_node_retrieve(self):
        node = Node(NodeConfig(node_id="n1"), MockRetrievalBackend(["x"]))
        assert node.retrieve("read", "q") == ["x"]

    def test_node_no_backend(self):
        node = Node(NodeConfig(node_id="n1"))
        with pytest.raises(RuntimeError, match="No retrieval backend"):
            node.retrieve("read", "q")
