"""Node registry."""

from __future__ import annotations

from security_bounded_bavr.core.errors import ConfigurationError, NodeError
from security_bounded_bavr.nodes.node import Node, RetrievalBackend
from security_bounded_bavr.nodes.types import NodeConfig


class NodeRegistry:
    def __init__(self) -> None:
        self._nodes: dict[str, Node] = {}

    def register(self, config: NodeConfig,
                 retrieval_backend: RetrievalBackend | None = None) -> Node:
        if config.node_id in self._nodes:
            raise ConfigurationError(f"Duplicate node_id: {config.node_id!r}")
        node = Node(config, retrieval_backend)
        self._nodes[config.node_id] = node
        return node

    def get(self, node_id: str) -> Node:
        if node_id not in self._nodes:
            raise NodeError(f"Unknown node: {node_id!r}. Known: {list(self._nodes.keys())}")
        return self._nodes[node_id]

    def list_ids(self) -> list[str]:
        return list(self._nodes.keys())

    def validate_agent_nodes(self, agent_node_ids: list[str]) -> None:
        known = set(self._nodes.keys())
        for nid in agent_node_ids:
            if nid not in known:
                raise ConfigurationError(
                    f"Agent references unknown node {nid!r}. Known: {sorted(known)}"
                )
