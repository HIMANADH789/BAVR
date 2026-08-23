"""Node — application-neutral information source."""

from __future__ import annotations

import abc
from typing import Any

from security_bounded_bavr.nodes.types import NodeConfig


class RetrievalBackend(abc.ABC):
    """Abstract retrieval backend — any data source."""

    @abc.abstractmethod
    def retrieve(self, node_id: str, operation: str, query: Any,
                 filters: dict[str, Any] | None = None) -> Any:
        ...


class Node:
    """A distributed information node.

    A node delegates retrieval to its configured backend.
    It does NOT decide authorization — that is the policy's job.
    """

    def __init__(self, config: NodeConfig,
                 retrieval_backend: RetrievalBackend | None = None) -> None:
        self.config = config
        self.node_id = config.node_id
        self._backend = retrieval_backend

    @property
    def capabilities(self):
        return self.config.capabilities

    def retrieve(self, operation: str, query: Any,
                 filters: dict[str, Any] | None = None) -> Any:
        if self._backend is None:
            raise RuntimeError(f"No retrieval backend for node {self.node_id!r}")
        return self._backend.retrieve(self.node_id, operation, query, filters)
