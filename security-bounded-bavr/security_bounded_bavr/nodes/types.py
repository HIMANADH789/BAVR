"""Node configuration types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class NodeCapabilities:
    supported_operations: frozenset[str] = frozenset({"read"})
    supported_schemas: frozenset[str] = frozenset()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class NodeConfig:
    node_id: str
    node_type: str = "generic"
    capabilities: NodeCapabilities = field(default_factory=NodeCapabilities)
    policy_scope: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)
