"""Retrieval request."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievalRequest:
    node_id: str
    operation: str
    query: Any = ""
    filters: dict[str, Any] = field(default_factory=dict)
    requested_fields: list[str] = field(default_factory=list)
    time_range: tuple[Any, Any] | None = None
    requester: str = ""
    purpose: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
