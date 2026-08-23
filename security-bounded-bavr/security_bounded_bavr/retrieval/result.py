"""Retrieval result."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievalResult:
    node_id: str
    operation: str
    items: list[Any] = field(default_factory=list)
    count: int = 0
    truncated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
