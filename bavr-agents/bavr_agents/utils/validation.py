"""Validation utilities for bavr-agents."""

from __future__ import annotations
from typing import Any, Sequence


def validate_unique_ids(items: Sequence[Any], id_attr: str = "agent_id", label: str = "agent") -> None:
    """Validate that all items have unique IDs."""
    seen: set[str] = set()
    for item in items:
        item_id = getattr(item, id_attr)
        if item_id in seen:
            raise ValueError(f"Duplicate {label} ID: {item_id!r}")
        seen.add(item_id)


def validate_agent_exists(agent_id: str, known_ids: set[str], context: str = "") -> None:
    """Validate that an agent ID is known."""
    if agent_id not in known_ids:
        raise ValueError(
            f"Unknown agent ID: {agent_id!r}"
            + (f" ({context})" if context else "")
            + f" Known: {sorted(known_ids)}"
        )
