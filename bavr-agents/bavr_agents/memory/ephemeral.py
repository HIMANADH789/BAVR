"""EphemeralMemory — temporary context for a single agent execution."""

from __future__ import annotations

from typing import Any

from bavr_agents.memory.base import Memory


class EphemeralMemory(Memory):
    """Ephemeral memory cleared after a single agent execution.

    Stores temporary context that should not persist across executions.
    """

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}

    def add(self, key: str, value: Any) -> None:
        self._store[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self._store.get(key, default)

    def clear(self) -> None:
        self._store.clear()

    def keys(self) -> list[str]:
        return list(self._store.keys())

    def snapshot(self) -> dict[str, Any]:
        """Return a copy of current contents (for debugging)."""
        return dict(self._store)

    def __repr__(self) -> str:
        return f"EphemeralMemory(keys={self.keys()})"
