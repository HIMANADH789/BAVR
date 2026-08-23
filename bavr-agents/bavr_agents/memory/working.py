"""WorkingMemory — persistent during one orchestration run."""

from __future__ import annotations

from typing import Any

from bavr_agents.memory.base import Memory


class WorkingMemory(Memory):
    """Working memory that persists during one orchestration run.

    Stores agent outputs, messages, revisions, and structured state summaries.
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

    def items(self) -> list[tuple[str, Any]]:
        return list(self._store.items())

    def __len__(self) -> int:
        return len(self._store)

    def __repr__(self) -> str:
        return f"WorkingMemory(keys={self.keys()})"
