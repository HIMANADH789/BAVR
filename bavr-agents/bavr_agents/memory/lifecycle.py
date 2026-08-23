"""Memory lifecycle management with expiration policies."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from bavr_agents.memory.base import Memory


@dataclass
class MemoryItem:
    """A single memory item with lifecycle metadata."""
    memory_id: str
    value: Any
    created_cycle: int = 0
    expires_cycle: int | None = None  # None = never expires
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class ExpirationPolicy(Enum):
    """How expired items are handled."""
    NONE = auto()        # No expiration
    FIFO = auto()        # Remove oldest when capacity exceeded
    TTL = auto()         # Time-to-live based
    KEEP_RECENT = auto() # Keep only N most recent


class LifecycleMemory(Memory):
    """Memory with explicit lifecycle, expiration, and capacity.

    Each item has a creation cycle and optional expiration.
    Supports FIFO, TTL, and KEEP_RECENT policies.

    Args:
        capacity:     Maximum items (None = unlimited).
        policy:       Expiration policy.
        current_cycle: Current cycle counter (updated externally).
    """

    def __init__(
        self,
        capacity: int | None = None,
        policy: ExpirationPolicy = ExpirationPolicy.NONE,
        current_cycle: int = 0,
    ) -> None:
        self._items: dict[str, MemoryItem] = {}
        self._insertion_order: list[str] = []
        self._capacity = capacity
        self._policy = policy
        self._current_cycle = current_cycle

    def set_cycle(self, cycle: int) -> None:
        """Update the current cycle for TTL checks."""
        self._current_cycle = cycle
        if self._policy == ExpirationPolicy.TTL:
            self._expire()

    def add(self, key: str, value: Any, **kwargs: Any) -> None:
        """Add a memory item."""
        item = MemoryItem(
            memory_id=key,
            value=value,
            created_cycle=self._current_cycle,
            expires_cycle=kwargs.get("expires_cycle"),
            source=kwargs.get("source", ""),
            metadata=kwargs.get("metadata", {}),
        )
        if key in self._items:
            # Update existing
            self._items[key] = item
        else:
            self._items[key] = item
            self._insertion_order.append(key)

        # Enforce capacity
        self._enforce_capacity()

    def get(self, key: str, default: Any = None) -> Any:
        """Get a memory item value."""
        item = self._items.get(key)
        if item is None:
            return default
        # Check expiration
        if item.expires_cycle is not None and self._current_cycle > item.expires_cycle:
            self.remove(key)
            return default
        return item.value

    def get_item(self, key: str) -> MemoryItem | None:
        """Get the full MemoryItem (with metadata)."""
        return self._items.get(key)

    def remove(self, key: str) -> None:
        """Remove a memory item."""
        self._items.pop(key, None)
        if key in self._insertion_order:
            self._insertion_order.remove(key)

    def clear(self) -> None:
        """Clear all memory."""
        self._items.clear()
        self._insertion_order.clear()

    def keys(self) -> list[str]:
        """List all keys."""
        return list(self._insertion_order)

    def snapshot(self) -> dict[str, Any]:
        """Return a copy of all current values."""
        return {k: item.value for k, item in self._items.items()}

    def _expire(self) -> None:
        """Remove expired items based on TTL policy."""
        expired = [
            key for key, item in self._items.items()
            if item.expires_cycle is not None and self._current_cycle > item.expires_cycle
        ]
        for key in expired:
            self.remove(key)

    def _enforce_capacity(self) -> None:
        """Enforce capacity using FIFO policy."""
        if self._capacity is None:
            return
        while len(self._items) > self._capacity:
            oldest_key = self._insertion_order[0]
            self.remove(oldest_key)

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: str) -> bool:
        return key in self._items
