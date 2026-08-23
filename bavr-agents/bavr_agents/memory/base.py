"""Memory abstract base class."""

from __future__ import annotations

import abc
from typing import Any


class Memory(abc.ABC):
    """Abstract base class for agent memory.

    Memory must be explicit and inspectable.
    """

    @abc.abstractmethod
    def add(self, key: str, value: Any) -> None:
        """Add an item to memory."""
        ...

    @abc.abstractmethod
    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve an item from memory."""
        ...

    @abc.abstractmethod
    def clear(self) -> None:
        """Clear all memory."""
        ...

    @abc.abstractmethod
    def keys(self) -> list[str]:
        """List all keys in memory."""
        ...

    def __contains__(self, key: str) -> bool:
        return key in self.keys()
