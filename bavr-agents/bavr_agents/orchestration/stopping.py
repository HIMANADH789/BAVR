"""Stopping policies for the outer agent recurrence."""

from __future__ import annotations

import abc
from typing import Any


class StoppingPolicy(abc.ABC):
    """Decides when the outer agent recurrence should stop."""

    @abc.abstractmethod
    def should_stop(
        self,
        accepted: bool,
        cycle: int,
        revision_selected: bool,
        context: Any = None,
    ) -> bool:
        """Return True when the outer recurrence should halt."""
        ...


class MaxAgentCyclesStoppingPolicy(StoppingPolicy):
    """Stops after a maximum number of outer cycles.

    Cycle 0 = initialization/evaluation.
    Cycle 1+ = revised states after outer recurrence.
    """

    def __init__(self, max_cycles: int = 10) -> None:
        self._max_cycles = max_cycles

    def should_stop(
        self,
        accepted: bool,
        cycle: int,
        revision_selected: bool,
        context: Any = None,
    ) -> bool:
        if accepted:
            return True
        if cycle >= self._max_cycles:
            return True
        if not revision_selected:
            return True
        return False
