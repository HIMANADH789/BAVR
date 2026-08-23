"""Common interface for all baseline systems."""
from __future__ import annotations
import abc
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BaselineResult:
    accepted: bool = False
    final_output: Any = None
    # Backward-compatible summary
    cycles: int = 0
    agent_invocations: int = 0        # total (initial + revision)
    retrieval_calls: int = 0
    denied_actions: int = 0
    promoted_count: int = 0
    exposure_consumed: float = 0.0
    communication_count: int = 0
    termination_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    # Precise recurrence metrics (unified with SecurityRunResult)
    initial_agent_calls: int = 0
    outer_revision_cycles: int = 0
    revision_agent_calls: int = 0
    total_agent_calls: int = 0
    total_retrieval_calls: int = 0
    revision_events: int = 0


class BaselineSystem(abc.ABC):
    @abc.abstractmethod
    def run(self, query: Any, context: Any = None) -> BaselineResult:
        ...

    @abc.abstractmethod
    def reset(self) -> None:
        ...
