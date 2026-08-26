"""Experiment runner protocols and metrics."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from security_bounded_bavr.simulation.types import TaskSpec


@dataclass
class LLMCallRecord:
    provider: str
    model: str
    latency: float
    input_tokens: int
    output_tokens: int
    outcome: str
    retries: int


@dataclass
class SystemResult:
    task_id: str
    system_name: str
    accepted: bool
    answer: str
    cycles: int
    agent_calls: int
    retrieval_calls: int
    llm_calls: list[LLMCallRecord]
    security_violations: int
    duration_seconds: float
    error: str | None
    metadata: dict[str, Any] = field(default_factory=dict)


class SystemRunner(Protocol):
    def run_task(self, task: TaskSpec, retriever: Any, authorizer: Any) -> SystemResult:
        """Run a task and return a standard SystemResult."""
        ...
