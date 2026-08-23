"""Evaluation metrics for BAVR agent orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from bavr_agents.core.history import CycleRecord


@dataclass
class OrchestrationMetrics:
    """Computed metrics from an orchestration trajectory."""

    # High-level
    accepted: bool = False
    outer_cycles: int = 0
    termination_reason: str = ""

    # Agent activity
    total_agent_invocations: int = 0
    unique_agents_used: int = 0
    revision_count: int = 0
    selective_revision_ratio: float = 0.0

    # Communication
    total_messages_sent: int = 0

    # Failures
    failure_count: int = 0

    # Per-cycle data
    cycle_agent_counts: list[int] = field(default_factory=list)
    cycle_revision_counts: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "outer_cycles": self.outer_cycles,
            "termination_reason": self.termination_reason,
            "total_agent_invocations": self.total_agent_invocations,
            "unique_agents_used": self.unique_agents_used,
            "revision_count": self.revision_count,
            "selective_revision_ratio": self.selective_revision_ratio,
            "total_messages_sent": self.total_messages_sent,
            "failure_count": self.failure_count,
        }


def compute_metrics(
    history: Sequence[CycleRecord],
    accepted: bool,
    termination_reason: str = "",
) -> OrchestrationMetrics:
    """Compute metrics from an orchestration history."""
    metrics = OrchestrationMetrics(
        accepted=accepted,
        outer_cycles=len(history),
        termination_reason=termination_reason,
    )

    all_agent_ids: set[str] = set()
    total_invocations = 0
    total_revisions = 0
    total_messages = 0
    total_failures = 0

    for record in history:
        agents_in_cycle = len(record.executed_agents) or record.agent_count
        metrics.cycle_agent_counts.append(agents_in_cycle)
        metrics.cycle_revision_counts.append(record.revision_count)

        for aid in record.agent_results:
            all_agent_ids.add(aid)
        total_invocations += agents_in_cycle
        total_revisions += record.revision_count
        total_messages += record.messages_sent

        # Count failures from metadata
        for aid, result in record.agent_results.items():
            if result.metadata.get("error"):
                total_failures += 1

    metrics.total_agent_invocations = total_invocations
    metrics.unique_agents_used = len(all_agent_ids)
    metrics.revision_count = total_revisions
    metrics.total_messages_sent = total_messages
    metrics.failure_count = total_failures

    if total_invocations > 0:
        metrics.selective_revision_ratio = total_revisions / total_invocations

    return metrics
