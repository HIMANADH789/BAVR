"""Structured history record for orchestration cycles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from bavr_agents.core.types import AgentControl, AgentResult, RevisionDecision


@dataclass
class CycleRecord:
    """Explicit record of one outer orchestration cycle.

    Replaces the ad-hoc type() objects previously used for history.
    """
    cycle: int
    agent_results: Mapping[str, AgentResult] = field(default_factory=dict)
    controls: Mapping[str, AgentControl] = field(default_factory=dict)
    revision_decision: RevisionDecision | None = None
    accepted: bool = False
    selected_agents: Sequence[str] = field(default_factory=list)
    executed_agents: Sequence[str] = field(default_factory=list)
    messages_sent: int = 0
    evaluation: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def agent_count(self) -> int:
        return len(self.agent_results)

    @property
    def revision_count(self) -> int:
        return len(self.selected_agents)

    @property
    def selective_revision_ratio(self) -> float:
        """Ratio of revised agents to total agents."""
        if not self.agent_results:
            return 0.0
        return self.revision_count / len(self.agent_results)
