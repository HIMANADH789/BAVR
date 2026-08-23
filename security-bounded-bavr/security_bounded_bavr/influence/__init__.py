"""Influence tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class InfluenceRecord:
    influence_id: str
    source_evidence_id: str
    source_agent_id: str
    target_agent_id: str
    cycle: int
    influence_weight: float = 1.0
    authorization_scope: str = "read"
    metadata: dict[str, Any] = field(default_factory=dict)


class InfluenceGraph:
    """Tracks which evidence influenced which agents at which cycles."""

    def __init__(self) -> None:
        self._records: list[InfluenceRecord] = []

    def record(self, record: InfluenceRecord) -> None:
        self._records.append(record)

    def get_affected_agents(self, evidence_id: str) -> list[str]:
        return list({r.target_agent_id for r in self._records
                     if r.source_evidence_id == evidence_id})

    def get_evidence_for_agent(self, agent_id: str) -> list[str]:
        return list({r.source_evidence_id for r in self._records
                     if r.target_agent_id == agent_id})

    def get_all_records_for_evidence(self, evidence_id: str) -> list[InfluenceRecord]:
        return [r for r in self._records if r.source_evidence_id == evidence_id]

    def get_records_for_agent_at_cycle(self, agent_id: str, cycle: int) -> list[InfluenceRecord]:
        return [r for r in self._records
                if r.target_agent_id == agent_id and r.cycle == cycle]

    @property
    def record_count(self) -> int:
        return len(self._records)
