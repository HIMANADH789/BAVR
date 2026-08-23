"""Tracing for security-bounded BAVR."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


class SecurityEventType(Enum):
    CYCLE_STARTED = auto()
    PROPOSAL_SUBMITTED = auto()
    POLICY_ACCEPTED = auto()
    POLICY_DENIED = auto()
    RETRIEVAL_EXECUTED = auto()
    EVIDENCE_PROMOTED = auto()
    EVIDENCE_REJECTED = auto()
    EVIDENCE_EXPIRED = auto()
    EVIDENCE_REVOKED = auto()
    FRONTIER_UPDATED = auto()
    RETRACTION_TRIGGERED = auto()
    OUTPUT_VERIFIED = auto()
    OUTPUT_REJECTED = auto()
    RUN_COMPLETED = auto()
    CYCLE_COMPLETED = auto()


@dataclass
class SecurityTraceEvent:
    event_type: SecurityEventType
    cycle: int = 0
    agent_id: str = ""
    evidence_id: str = ""
    data: dict[str, Any] = field(default_factory=dict)


class SecurityTraceRecorder:
    def __init__(self) -> None:
        self._events: list[SecurityTraceEvent] = []

    def emit(self, event: SecurityTraceEvent) -> None:
        self._events.append(event)

    def record(self, event_type: SecurityEventType, **kwargs: Any) -> None:
        self._events.append(SecurityTraceEvent(event_type=event_type, **kwargs))

    @property
    def events(self) -> list[SecurityTraceEvent]:
        return list(self._events)

    @property
    def event_count(self) -> int:
        return len(self._events)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(
            [{"type": e.event_type.name, "cycle": e.cycle,
              "agent": e.agent_id, "evidence": e.evidence_id, "data": e.data}
             for e in self._events],
            indent=indent, default=str,
        )
