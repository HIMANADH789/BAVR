"""Structured tracing events for BAVR agent orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Mapping


class EventType(Enum):
    """Types of orchestration events."""
    CYCLE_STARTED = auto()
    CYCLE_COMPLETED = auto()
    AGENT_STARTED = auto()
    AGENT_COMPLETED = auto()
    AGENT_FAILED = auto()
    BAVR_EVALUATION_STARTED = auto()
    BAVR_EVALUATION_COMPLETED = auto()
    PROTOCOL_ACCEPTED = auto()
    PROTOCOL_REJECTED = auto()
    REVISION_SELECTED = auto()
    MESSAGE_SENT = auto()
    MESSAGE_RECEIVED = auto()
    CONTROL_INTERPRETED = auto()
    RUN_COMPLETED = auto()
    MEMORY_UPDATED = auto()
    LIFECYCLE_CHANGED = auto()


@dataclass
class TraceEvent:
    """A single trace event."""
    event_type: EventType
    cycle: int = 0
    agent_id: str | None = None
    timestamp: float | None = None
    data: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
