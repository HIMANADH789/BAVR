"""Trace recorder for collecting orchestration events."""

from __future__ import annotations

import json
import time
from typing import Any

from bavr_agents.tracing.events import TraceEvent, EventType


class TraceRecorder:
    """Collects trace events during orchestration.

    Events are stored in memory and can be exported as JSON.
    The tracer must NOT change program semantics.
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._events: list[TraceEvent] = []

    def record(self, event: TraceEvent) -> None:
        """Record a trace event."""
        if not self.enabled:
            return
        if event.timestamp is None:
            event.timestamp = time.time()
        self._events.append(event)

    def emit(
        self,
        event_type: EventType,
        cycle: int = 0,
        agent_id: str | None = None,
        data: dict[str, Any] | None = None,
        **metadata: Any,
    ) -> None:
        """Convenience method to emit an event."""
        self.record(TraceEvent(
            event_type=event_type,
            cycle=cycle,
            agent_id=agent_id,
            data=data or {},
            metadata=metadata,
        ))

    @property
    def events(self) -> list[TraceEvent]:
        return list(self._events)

    @property
    def event_count(self) -> int:
        return len(self._events)

    def clear(self) -> None:
        self._events.clear()

    def to_dict(self) -> dict[str, Any]:
        """Export events as a JSON-serializable dict."""
        return {
            "event_count": len(self._events),
            "events": [
                {
                    "event_type": e.event_type.name,
                    "cycle": e.cycle,
                    "agent_id": e.agent_id,
                    "data": e.data,
                    "metadata": e.metadata,
                }
                for e in self._events
            ],
        }

    def to_json(self, indent: int = 2) -> str:
        """Export events as JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)
