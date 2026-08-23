"""Tests for tracing events and recorder."""
import json
from bavr_agents.tracing.events import TraceEvent, EventType
from bavr_agents.tracing.recorder import TraceRecorder


class TestTraceEvent:
    def test_construction(self):
        event = TraceEvent(event_type=EventType.CYCLE_STARTED, cycle=1)
        assert event.event_type == EventType.CYCLE_STARTED
        assert event.cycle == 1
        assert event.agent_id is None

    def test_with_agent_id(self):
        event = TraceEvent(event_type=EventType.AGENT_STARTED, agent_id="a1")
        assert event.agent_id == "a1"

    def test_data_and_metadata(self):
        event = TraceEvent(
            event_type=EventType.AGENT_COMPLETED,
            data={"output": "test"},
            metadata={"key": "val"},
        )
        assert event.data["output"] == "test"
        assert event.metadata["key"] == "val"


class TestEventType:
    def test_has_expected_types(self):
        expected = {
            "CYCLE_STARTED", "CYCLE_COMPLETED",
            "AGENT_STARTED", "AGENT_COMPLETED", "AGENT_FAILED",
            "BAVR_EVALUATION_STARTED", "BAVR_EVALUATION_COMPLETED",
            "PROTOCOL_ACCEPTED", "PROTOCOL_REJECTED",
            "REVISION_SELECTED", "MESSAGE_SENT", "MESSAGE_RECEIVED",
            "CONTROL_INTERPRETED", "RUN_COMPLETED",
            "MEMORY_UPDATED", "LIFECYCLE_CHANGED",
        }
        actual = {e.name for e in EventType}
        assert expected == actual


class TestTraceRecorder:
    def test_record_event(self):
        rec = TraceRecorder()
        rec.record(TraceEvent(event_type=EventType.CYCLE_STARTED, cycle=0))
        assert rec.event_count == 1

    def test_disabled_recorder(self):
        rec = TraceRecorder(enabled=False)
        rec.record(TraceEvent(event_type=EventType.CYCLE_STARTED, cycle=0))
        assert rec.event_count == 0

    def test_emit_convenience(self):
        rec = TraceRecorder()
        rec.emit(EventType.AGENT_STARTED, cycle=1, agent_id="a1")
        assert rec.event_count == 1
        event = rec.events[0]
        assert event.event_type == EventType.AGENT_STARTED
        assert event.cycle == 1
        assert event.agent_id == "a1"

    def test_clear(self):
        rec = TraceRecorder()
        rec.emit(EventType.CYCLE_STARTED)
        rec.emit(EventType.CYCLE_COMPLETED)
        rec.clear()
        assert rec.event_count == 0

    def test_events_is_copy(self):
        rec = TraceRecorder()
        rec.emit(EventType.CYCLE_STARTED)
        events = rec.events
        rec.emit(EventType.CYCLE_COMPLETED)
        assert len(events) == 1
        assert rec.event_count == 2

    def test_to_dict(self):
        rec = TraceRecorder()
        rec.emit(EventType.AGENT_STARTED, cycle=0, agent_id="a1")
        d = rec.to_dict()
        assert d["event_count"] == 1
        assert d["events"][0]["event_type"] == "AGENT_STARTED"
        assert d["events"][0]["agent_id"] == "a1"

    def test_to_json(self):
        rec = TraceRecorder()
        rec.emit(EventType.CYCLE_STARTED, cycle=0)
        j = rec.to_json()
        parsed = json.loads(j)
        assert parsed["event_count"] == 1

    def test_timestamp_set_on_record(self):
        rec = TraceRecorder()
        event = TraceEvent(event_type=EventType.CYCLE_STARTED)
        assert event.timestamp is None
        rec.record(event)
        assert rec.events[0].timestamp is not None

    def test_preserves_timestamp_if_set(self):
        rec = TraceRecorder()
        event = TraceEvent(event_type=EventType.CYCLE_STARTED, timestamp=123.45)
        rec.record(event)
        assert rec.events[0].timestamp == 123.45

    def test_multiple_event_types(self):
        rec = TraceRecorder()
        rec.emit(EventType.CYCLE_STARTED, cycle=0)
        rec.emit(EventType.AGENT_STARTED, cycle=0, agent_id="a1")
        rec.emit(EventType.AGENT_COMPLETED, cycle=0, agent_id="a1")
        rec.emit(EventType.BAVR_EVALUATION_STARTED, cycle=0)
        rec.emit(EventType.PROTOCOL_REJECTED, cycle=0)
        rec.emit(EventType.REVISION_SELECTED, cycle=0)
        rec.emit(EventType.CYCLE_COMPLETED, cycle=0)
        assert rec.event_count == 7
        types = [e.event_type for e in rec.events]
        assert EventType.CYCLE_STARTED in types
        assert EventType.PROTOCOL_REJECTED in types
