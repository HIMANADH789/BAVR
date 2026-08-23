"""Tests for tracing."""
from security_bounded_bavr.tracing import SecurityTraceRecorder, SecurityEventType, SecurityTraceEvent


class TestTracing:
    def test_record_event(self):
        recorder = SecurityTraceRecorder()
        recorder.record(SecurityEventType.CYCLE_STARTED, cycle=0)
        assert recorder.event_count == 1

    def test_emit_event(self):
        recorder = SecurityTraceRecorder()
        recorder.emit(SecurityTraceEvent(event_type=SecurityEventType.POLICY_ACCEPTED, cycle=1))
        assert recorder.event_count == 1
        assert recorder.events[0].event_type == SecurityEventType.POLICY_ACCEPTED

    def test_to_json(self):
        recorder = SecurityTraceRecorder()
        recorder.record(SecurityEventType.CYCLE_STARTED, cycle=0)
        json_str = recorder.to_json()
        assert "CYCLE_STARTED" in json_str

    def test_events_is_copy(self):
        recorder = SecurityTraceRecorder()
        recorder.record(SecurityEventType.CYCLE_STARTED)
        events = recorder.events
        recorder.record(SecurityEventType.RUN_COMPLETED)
        assert len(events) == 1
        assert recorder.event_count == 2
