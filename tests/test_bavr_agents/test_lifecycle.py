"""Tests for agent lifecycle states and transitions."""
import pytest
from bavr_agents.core.lifecycle import (
    AgentLifecycle,
    LifecycleError,
    transition_lifecycle,
    VALID_TRANSITIONS,
)


class TestAgentLifecycle:
    def test_has_all_states(self):
        expected = {
            "CREATED", "READY", "ACTIVE", "WAITING",
            "REVISE", "COMPLETED", "FAILED", "DISABLED",
        }
        actual = {s.name for s in AgentLifecycle}
        assert actual == expected

    def test_valid_transitions_include_created_to_ready(self):
        assert (AgentLifecycle.CREATED, AgentLifecycle.READY) in VALID_TRANSITIONS

    def test_valid_transitions_include_active_to_waiting(self):
        assert (AgentLifecycle.ACTIVE, AgentLifecycle.WAITING) in VALID_TRANSITIONS

    def test_valid_transitions_include_waiting_to_revise(self):
        assert (AgentLifecycle.WAITING, AgentLifecycle.REVISE) in VALID_TRANSITIONS

    def test_valid_transitions_include_revise_to_active(self):
        assert (AgentLifecycle.REVISE, AgentLifecycle.ACTIVE) in VALID_TRANSITIONS

    def test_valid_transitions_include_active_to_completed(self):
        assert (AgentLifecycle.ACTIVE, AgentLifecycle.COMPLETED) in VALID_TRANSITIONS

    def test_valid_transitions_include_active_to_failed(self):
        assert (AgentLifecycle.ACTIVE, AgentLifecycle.FAILED) in VALID_TRANSITIONS

    def test_valid_transitions_include_failed_to_disabled(self):
        assert (AgentLifecycle.FAILED, AgentLifecycle.DISABLED) in VALID_TRANSITIONS

    def test_valid_transitions_include_failed_to_ready(self):
        assert (AgentLifecycle.FAILED, AgentLifecycle.READY) in VALID_TRANSITIONS

    def test_valid_transitions_include_disabled_to_ready(self):
        assert (AgentLifecycle.DISABLED, AgentLifecycle.READY) in VALID_TRANSITIONS

    def test_invalid_transition_raises(self):
        with pytest.raises(LifecycleError, match="Invalid lifecycle transition"):
            transition_lifecycle(AgentLifecycle.CREATED, AgentLifecycle.ACTIVE)

    def test_invalid_transition_no_skip(self):
        with pytest.raises(LifecycleError):
            transition_lifecycle(AgentLifecycle.READY, AgentLifecycle.COMPLETED)

    def test_valid_transition_returns_target(self):
        result = transition_lifecycle(AgentLifecycle.CREATED, AgentLifecycle.READY)
        assert result == AgentLifecycle.READY

    def test_transition_with_agent_id_in_error(self):
        with pytest.raises(LifecycleError, match="agent_A"):
            transition_lifecycle(AgentLifecycle.CREATED, AgentLifecycle.ACTIVE, agent_id="agent_A")

    def test_full_happy_path(self):
        state = AgentLifecycle.CREATED
        state = transition_lifecycle(state, AgentLifecycle.READY)
        state = transition_lifecycle(state, AgentLifecycle.ACTIVE)
        state = transition_lifecycle(state, AgentLifecycle.WAITING)
        state = transition_lifecycle(state, AgentLifecycle.REVISE)
        state = transition_lifecycle(state, AgentLifecycle.ACTIVE)
        state = transition_lifecycle(state, AgentLifecycle.COMPLETED)
        assert state == AgentLifecycle.COMPLETED

    def test_recovery_path(self):
        state = AgentLifecycle.FAILED
        state = transition_lifecycle(state, AgentLifecycle.READY)
        state = transition_lifecycle(state, AgentLifecycle.ACTIVE)
        assert state == AgentLifecycle.ACTIVE

    def test_disable_path(self):
        state = AgentLifecycle.ACTIVE
        state = transition_lifecycle(state, AgentLifecycle.FAILED)
        state = transition_lifecycle(state, AgentLifecycle.DISABLED)
        state = transition_lifecycle(state, AgentLifecycle.READY)
        assert state == AgentLifecycle.READY
