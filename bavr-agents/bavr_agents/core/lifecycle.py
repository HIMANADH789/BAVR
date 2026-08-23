"""Agent lifecycle states and transitions."""

from __future__ import annotations

from enum import Enum, auto


class AgentLifecycle(Enum):
    """Explicit lifecycle states for agents."""
    CREATED = auto()
    READY = auto()
    ACTIVE = auto()
    WAITING = auto()
    REVISE = auto()
    COMPLETED = auto()
    FAILED = auto()
    DISABLED = auto()


# Valid transitions: (from, to)
VALID_TRANSITIONS: set[tuple[AgentLifecycle, AgentLifecycle]] = {
    (AgentLifecycle.CREATED, AgentLifecycle.READY),
    (AgentLifecycle.READY, AgentLifecycle.ACTIVE),
    (AgentLifecycle.ACTIVE, AgentLifecycle.WAITING),
    (AgentLifecycle.ACTIVE, AgentLifecycle.COMPLETED),
    (AgentLifecycle.ACTIVE, AgentLifecycle.FAILED),
    (AgentLifecycle.WAITING, AgentLifecycle.REVISE),
    (AgentLifecycle.WAITING, AgentLifecycle.COMPLETED),
    (AgentLifecycle.WAITING, AgentLifecycle.DISABLED),
    (AgentLifecycle.REVISE, AgentLifecycle.ACTIVE),
    (AgentLifecycle.FAILED, AgentLifecycle.READY),  # Recovery
    (AgentLifecycle.FAILED, AgentLifecycle.DISABLED),
    (AgentLifecycle.DISABLED, AgentLifecycle.READY),  # Re-enable
}


class LifecycleError(Exception):
    """Invalid lifecycle transition attempted."""


def transition_lifecycle(
    current: AgentLifecycle,
    target: AgentLifecycle,
    agent_id: str = "",
) -> AgentLifecycle:
    """Attempt a lifecycle transition, raising on invalid transitions."""
    if (current, target) not in VALID_TRANSITIONS:
        raise LifecycleError(
            f"Invalid lifecycle transition for agent {agent_id!r}: "
            f"{current.name} -> {target.name}"
        )
    return target
