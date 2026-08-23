"""Core data types for the bavr-agents package.

Every architectural object is represented by an explicit typed dataclass.
No untyped dictionaries are passed through the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# AgentIdentity
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AgentIdentity:
    """Stable identity for an agent.

    Agent IDs must be unique within an orchestration run.
    """
    agent_id: str
    name: str
    role: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# AgentMessage
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AgentMessage:
    """Explicit semantic communication between agents.

    This is NOT BAVR propagation. Messages are explicit semantic information.
    """
    message_id: str
    sender_id: str
    content: Any
    message_type: str = "generic"
    cycle: int = 0
    recipients: Sequence[str] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# AgentResult
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AgentResult:
    """Externally observable output of one agent execution.

    Does NOT include hidden chain-of-thought.
    `state` is an application-usable semantic state.
    """
    agent_id: str
    output: Any
    state: Any
    cycle: int = 0
    messages_sent: Sequence[AgentMessage] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# AgentControl
# ---------------------------------------------------------------------------

@dataclass
class AgentControl:
    """Explicit control delivered to an agent after BAVR evaluation.

    The feedback and correction fields are generic — an application-specific
    interpreter may convert them into meaningful instructions.
    """
    agent_id: str
    cycle: int = 0
    should_revise: bool = False
    priority: float | None = None
    responsibility: float | None = None
    feedback: Any = None
    correction: Any = None
    affected_components: Sequence[str] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# AgentExecutionRequest
# ---------------------------------------------------------------------------

@dataclass
class AgentExecutionRequest:
    """Explicit request object for agent execution."""
    task: Any
    context: Any = None
    messages: Sequence[AgentMessage] = field(default_factory=tuple)
    control: AgentControl | None = None
    cycle: int = 0
    memory: Any = None


# ---------------------------------------------------------------------------
# TerminationReason
# ---------------------------------------------------------------------------

class TerminationReason(Enum):
    """Why the outer agent recurrence terminated."""
    DETERMINISTIC_ACCEPTED = auto()
    MAX_AGENT_CYCLES = auto()
    NO_REVISION_CANDIDATE = auto()
    AGENT_ERROR = auto()
    BAVR_ERROR = auto()
    FINALIZATION_ERROR = auto()


# ---------------------------------------------------------------------------
# RevisionDecision
# ---------------------------------------------------------------------------

@dataclass
class RevisionDecision:
    """What the scheduler decided."""
    selected_agent_ids: Sequence[str] = field(default_factory=tuple)
    priorities: Mapping[str, float] = field(default_factory=dict)
    reasons: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# OrchestrationState
# ---------------------------------------------------------------------------

@dataclass
class OrchestrationState:
    """State of the outer agent recurrence at a given cycle."""
    task: Any
    cycle: int = 0
    agent_results: Mapping[str, AgentResult] = field(default_factory=dict)
    latest_evaluation: Any = None
    latest_feedback: Any = None
    controls: Mapping[str, AgentControl] = field(default_factory=dict)
    revision_decision: RevisionDecision | None = None
    accepted: bool = False
    termination_reason: TerminationReason | None = None
    history: list[OrchestrationState] = field(default_factory=list)
    metadata: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# AgentStepResult
# ---------------------------------------------------------------------------

@dataclass
class AgentStepResult:
    """Result of one outer agent recurrence step."""
    cycle: int
    agent_results: Mapping[str, AgentResult] = field(default_factory=dict)
    evaluation: Any = None
    controls: Mapping[str, AgentControl] = field(default_factory=dict)
    revision_decision: RevisionDecision | None = None
    accepted: bool = False


# ---------------------------------------------------------------------------
# AgentRunResult
# ---------------------------------------------------------------------------

@dataclass
class AgentRunResult:
    """Result of a complete agent orchestration run."""
    accepted: bool
    final_state: OrchestrationState | None = None
    final_output: Any = None
    termination_reason: TerminationReason | None = None
    cycles_completed: int = 0
    history: list[AgentStepResult] = field(default_factory=list)
    metadata: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# OrchestrationResult
# ---------------------------------------------------------------------------

@dataclass
class OrchestrationResult:
    """Final output of BAVROrchestrator.orchestrate()."""
    accepted: bool
    final_state: OrchestrationState | None = None
    final_output: Any = None
    termination_reason: TerminationReason | None = None
    cycles_completed: int = 0
    history: list[AgentStepResult] = field(default_factory=list)
    final_evaluation: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
