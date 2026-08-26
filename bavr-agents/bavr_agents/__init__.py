"""bavr-agents — Generic agent framework with BAVR-native orchestration.

Provides:
- Generic agent abstractions (Agent, FunctionalAgent, LLMAgent)
- Reasoning backend abstractions (ReasoningBackend, MockReasoningBackend)
- Memory abstractions (WorkingMemory, EphemeralMemory)
- Explicit semantic agent communication
- Custom BAVR-native orchestrator (BAVROrchestrator)
- Integration with bavr-core and bavr-adapters

Three distinct mechanisms:
1. Inner BAVR recurrence (owned by bavr)
2. Outer agent revision recurrence (owned by bavr-agents)
3. Semantic agent communication (owned by bavr-agents)
"""

from bavr_agents.core.types import (
    AgentIdentity,
    AgentResult,
    AgentControl,
    AgentMessage,
    AgentExecutionRequest,
    OrchestrationState,
    TerminationReason,
    OrchestrationResult,
    RevisionDecision,
    AgentStepResult,
    AgentRunResult,
)
from bavr_agents.core.lifecycle import AgentLifecycle, transition_lifecycle, LifecycleError
from bavr_agents.core.history import CycleRecord
from bavr_agents.backends.capabilities import BackendCapabilities, CapabilityError
from bavr_agents.memory.lifecycle import LifecycleMemory, ExpirationPolicy
from bavr_agents.communication.topology import CommunicationTopology, TopologyType
from bavr_agents.tracing.recorder import TraceRecorder
from bavr_agents.tracing.events import TraceEvent, EventType
from bavr_agents.config.schema import AgentSystemConfig, AgentSpecConfig
from bavr_agents.evaluation.metrics import OrchestrationMetrics, compute_metrics
from bavr_agents.utils.reproducibility import seed_everything, ExperimentMetadata
from bavr_agents.agents.base import Agent
from bavr_agents.agents.functional import FunctionalAgent
from bavr_agents.agents.llm import LLMAgent
from bavr_agents.backends.base import ReasoningBackend
from bavr_agents.backends.types import ReasoningRequest, ReasoningResult
from bavr_agents.backends.mock import MockReasoningBackend
from bavr_agents.backends.providers import GeminiBackend, GroqBackend, OpenRouterBackend, backend_from_env, build_agent_backends_from_env
from bavr_agents.backends.rate_limit import ProviderRateLimiter, ProviderRatePolicy
from bavr_agents.memory.working import WorkingMemory
from bavr_agents.communication.router import CommunicationRouter
from bavr_agents.orchestration.scheduler import (
    RevisionScheduler,
    FeedbackDrivenScheduler,
    AllAgentsScheduler,
    TopKResponsibilityScheduler,
)
from bavr_agents.orchestration.coordinator import BAVROrchestrator

__all__ = [
    # Core types
    "AgentIdentity",
    "AgentResult",
    "AgentControl",
    "AgentMessage",
    "AgentExecutionRequest",
    "OrchestrationState",
    "TerminationReason",
    "OrchestrationResult",
    "RevisionDecision",
    "AgentStepResult",
    "AgentRunResult",
    # Lifecycle
    "AgentLifecycle",
    "transition_lifecycle",
    "LifecycleError",
    "CycleRecord",
    # Agents
    "Agent",
    "FunctionalAgent",
    "LLMAgent",
    # Backends
    "ReasoningBackend",
    "ReasoningRequest",
    "ReasoningResult",
    "MockReasoningBackend",
    "GeminiBackend",
    "GroqBackend",
    "OpenRouterBackend",
    "backend_from_env",
    "build_agent_backends_from_env",
    "ProviderRateLimiter",
    "ProviderRatePolicy",
    "BackendCapabilities",
    "CapabilityError",
    # Memory
    "WorkingMemory",
    "LifecycleMemory",
    "ExpirationPolicy",
    # Communication
    "CommunicationRouter",
    "CommunicationTopology",
    "TopologyType",
    # Scheduling
    "RevisionScheduler",
    "FeedbackDrivenScheduler",
    "AllAgentsScheduler",
    "TopKResponsibilityScheduler",
    # Tracing
    "TraceRecorder",
    "TraceEvent",
    "EventType",
    # Config
    "AgentSystemConfig",
    "AgentSpecConfig",
    # Evaluation
    "OrchestrationMetrics",
    "compute_metrics",
    # Reproducibility
    "seed_everything",
    "ExperimentMetadata",
    # Orchestration
    "BAVROrchestrator",
]

__version__ = "0.1.0"
