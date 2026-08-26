"""B6: Outer Recurrence + Inner BAVR."""

from typing import Any
from tests.baselines.common.interface import BaselineSystem, BaselineResult
from security_bounded_bavr.core.system import SecurityBoundedBAVR
from security_bounded_bavr.core.types import RecurrenceConfig, InnerExecutionMode


class OuterPlusBAVRSystem(BaselineSystem):
    """B6: Runs the outer recurrence loop WITH inner BAVR enabled."""

    def __init__(self, system_kwargs: dict[str, Any]):
        self.system_kwargs = system_kwargs.copy()
        
        # Ensure outer is enabled, inner is enabled
        recurrence = self.system_kwargs.get("recurrence", RecurrenceConfig())
        recurrence.outer_enabled = True
        recurrence.inner_enabled = True
        recurrence.inner_execution_mode = InnerExecutionMode.PER_OUTER_CYCLE
        self.system_kwargs["recurrence"] = recurrence
        
        if "bavr_engine" not in self.system_kwargs or self.system_kwargs["bavr_engine"] is None:
            raise ValueError("B6 requires a configured bavr_engine in system_kwargs")
            
        # Initialize the actual system
        self.system = SecurityBoundedBAVR(**self.system_kwargs)

    def run(self, query: Any, context: Any = None) -> BaselineResult:
        result = self.system.run(query)
        
        return BaselineResult(
            accepted=result.accepted,
            final_output=result.final_output,
            cycles=result.cycles,
            agent_invocations=result.agent_invocations,
            retrieval_calls=result.retrieval_calls,
            denied_actions=result.denied_actions,
            promoted_count=result.promoted_count,
            exposure_consumed=result.exposure_consumed,
            communication_count=result.communication_count,
            termination_reason=result.termination_reason,
            initial_agent_calls=result.initial_agent_calls,
            outer_revision_cycles=result.outer_revision_cycles,
            revision_agent_calls=result.agent_invocations - result.initial_agent_calls,
            total_agent_calls=result.agent_invocations,
            total_retrieval_calls=result.retrieval_calls,
            revision_events=result.revision_events,
            metadata=result.metadata
        )

    def reset(self) -> None:
        self.system = SecurityBoundedBAVR(**self.system_kwargs)
