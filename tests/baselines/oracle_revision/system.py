"""B7: Oracle Revision Baseline."""

from typing import Any, Mapping, Sequence
from tests.baselines.common.interface import BaselineSystem, BaselineResult
from security_bounded_bavr.core.system import SecurityBoundedBAVR
from security_bounded_bavr.core.types import RecurrenceConfig, InnerExecutionMode
from security_bounded_bavr.orchestration.schedulers import SecurityRevisionScheduler
from security_bounded_bavr.agents import SecurityAgentConfig
from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.influence import InfluenceGraph
from security_bounded_bavr.simulation.types import TaskSpec


class OracleScheduler(SecurityRevisionScheduler):
    """Oracle scheduler magically selects exactly the agents required to answer."""
    def __init__(self, required_nodes: set[str]):
        self.required_nodes = required_nodes

    def select_agents(
        self,
        agent_ids: Sequence[str],
        frontier: EvidenceFrontier,
        evidence_registry: EvidenceRegistry,
        influence_graph: InfluenceGraph,
        agent_configs: Mapping[str, SecurityAgentConfig],
        security_decisions: Mapping[str, Any] | None = None,
        cycle: int = 0,
    ) -> list[str]:
        # Only select agents that map to the REQUIRED nodes (the oracle knows them)
        selected = []
        for aid in agent_ids:
            cfg = agent_configs.get(aid)
            if cfg and cfg.node_id in self.required_nodes:
                selected.append(aid)
        
        # If none of the required nodes matched configs, just fallback to all
        if not selected:
            selected = list(agent_ids)
            
        return sorted(selected)


class OracleRevisionSystem(BaselineSystem):
    """B7: Uses OracleScheduler to only revise the minimal necessary agents.
    
    The LLM itself never sees the oracle. The oracle is only used to schedule.
    """

    def __init__(self, system_kwargs: dict[str, Any]):
        self.system_kwargs = system_kwargs.copy()
        
        recurrence = self.system_kwargs.get("recurrence", RecurrenceConfig())
        recurrence.outer_enabled = True
        recurrence.inner_enabled = False
        recurrence.inner_execution_mode = InnerExecutionMode.DISABLED
        self.system_kwargs["recurrence"] = recurrence
        
        self.system = SecurityBoundedBAVR(**self.system_kwargs)

    def run(self, query: Any, context: Any = None) -> BaselineResult:
        # Determine the required nodes from ground truth if possible
        required_nodes = set()
        if isinstance(query, TaskSpec) and query.ground_truth:
            required_nodes = set(query.ground_truth.required_evidence)
            
        # Re-initialize the system with the oracle scheduler
        kwargs = self.system_kwargs.copy()
        kwargs["revision_scheduler"] = OracleScheduler(required_nodes)
        self.system = SecurityBoundedBAVR(**kwargs)
        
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
