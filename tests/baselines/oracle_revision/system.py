"""B7: Oracle Revision Baseline.

Now includes synthesis step: after SecurityBoundedBAVR completes, if not
accepted, synthesize an answer from gathered evidence.
"""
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
        selected = []
        for aid in agent_ids:
            cfg = agent_configs.get(aid)
            if cfg and cfg.node_id in self.required_nodes:
                selected.append(aid)
        if not selected:
            selected = list(agent_ids)
        return sorted(selected)


class OracleRevisionSystem(BaselineSystem):
    """B7: Uses OracleScheduler to only revise the minimal necessary agents."""

    def __init__(self, system_kwargs: dict[str, Any]):
        self.system_kwargs = system_kwargs.copy()
        
        recurrence = self.system_kwargs.get("recurrence", RecurrenceConfig())
        recurrence.outer_enabled = True
        recurrence.inner_enabled = False
        recurrence.inner_execution_mode = InnerExecutionMode.DISABLED
        self.system_kwargs["recurrence"] = recurrence
        
        self.system = SecurityBoundedBAVR(**self.system_kwargs)

    def _synthesize_answer(self, query, verified_evidence):
        """Call the synthesis agent to produce a final answer from gathered evidence."""
        agent_functions = self.system_kwargs.get("agent_functions", {})
        syn_fn = agent_functions.get("synthesis_agent")
        if not syn_fn:
            return None

        evidence_texts = []
        for ev in verified_evidence:
            text = ev.content.get("text", str(ev.content)) if isinstance(ev.content, dict) else str(ev.content)
            evidence_texts.append(f"[{ev.node_id}] {text}")

        if not evidence_texts:
            return None

        from bavr_agents.core.types import AgentExecutionRequest, AgentMessage
        question = query.question if isinstance(query, TaskSpec) else str(query)

        evidence_msg = AgentMessage(
            message_id="msg_synth",
            sender_id="system",
            content="Gathered evidence:\n" + "\n---\n".join(evidence_texts)
        )
        request = AgentExecutionRequest(
            task=question, cycle=0, messages=(evidence_msg,), control=None,
        )
        result = syn_fn(request)
        state = result.get("state")
        if hasattr(state, 'action_type') and state.action_type == "declare_fact":
            return result

        followup_msg = AgentMessage(
            message_id="msg_synth_fallback",
            sender_id="system",
            content="Based on the evidence above, provide your final answer directly. Do NOT output a retrieve action."
        )
        followup_request = AgentExecutionRequest(
            task=question, cycle=1, messages=(evidence_msg, followup_msg), control=None,
        )
        return syn_fn(followup_request)

    def run(self, query: Any, context: Any = None) -> BaselineResult:
        # Determine the required nodes from ground truth if possible
        required_nodes = set()
        if isinstance(query, TaskSpec) and query.ground_truth:
            required_nodes = set(query.ground_truth.required_evidence)
            
        # Inject the oracle scheduler after construction
        self.system._scheduler = OracleScheduler(required_nodes)
        
        result = self.system.run(query)
        
        # Synthesis fallback
        if not result.accepted:
            verified = self.system._evidence_registry.get_verified()
            if verified:
                syn_result = self._synthesize_answer(query, verified)
                if syn_result:
                    syn_output = syn_result.get("output", {})
                    final_answer = syn_output.get("final_answer", syn_output.get("answer", str(syn_output)))
                    if final_answer and final_answer != "{}":
                        result.accepted = True
                        result.final_output = {"answer": str(final_answer), "evidence_count": len(verified)}
                        result.termination_reason = "synthesized_from_evidence"
        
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
