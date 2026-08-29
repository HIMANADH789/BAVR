"""B6: Outer Recurrence + Inner BAVR.

Now includes synthesis step: after SecurityBoundedBAVR completes, if not
accepted, synthesize an answer from gathered evidence.
"""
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
        from security_bounded_bavr.simulation.types import TaskSpec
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
