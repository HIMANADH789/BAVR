"""Baseline C: All-Agent Revision — rerun ALL agents every cycle.

Now includes synthesis step: after evidence gathering, calls the synthesis
agent to produce a final answer from whatever evidence was collected.
"""
from __future__ import annotations
from typing import Any
from tests.baselines.common.interface import BaselineSystem, BaselineResult
from tests.baselines.common.helpers import make_policy, make_frontier, make_registry, make_validator, make_budget
from security_bounded_bavr.evidence.types import EvidenceRecord
from security_bounded_bavr.core.types import SecurityActionProposal, SecurityDecisionType
from security_bounded_bavr.output import OutputCandidate, OutputVerifier


def _fake_req(query, cycle):
    from dataclasses import dataclass
    @dataclass
    class FakeReq:
        task: object = None
        cycle: int = 0
        context: object = None
        messages: tuple = ()
        control: object = None
    return FakeReq(task=query, cycle=cycle)


class AllAgentRevision(BaselineSystem):
    def __init__(self, agents, nodes, backends, requirements, budget=None, max_cycles=5, agent_functions=None):
        self._agents = agents
        self._nodes = nodes
        self._backends = backends
        self._requirements = requirements
        self._max_cycles = max_cycles
        self._agent_functions = agent_functions or {}
        self._policy = make_policy({n.node_id for n in nodes})
        self._budget = budget or make_budget()
        self._registry = make_registry()
        self._frontier = make_frontier(requirements)
        self._validator = make_validator()

    def _synthesize_answer(self, query, verified_evidence):
        """Call the synthesis agent to produce a final answer from gathered evidence."""
        syn_fn = self._agent_functions.get("synthesis_agent")
        if not syn_fn:
            return None

        evidence_texts = []
        for ev in verified_evidence:
            text = ev.content.get("text", str(ev.content)) if isinstance(ev.content, dict) else str(ev.content)
            evidence_texts.append(f"[{ev.node_id}] {text}")

        if not evidence_texts:
            return None

        from bavr_agents.core.types import AgentExecutionRequest, AgentMessage
        evidence_msg = AgentMessage(
            message_id="msg_synth",
            sender_id="system",
            content="Gathered evidence:\n" + "\n---\n".join(evidence_texts)
        )
        request = AgentExecutionRequest(
            task=str(query) if not hasattr(query, 'question') else query.question,
            cycle=0,
            messages=(evidence_msg,),
            control=None,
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
            task=str(query) if not hasattr(query, 'question') else query.question,
            cycle=1,
            messages=(evidence_msg, followup_msg),
            control=None,
        )
        return syn_fn(followup_request)

    def _check_acceptance(self, query, verified, result):
        """Check frontier satisfaction or synthesize answer from evidence."""
        if self._frontier.is_satisfied:
            candidate = OutputCandidate(content={"query": query, "evidence_count": len(verified)})
            verified_ids = {r.evidence_id for r in verified}
            verifier = OutputVerifier(require_grounding=False)
            if verifier.verify(candidate, verified_ids).accepted:
                result.accepted = True
                result.final_output = candidate.content
                result.termination_reason = "accepted_frontier_satisfied"
                return True

        # Synthesis fallback
        if verified:
            syn_result = self._synthesize_answer(query, verified)
            if syn_result:
                syn_output = syn_result.get("output", {})
                final_answer = syn_output.get("final_answer", syn_output.get("answer", str(syn_output)))
                if final_answer and final_answer != "{}":
                    result.accepted = True
                    result.final_output = {"answer": str(final_answer), "evidence_count": len(verified)}
                    result.termination_reason = "accepted_synthesized"
                    return True
        return False

    def _run_all_agents(self, query, cycle):
        """Run ALL agents, return list of (proposal, decision) tuples."""
        proposals = []
        for a in self._agents:
            fn = self._agent_functions.get(a.agent_id)
            if fn:
                output = fn(_fake_req(query, cycle))
                if isinstance(output, dict) and "output" in output:
                    out = output["output"]
                    if isinstance(out, dict) and "proposals" in out:
                        for p in out["proposals"]:
                            decision = self._policy.evaluate_action(p)
                            proposals.append((p, decision))
        return proposals

    def run(self, query: Any, context: Any = None) -> BaselineResult:
        result = BaselineResult()

        for cycle in range(self._max_cycles):
            proposals = self._run_all_agents(query, cycle)

            if cycle == 0:
                result.initial_agent_calls = len(self._agents)
            else:
                result.revision_agent_calls += len(self._agents)
                result.revision_events += 1
                result.outer_revision_cycles += 1

            for proposal, decision in proposals:
                if decision.decision == SecurityDecisionType.ACCEPT:
                    backend = self._backends.get(proposal.node_id)
                    if backend:
                        items = backend.retrieve(proposal.node_id, proposal.action_type, query)
                        for i, item in enumerate(items):
                            ev = EvidenceRecord(
                                evidence_id=f"ev_{cycle}_{proposal.node_id}_{i}",
                                node_id=proposal.node_id,
                                source_id=proposal.agent_id,
                                content=item,
                                evidence_type=proposal.parameters.get("evidence_type", "generic"),
                                provenance=f"node={proposal.node_id}",
                            )
                            self._registry.add_candidate(ev)
                            self._validator.promote_if_valid(ev)
                            result.retrieval_calls += 1
                else:
                    result.denied_actions += 1

            self._frontier.update(self._registry.get_verified())
            verified = self._registry.get_verified()
            result.promoted_count = len(verified)

            if self._check_acceptance(query, verified, result):
                result.cycles = cycle + 1
                break

        if not result.accepted:
            result.termination_reason = result.termination_reason or "all_agent_max_cycles"
            result.cycles = self._max_cycles

        result.agent_invocations = result.initial_agent_calls + result.revision_agent_calls
        result.total_agent_calls = result.agent_invocations
        result.total_retrieval_calls = result.retrieval_calls
        result.exposure_consumed = self._budget.total_budget - self._budget.remaining_budget
        return result

    def reset(self) -> None:
        self._registry = make_registry()
        self._frontier = make_frontier(self._requirements)
        self._budget = make_budget()
