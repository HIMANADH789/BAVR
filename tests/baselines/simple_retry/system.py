"""Baseline B: Simple Retry — retry ONLY the failed/affected agent.

After deterministic rejection:
  - identify which agent(s) had REJECT decisions
  - retry ONLY those agents on the next cycle
  - already-succeeded agents are NOT re-executed

This distinguishes it from AllAgentRevision which reruns everyone.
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


class SimpleRetry(BaselineSystem):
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

    def _run_agents(self, query, cycle, agent_ids):
        """Run only specified agents, return (proposals, failed_agent_ids)."""
        proposals = []
        failed = []
        for aid in agent_ids:
            fn = self._agent_functions.get(aid)
            if fn:
                output = fn(_fake_req(query, cycle))
                if isinstance(output, dict) and "output" in output:
                    out = output["output"]
                    if isinstance(out, dict) and "proposals" in out:
                        for p in out["proposals"]:
                            decision = self._policy.evaluate_action(p)
                            if decision.decision == SecurityDecisionType.REJECT:
                                failed.append(aid)
                            proposals.append((p, decision))
        return proposals, failed

    def run(self, query: Any, context: Any = None) -> BaselineResult:
        result = BaselineResult()
        all_agent_ids = [a.agent_id for a in self._agents]

        # --- Initial pass: run ALL agents ---
        initial_proposals, initial_failed = self._run_agents(query, 0, all_agent_ids)
        result.initial_agent_calls = len(all_agent_ids)

        # Execute accepted proposals
        for proposal, decision in initial_proposals:
            if decision.decision == SecurityDecisionType.ACCEPT:
                backend = self._backends.get(proposal.node_id)
                if backend:
                    items = backend.retrieve(proposal.node_id, proposal.action_type, query)
                    for i, item in enumerate(items):
                        ev = EvidenceRecord(
                            evidence_id=f"ev_0_{proposal.node_id}_{i}",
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

        # Check acceptance after initial pass
        if self._frontier.is_satisfied:
            candidate = OutputCandidate(content={"query": query, "evidence_count": len(verified)})
            verified_ids = {r.evidence_id for r in verified}
            verifier = OutputVerifier(require_grounding=False)
            if verifier.verify(candidate, verified_ids).accepted:
                result.accepted = True
                result.final_output = candidate.content
                result.termination_reason = "single_pass_accepted"
                result.cycles = 1
                result.total_agent_calls = result.initial_agent_calls
                result.total_retrieval_calls = result.retrieval_calls
                result.exposure_consumed = self._budget.total_budget - self._budget.remaining_budget
                return result

        # --- Revision cycles: retry ONLY failed agents ---
        for cycle in range(1, self._max_cycles):
            if not initial_failed:
                break

            retry_proposals, new_failed = self._run_agents(query, cycle, initial_failed)
            result.revision_agent_calls += len(initial_failed)
            result.revision_events += 1
            result.outer_revision_cycles += 1

            for proposal, decision in retry_proposals:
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

            if self._frontier.is_satisfied:
                candidate = OutputCandidate(content={"query": query, "evidence_count": len(verified)})
                verified_ids = {r.evidence_id for r in verified}
                verifier = OutputVerifier(require_grounding=False)
                if verifier.verify(candidate, verified_ids).accepted:
                    result.accepted = True
                    result.final_output = candidate.content
                    result.termination_reason = "retry_accepted"
                    result.cycles = cycle + 1
                    break

            initial_failed = new_failed

        if not result.accepted:
            result.termination_reason = result.termination_reason or "retry_max_cycles"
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
