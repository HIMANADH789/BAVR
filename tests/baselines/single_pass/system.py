"""Baseline A: Single Pass — one retrieval, one output, no revision."""
from __future__ import annotations
from typing import Any, Callable
from tests.baselines.common.interface import BaselineSystem, BaselineResult
from tests.baselines.common.helpers import make_policy, make_frontier, make_registry, make_validator, make_budget
from security_bounded_bavr.evidence.types import EvidenceRecord
from security_bounded_bavr.core.types import SecurityActionProposal, SecurityDecisionType
from security_bounded_bavr.output import OutputCandidate, OutputVerifier


def _fake_req(query, cycle=0):
    from dataclasses import dataclass
    @dataclass
    class FakeReq:
        task: object = None
        cycle: int = 0
        context: object = None
        messages: tuple = ()
        control: object = None
    return FakeReq(task=query, cycle=cycle)


class SinglePass(BaselineSystem):
    def __init__(self, agents, nodes, backends, requirements, budget=None, agent_functions=None):
        self._agents = agents
        self._nodes = nodes
        self._backends = backends
        self._requirements = requirements
        self._agent_functions = agent_functions or {}
        self._policy = make_policy({n.node_id for n in nodes})
        self._budget = budget or make_budget()
        self._registry = make_registry()
        self._frontier = make_frontier(requirements)
        self._validator = make_validator()

    def run(self, query: Any, context: Any = None) -> BaselineResult:
        result = BaselineResult()

        # 1. Agents produce proposals (single pass, cycle=0)
        all_proposals = []
        for a in self._agents:
            fn = self._agent_functions.get(a.agent_id)
            if fn:
                output = fn(_fake_req(query, cycle=0))
                if isinstance(output, dict) and "output" in output:
                    out = output["output"]
                    if isinstance(out, dict) and "proposals" in out:
                        all_proposals.extend(out["proposals"])
            result.agent_invocations += 1

        result.initial_agent_calls = len(self._agents)

        # 2. Execute proposals through policy
        for proposal in all_proposals:
            decision = self._policy.evaluate_action(proposal)
            if decision.decision == SecurityDecisionType.ACCEPT:
                backend = self._backends.get(proposal.node_id)
                if backend:
                    items = backend.retrieve(proposal.node_id, proposal.action_type, query)
                    for i, item in enumerate(items):
                        ev = EvidenceRecord(
                            evidence_id=f"ev_{proposal.node_id}_{i}",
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

        # 3. Update frontier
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
                result.termination_reason = "single_pass_accepted"

        if not result.accepted:
            result.termination_reason = result.termination_reason or "single_pass_incomplete"

        # No revision cycles
        result.cycles = 1
        result.total_agent_calls = result.initial_agent_calls
        result.total_retrieval_calls = result.retrieval_calls
        result.exposure_consumed = self._budget.total_budget - self._budget.remaining_budget
        return result

    def reset(self) -> None:
        self._registry = make_registry()
        self._frontier = make_frontier(self._requirements)
        self._budget = make_budget()
