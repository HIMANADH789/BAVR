"""Security evaluator — coordinates policy + budget."""

from __future__ import annotations

from security_bounded_bavr.core.types import (
    SecurityActionProposal,
    SecurityDecision,
    SecurityDecisionType,
)
from security_bounded_bavr.security.budget import ExposureBudget
from security_bounded_bavr.security.policy import SecurityPolicy


class SecurityEvaluator:
    """Central security evaluator. Checks policy AND budget before accepting."""

    def __init__(self, policy: SecurityPolicy, budget: ExposureBudget | None = None) -> None:
        self._policy = policy
        self._budget = budget

    def evaluate_action(self, proposal: SecurityActionProposal,
                        authorization_state: dict[str, bool] | None = None) -> SecurityDecision:
        decision = self._policy.evaluate_action(proposal, authorization_state)
        if decision.decision != SecurityDecisionType.ACCEPT:
            return decision

        # Check budget
        if self._budget is not None:
            cost = decision.exposure_cost
            if not self._budget.can_afford(cost):
                return SecurityDecision(
                    decision=SecurityDecisionType.REJECT,
                    reason_codes=("budget_exceeded",),
                    violations=("Exposure budget exhausted",),
                )

        return decision

    def approve_cost(self, cost: float, node_id: str | None = None) -> None:
        if self._budget is not None:
            self._budget.deduct(cost, node_id=node_id)

    def evaluate_propagation(self, packet: Any) -> SecurityDecision:
        return self._policy.evaluate_propagation(packet)

    def evaluate_output(self, candidate: Any, evidence: Any) -> SecurityDecision:
        return self._policy.evaluate_output(candidate, evidence)
