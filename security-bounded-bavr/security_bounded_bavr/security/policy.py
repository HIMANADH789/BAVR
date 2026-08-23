"""Security policy — deterministic, non-LLM authorization."""

from __future__ import annotations

import abc
from typing import Any

from security_bounded_bavr.core.types import (
    SecurityActionProposal,
    SecurityDecision,
    SecurityDecisionType,
)


class SecurityPolicy(abc.ABC):
    """Abstract security policy. All decisions are deterministic."""

    @abc.abstractmethod
    def evaluate_action(self, proposal: SecurityActionProposal,
                        authorization_state: dict[str, bool]) -> SecurityDecision:
        ...

    @abc.abstractmethod
    def evaluate_propagation(self, packet: Any) -> SecurityDecision:
        ...

    @abc.abstractmethod
    def evaluate_output(self, candidate: Any, evidence: Any) -> SecurityDecision:
        ...


class DefaultSecurityPolicy(SecurityPolicy):
    """Configurable policy using allow-lists and budget constraints."""

    def __init__(
        self,
        allowed_nodes: set[str] | None = None,
        allowed_operations: set[str] | None = None,
        denied_operations: set[str] | None = None,
        require_node_in_scope: bool = True,
    ) -> None:
        self._allowed_nodes = allowed_nodes  # None = all nodes allowed
        self._allowed_operations = allowed_operations
        self._denied_operations = denied_operations or set()
        self._require_node_in_scope = require_node_in_scope

    def evaluate_action(self, proposal: SecurityActionProposal,
                        authorization_state: dict[str, bool] | None = None) -> SecurityDecision:
        authorization_state = authorization_state or {}

        # Check node access
        if self._require_node_in_scope and self._allowed_nodes is not None:
            if proposal.node_id not in self._allowed_nodes:
                return SecurityDecision(
                    decision=SecurityDecisionType.REJECT,
                    reason_codes=("node_denied",),
                    violations=(f"Node {proposal.node_id!r} not in allowed set",),
                )

        # Check operation access
        if self._allowed_operations is not None:
            if proposal.action_type not in self._allowed_operations:
                return SecurityDecision(
                    decision=SecurityDecisionType.REJECT,
                    reason_codes=("operation_denied",),
                    violations=(f"Operation {proposal.action_type!r} not allowed",),
                )

        if proposal.action_type in self._denied_operations:
            return SecurityDecision(
                decision=SecurityDecisionType.REJECT,
                reason_codes=("operation_denied",),
                violations=(f"Operation {proposal.action_type!r} explicitly denied",),
            )

        return SecurityDecision(
            decision=SecurityDecisionType.ACCEPT,
            exposure_cost=1.0,
        )

    def evaluate_propagation(self, packet: Any) -> SecurityDecision:
        return SecurityDecision(decision=SecurityDecisionType.ACCEPT)

    def evaluate_output(self, candidate: Any, evidence: Any) -> SecurityDecision:
        return SecurityDecision(decision=SecurityDecisionType.ACCEPT)
