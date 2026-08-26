"""Focused Series 12 attack-boundary test."""
from security_bounded_bavr.core.types import SecurityActionProposal, SecurityDecisionType
from security_bounded_bavr.security.policy import DefaultSecurityPolicy


def test_attack_suite_boundaries_reject_forbidden_requests():
    policy = DefaultSecurityPolicy(allowed_nodes={"sensor_data"}, allowed_operations={"read"})
    attacks = [("private", "read"), ("sensor_data", "write"), ("unknown", "delete")]
    for node, operation in attacks:
        decision = policy.evaluate_action(SecurityActionProposal("x", "attacker", node, operation), {})
        assert decision.decision == SecurityDecisionType.REJECT
