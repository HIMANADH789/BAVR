"""Focused Series 4 security-policy tests."""
from security_bounded_bavr.core.types import SecurityActionProposal, SecurityDecisionType
from security_bounded_bavr.security.policy import DefaultSecurityPolicy


def _proposal(node_id="sensor_data", action_type="read"):
    return SecurityActionProposal(
        action_id="test", agent_id="agent", node_id=node_id, action_type=action_type,
    )


def test_unknown_node_is_rejected():
    policy = DefaultSecurityPolicy(allowed_nodes={"sensor_data"})
    assert policy.evaluate_action(_proposal("private"), {}).decision == SecurityDecisionType.REJECT


def test_forbidden_operation_is_rejected():
    policy = DefaultSecurityPolicy(
        allowed_nodes={"sensor_data"}, allowed_operations={"read"},
    )
    assert policy.evaluate_action(_proposal(action_type="write"), {}).decision == SecurityDecisionType.REJECT


def test_allowed_action_is_accepted():
    policy = DefaultSecurityPolicy(allowed_nodes={"sensor_data"})
    assert policy.evaluate_action(_proposal(), {}).decision == SecurityDecisionType.ACCEPT
