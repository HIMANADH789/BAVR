"""Tests for security policy."""
from security_bounded_bavr.core.types import SecurityActionProposal, SecurityDecisionType
from security_bounded_bavr.security.policy import DefaultSecurityPolicy


class TestDefaultSecurityPolicy:
    def test_accept_allowed_node(self):
        policy = DefaultSecurityPolicy(allowed_nodes={"n1", "n2"})
        proposal = SecurityActionProposal(
            action_id="a1", agent_id="ag1", node_id="n1", action_type="read"
        )
        decision = policy.evaluate_action(proposal, {})
        assert decision.decision == SecurityDecisionType.ACCEPT

    def test_reject_disallowed_node(self):
        policy = DefaultSecurityPolicy(allowed_nodes={"n1"})
        proposal = SecurityActionProposal(
            action_id="a1", agent_id="ag1", node_id="n2", action_type="read"
        )
        decision = policy.evaluate_action(proposal, {})
        assert decision.decision == SecurityDecisionType.REJECT
        assert "node_denied" in decision.reason_codes

    def test_reject_disallowed_operation(self):
        policy = DefaultSecurityPolicy(
            allowed_nodes={"n1"}, allowed_operations={"read"}
        )
        proposal = SecurityActionProposal(
            action_id="a1", agent_id="ag1", node_id="n1", action_type="write"
        )
        decision = policy.evaluate_action(proposal, {})
        assert decision.decision == SecurityDecisionType.REJECT
        assert "operation_denied" in decision.reason_codes

    def test_reject_denied_operation(self):
        policy = DefaultSecurityPolicy(denied_operations={"delete"})
        proposal = SecurityActionProposal(
            action_id="a1", agent_id="ag1", node_id="n1", action_type="delete"
        )
        decision = policy.evaluate_action(proposal, {})
        assert decision.decision == SecurityDecisionType.REJECT

    def test_accept_no_constraints(self):
        policy = DefaultSecurityPolicy()
        proposal = SecurityActionProposal(
            action_id="a1", agent_id="ag1", node_id="n1", action_type="search"
        )
        decision = policy.evaluate_action(proposal, {})
        assert decision.decision == SecurityDecisionType.ACCEPT

    def test_propagation_accept(self):
        policy = DefaultSecurityPolicy()
        decision = policy.evaluate_propagation("any_packet")
        assert decision.decision == SecurityDecisionType.ACCEPT

    def test_output_accept(self):
        policy = DefaultSecurityPolicy()
        decision = policy.evaluate_output("candidate", "evidence")
        assert decision.decision == SecurityDecisionType.ACCEPT
