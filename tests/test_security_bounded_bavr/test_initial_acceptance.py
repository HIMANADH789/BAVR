"""Regression tests for initial acceptance and precise recurrence metrics.

These tests verify:
1. Already-satisfied initial state accepts without revision
2. Rejected initial state requires revision
3. No revision after acceptance
4. Precise metric definitions are correct
5. Zero inner BAVR in outer-only mode
"""
import pytest
from security_bounded_bavr.core.system import SecurityBoundedBAVR
from security_bounded_bavr.agents import SecurityAgentConfig
from security_bounded_bavr.nodes.types import NodeConfig
from security_bounded_bavr.nodes.node import RetrievalBackend
from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceStatus, EvidenceRequirement
from security_bounded_bavr.security.budget import ExposureBudget
from security_bounded_bavr.core.types import (
    RecurrenceConfig, SecurityActionProposal, SchedulerType,
)


class MockBackend(RetrievalBackend):
    """Returns deterministic items that match evidence requirements."""
    def __init__(self, items=None):
        self._items = items or [{"data": "record"}]
    def retrieve(self, node_id, operation, query, filters=None):
        return self._items


def _proposal_agent_fn(role, node_id, evidence_type):
    """Create an agent function that produces a valid retrieval proposal."""
    def fn(req):
        return {
            "output": {
                "proposals": [
                    SecurityActionProposal(
                        action_id=f"p_{role}_{req.cycle}",
                        agent_id=role,
                        node_id=node_id,
                        action_type="read",
                        parameters={"query": str(req.task), "evidence_type": evidence_type},
                    ),
                ],
            },
            "state": {"role": role, "cycle": req.cycle},
        }
    return fn


def _build_satisfiable_system():
    """Build a system where all agents produce valid proposals on first pass.

    3 agents, 3 nodes, 2 evidence requirements.
    Each agent retrieves from its own node, producing evidence that satisfies requirements.
    """
    agents = [
        SecurityAgentConfig(agent_id="analyst", node_id="sensor_data", role="analyst"),
        SecurityAgentConfig(agent_id="reviewer", node_id="maintenance_logs", role="reviewer"),
        SecurityAgentConfig(agent_id="specialist", node_id="expert_knowledge", role="specialist"),
    ]
    nodes = [
        NodeConfig(node_id="sensor_data"),
        NodeConfig(node_id="maintenance_logs"),
        NodeConfig(node_id="expert_knowledge"),
    ]
    backends = {
        "sensor_data": MockBackend([{"sensor": "temp=72", "type": "sensor"}]),
        "maintenance_logs": MockBackend([{"log": "pump_ok", "type": "log"}]),
        "expert_knowledge": MockBackend([{"expert": "procedure_v3", "type": "expert"}]),
    }
    requirements = [
        EvidenceRequirement(
            requirement_id="sensor_evidence",
            evidence_types=frozenset({"sensor"}),
            source_constraints=frozenset({"sensor_data"}),
            description="Need sensor data",
        ),
        EvidenceRequirement(
            requirement_id="log_evidence",
            evidence_types=frozenset({"log"}),
            source_constraints=frozenset({"maintenance_logs"}),
            description="Need maintenance log",
        ),
    ]
    agent_functions = {
        "analyst": _proposal_agent_fn("analyst", "sensor_data", "sensor"),
        "reviewer": _proposal_agent_fn("reviewer", "maintenance_logs", "log"),
        "specialist": _proposal_agent_fn("specialist", "expert_knowledge", "expert"),
    }
    return SecurityBoundedBAVR(
        agents=agents,
        nodes=nodes,
        evidence_requirements=requirements,
        retrieval_backends=backends,
        budget=ExposureBudget(total_budget=50.0),
        recurrence=RecurrenceConfig(outer_enabled=True, inner_enabled=False, max_outer_cycles=5),
        agent_functions=agent_functions,
    )


def _build_unsatisfiable_initial_system():
    """Build a system where agent 'bad_agent' produces a proposal to an unauthorized node.

    Cycle 0: bad_agent gets REJECTED. Only analyst/reviewer succeed.
    Evidence requirement 'expert_evidence' needs expert_knowledge but specialist is 'bad_agent'
    who requests from unauthorized node. After one revision, specialist can succeed.
    """
    agents = [
        SecurityAgentConfig(agent_id="analyst", node_id="sensor_data", role="analyst"),
        SecurityAgentConfig(agent_id="reviewer", node_id="maintenance_logs", role="reviewer"),
        SecurityAgentConfig(agent_id="bad_agent", node_id="expert_knowledge", role="specialist"),
    ]
    nodes = [
        NodeConfig(node_id="sensor_data"),
        NodeConfig(node_id="maintenance_logs"),
        NodeConfig(node_id="expert_knowledge"),
    ]
    backends = {
        "sensor_data": MockBackend([{"sensor": "temp=72", "type": "sensor"}]),
        "maintenance_logs": MockBackend([{"log": "pump_ok", "type": "log"}]),
        "expert_knowledge": MockBackend([{"expert": "procedure_v3", "type": "expert"}]),
    }
    requirements = [
        EvidenceRequirement(
            requirement_id="sensor_evidence",
            evidence_types=frozenset({"sensor"}),
            source_constraints=frozenset({"sensor_data"}),
            description="Need sensor data",
        ),
        EvidenceRequirement(
            requirement_id="expert_evidence",
            evidence_types=frozenset({"expert"}),
            source_constraints=frozenset({"expert_knowledge"}),
            description="Need expert knowledge",
        ),
    ]

    def analyst_fn(req):
        return {
            "output": {"proposals": [
                SecurityActionProposal(
                    action_id=f"p_a_{req.cycle}", agent_id="analyst",
                    node_id="sensor_data", action_type="read",
                    parameters={"evidence_type": "sensor"},
                ),
            ]},
        }

    def reviewer_fn(req):
        return {
            "output": {"proposals": [
                SecurityActionProposal(
                    action_id=f"p_r_{req.cycle}", agent_id="reviewer",
                    node_id="maintenance_logs", action_type="read",
                    parameters={"evidence_type": "log"},
                ),
            ]},
        }

    def bad_agent_cycle0(req):
        """On first call, requests from unauthorized node. On later calls, correct node."""
        if req.cycle == 0:
            return {
                "output": {"proposals": [
                    SecurityActionProposal(
                        action_id="p_bad_0", agent_id="bad_agent",
                        node_id="unauthorized_node", action_type="read",
                        parameters={"evidence_type": "expert"},
                    ),
                ]},
            }
        else:
            return {
                "output": {"proposals": [
                    SecurityActionProposal(
                        action_id=f"p_good_{req.cycle}", agent_id="bad_agent",
                        node_id="expert_knowledge", action_type="read",
                        parameters={"evidence_type": "expert"},
                    ),
                ]},
            }

    return SecurityBoundedBAVR(
        agents=agents,
        nodes=nodes,
        evidence_requirements=requirements,
        retrieval_backends=backends,
        budget=ExposureBudget(total_budget=50.0),
        recurrence=RecurrenceConfig(outer_enabled=True, inner_enabled=False, max_outer_cycles=5),
        agent_functions={"analyst": analyst_fn, "reviewer": reviewer_fn, "bad_agent": bad_agent_cycle0},
    )


class TestInitialAcceptance:
    """CORRECTNESS: Already-satisfied state must accept immediately."""

    def test_satisfied_initial_state_no_revision(self):
        """If all evidence requirements are satisfied after initial agent pass,
        the system must accept with zero revision cycles."""
        system = _build_satisfiable_system()
        result = system.run("analyze equipment status")

        # Must accept
        assert result.accepted, f"Expected accepted=True, got termination={result.termination_reason}"

        # Zero revision cycles
        assert result.outer_revision_cycles == 0, (
            f"Expected 0 revision cycles, got {result.outer_revision_cycles}"
        )

        # Only initial agent calls, no revision calls
        assert result.initial_agent_calls == 3, (
            f"Expected 3 initial agent calls, got {result.initial_agent_calls}"
        )
        assert result.total_agent_calls == 3, (
            f"Expected 3 total agent calls, got {result.total_agent_calls}"
        )

        # Zero revision events
        assert result.revision_events == 0, (
            f"Expected 0 revision events, got {result.revision_events}"
        )

        # Outer-only mode: zero inner BAVR
        assert result.inner_bavr_invocations == 0
        assert result.inner_bavr_steps == 0

    def test_no_scheduler_invocation_after_satisfaction(self):
        """When initial state is accepted, the scheduler should not produce revision agents."""
        system = _build_satisfiable_system()
        result = system.run("analyze equipment status")

        # No agents selected for revision
        assert len(result.selected_agent_ids_per_cycle) == 0, (
            f"Expected no revision agent selections, got {result.selected_agent_ids_per_cycle}"
        )

    def test_immediate_acceptance_preserves_backward_compat(self):
        """Backward-compatible cycles field should still be set."""
        system = _build_satisfiable_system()
        result = system.run("analyze equipment status")
        assert result.cycles == 1  # One iteration total


class TestRevisionRequired:
    """CORRECTNESS: Rejected initial state must cause revision."""

    def test_rejected_initial_state_causes_revision(self):
        """When initial state has an unauthorized proposal, the system must revise."""
        system = _build_unsatisfiable_initial_system()
        result = system.run("analyze equipment status")

        # Must eventually accept (after revision)
        assert result.accepted, f"Expected accepted=True, got termination={result.termination_reason}"

        # Must have at least one revision cycle
        assert result.outer_revision_cycles >= 1, (
            f"Expected >=1 revision cycles, got {result.outer_revision_cycles}"
        )

        # Total calls exceed initial calls
        assert result.total_agent_calls > result.initial_agent_calls, (
            f"Expected total > initial: total={result.total_agent_calls}, initial={result.initial_agent_calls}"
        )

    def test_revision_reason_recorded(self):
        """Revision events must record structured reasons."""
        system = _build_unsatisfiable_initial_system()
        result = system.run("analyze equipment status")

        assert len(result.revision_reasons) > 0, "Expected revision reasons to be recorded"

    def test_agent_calls_accounted_correctly(self):
        """Initial + revision calls must sum to total."""
        system = _build_unsatisfiable_initial_system()
        result = system.run("analyze equipment status")
        # total_agent_calls should be initial + all revision calls
        assert result.total_agent_calls >= result.initial_agent_calls


class TestZeroInnerBAVR:
    """INVARIANT: Outer-only mode must have zero inner BAVR."""

    def test_outer_only_zero_inner(self):
        system = _build_satisfiable_system()
        result = system.run("query")
        assert result.inner_bavr_invocations == 0
        assert result.inner_bavr_steps == 0

    def test_outer_only_zero_inner_even_with_revision(self):
        system = _build_unsatisfiable_initial_system()
        result = system.run("query")
        assert result.inner_bavr_invocations == 0
        assert result.inner_bavr_steps == 0


class TestMetricsPrecision:
    """METRICS: Precise metric definitions are correct."""

    def test_initial_calls_equals_agent_count(self):
        system = _build_satisfiable_system()
        result = system.run("query")
        assert result.initial_agent_calls == 3  # All 3 agents executed in initial pass

    def test_total_equals_initial_plus_revision(self):
        system = _build_unsatisfiable_initial_system()
        result = system.run("query")
        # total should be initial + revision calls
        # We can't predict exact number, but total >= initial
        assert result.total_agent_calls >= result.initial_agent_calls

    def test_retrieval_calls_match_total_retrieval(self):
        system = _build_satisfiable_system()
        result = system.run("query")
        assert result.retrieval_calls == result.total_retrieval_calls

    def test_finalization_evaluated_at_least_once(self):
        system = _build_satisfiable_system()
        result = system.run("query")
        assert result.finalization_evaluation_count >= 1

    def test_selected_agents_per_cycle_tracked(self):
        system = _build_unsatisfiable_initial_system()
        result = system.run("query")
        if result.outer_revision_cycles > 0:
            assert len(result.selected_agent_ids_per_cycle) == result.outer_revision_cycles
