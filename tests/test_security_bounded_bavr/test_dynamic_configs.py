"""Tests for dynamic agent/node configurations."""
from security_bounded_bavr.core.system import SecurityBoundedBAVR
from security_bounded_bavr.agents import SecurityAgentConfig
from security_bounded_bavr.nodes.types import NodeConfig
from security_bounded_bavr.nodes.node import RetrievalBackend
from security_bounded_bavr.core.types import RecurrenceConfig
from security_bounded_bavr.security.budget import ExposureBudget


class MockBackend(RetrievalBackend):
    def __init__(self, items=None):
        self._items = items or [{"data": "mock"}]
    def retrieve(self, node_id, operation, query, filters=None):
        return self._items


def _make(n_agents, n_nodes, recurrence=None):
    agents = [SecurityAgentConfig(agent_id=f"a{i}", node_id=f"n{i % n_nodes}") for i in range(n_agents)]
    nodes = [NodeConfig(node_id=f"n{i}") for i in range(n_nodes)]
    backends = {f"n{i}": MockBackend() for i in range(n_nodes)}
    return SecurityBoundedBAVR(
        agents=agents, nodes=nodes, retrieval_backends=backends,
        budget=ExposureBudget(total_budget=100.0),
        recurrence=recurrence or RecurrenceConfig(max_outer_cycles=3),
    )


class TestDynamicConfigurations:
    def test_2_agents_2_nodes(self):
        system = _make(2, 2)
        result = system.run("query")
        assert result.cycles >= 1
        assert result.agent_invocations >= 2

    def test_3_agents_3_nodes(self):
        system = _make(3, 3)
        result = system.run("query")
        assert result.agent_invocations >= 3

    def test_5_agents_5_nodes(self):
        system = _make(5, 5)
        result = system.run("query")
        assert result.agent_invocations >= 5

    def test_5_agents_3_nodes(self):
        system = _make(5, 3)
        result = system.run("query")
        assert result.agent_invocations >= 5
        # Node IDs should be n0, n1, n2
        assert "n0" in system._node_registry.list_ids()
        assert "n1" in system._node_registry.list_ids()
        assert "n2" in system._node_registry.list_ids()

    def test_4_agents_2_nodes(self):
        system = _make(4, 2)
        result = system.run("query")
        assert result.agent_invocations >= 4
        # Multiple agents share same nodes
        a0_cfg = system._agent_configs["a0"]
        a2_cfg = system._agent_configs["a2"]
        assert a0_cfg.node_id == a2_cfg.node_id  # Both map to n0

    def test_2_agents_4_nodes(self):
        system = _make(2, 4)
        result = system.run("query")
        assert result.agent_invocations >= 2

    def test_reset_between_runs(self):
        system = _make(2, 2)
        r1 = system.run("query1")
        system.reset()
        r2 = system.run("query2")
        assert r1.cycles >= 1
        assert r2.cycles >= 1


class TestRecurrenceConfig:
    def test_outer_only_default(self):
        system = _make(2, 2, recurrence=RecurrenceConfig(
            outer_enabled=True, inner_enabled=False,
        ))
        result = system.run("query")
        assert result.inner_bavr_invocations == 0
        assert result.inner_bavr_steps == 0

    def test_max_outer_cycles(self):
        system = _make(2, 2, recurrence=RecurrenceConfig(
            max_outer_cycles=2,
        ))
        result = system.run("query")
        assert result.cycles <= 3  # 0, 1, 2

    def test_inner_enabled_smoke(self):
        """Inner enabled but no engine — should not crash."""
        system = _make(2, 2, recurrence=RecurrenceConfig(
            outer_enabled=True, inner_enabled=True,
        ))
        result = system.run("query")
        assert result.cycles >= 1
        # No engine provided, so inner steps should be 0
        assert result.inner_bavr_invocations == 0
