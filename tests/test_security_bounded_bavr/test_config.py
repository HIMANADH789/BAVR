"""Tests for configuration."""
import json
from security_bounded_bavr.config.schema import (
    SecurityBoundedConfig, PolicyConfig, BudgetConfig, EvidenceSBConfig,
    OrchestrationSBConfig, OutputSBConfig,
)
from security_bounded_bavr.agents import SecurityAgentConfig
from security_bounded_bavr.nodes.types import NodeConfig
from security_bounded_bavr.core.types import RecurrenceConfig, RetractionConfig


class TestSecurityBoundedConfig:
    def test_defaults(self):
        config = SecurityBoundedConfig()
        assert config.agents == []
        assert config.nodes == []
        assert config.seed == 42

    def test_to_dict(self):
        config = SecurityBoundedConfig(
            agents=[SecurityAgentConfig(agent_id="a1", node_id="n1")],
            nodes=[NodeConfig(node_id="n1")],
        )
        d = config.to_dict()
        assert len(d["agents"]) == 1
        assert d["agents"][0]["agent_id"] == "a1"

    def test_to_json_round_trip(self):
        config = SecurityBoundedConfig(
            agents=[SecurityAgentConfig(agent_id="a1", node_id="n1", role="analyst")],
            nodes=[NodeConfig(node_id="n1", node_type="sensor")],
            policy=PolicyConfig(allowed_nodes=["n1"]),
            budget=BudgetConfig(total_budget=50.0),
            evidence=EvidenceSBConfig(default_ttl=3),
            recurrence=RecurrenceConfig(max_outer_cycles=5),
            seed=99,
        )
        j = config.to_json()
        config2 = SecurityBoundedConfig.from_json(j)
        assert config2.seed == 99
        assert len(config2.agents) == 1
        assert config2.agents[0].role == "analyst"
        assert config2.budget.total_budget == 50.0
        assert config2.evidence.default_ttl == 3
        assert config2.recurrence.max_outer_cycles == 5

    def test_backward_compat_orchestration(self):
        config = SecurityBoundedConfig(
            orchestration=OrchestrationSBConfig(max_cycles=5, require_grounding=False),
        )
        d = config.to_dict()
        assert d["orchestration"]["max_cycles"] == 5

    def test_from_dict(self):
        d = {
            "agents": [{"agent_id": "a1", "node_id": "n1"}],
            "nodes": [{"node_id": "n1"}],
            "policy": {"allowed_nodes": ["n1"]},
        }
        config = SecurityBoundedConfig.from_dict(d)
        assert len(config.agents) == 1
        assert config.policy.allowed_nodes == ["n1"]

    def test_multiple_agents(self):
        config = SecurityBoundedConfig(
            agents=[
                SecurityAgentConfig(agent_id=f"a{i}", node_id=f"n{i}")
                for i in range(5)
            ],
            nodes=[NodeConfig(node_id=f"n{i}") for i in range(5)],
        )
        assert len(config.agents) == 5
        assert len(config.nodes) == 5

    def test_recurrence_config(self):
        config = SecurityBoundedConfig(
            recurrence=RecurrenceConfig(
                outer_enabled=True,
                inner_enabled=False,
                max_outer_cycles=3,
            ),
        )
        assert config.recurrence.outer_enabled is True
        assert config.recurrence.inner_enabled is False
        assert config.recurrence.max_outer_cycles == 3

    def test_retraction_config(self):
        from security_bounded_bavr.core.types import RetractionMode
        config = SecurityBoundedConfig(
            retraction=RetractionConfig(
                enabled=True,
                mode=RetractionMode.INFLUENCE_AWARE,
            ),
        )
        assert config.retraction.enabled is True
        assert config.retraction.mode == RetractionMode.INFLUENCE_AWARE
