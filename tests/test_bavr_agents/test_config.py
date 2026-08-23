"""Tests for configuration schema."""
import json
from bavr_agents.config.schema import (
    AgentSystemConfig,
    AgentSpecConfig,
    BackendConfig,
    MemoryConfig,
    CommunicationConfig,
    OrchestrationConfig,
    TracingConfig,
)


class TestAgentSystemConfig:
    def test_defaults(self):
        config = AgentSystemConfig()
        assert config.agents == []
        assert config.backend.backend_type == "mock"
        assert config.orchestration.max_agent_cycles == 10
        assert config.tracing.enabled is True
        assert config.seed == 42

    def test_to_dict(self):
        config = AgentSystemConfig()
        d = config.to_dict()
        assert isinstance(d, dict)
        assert "agents" in d
        assert "backend" in d
        assert "orchestration" in d

    def test_to_json(self):
        config = AgentSystemConfig()
        j = config.to_json()
        parsed = json.loads(j)
        assert parsed["seed"] == 42

    def test_from_dict(self):
        d = {
            "agents": [{"agent_id": "a1", "name": "Agent 1"}],
            "backend": {"backend_type": "mock"},
            "memory": {"capacity": 10},
            "communication": {"topology": "all_to_all"},
            "orchestration": {"max_agent_cycles": 5},
            "tracing": {"enabled": False},
            "seed": 123,
        }
        config = AgentSystemConfig.from_dict(d)
        assert len(config.agents) == 1
        assert config.agents[0].agent_id == "a1"
        assert config.backend.backend_type == "mock"
        assert config.memory.capacity == 10
        assert config.communication.topology == "all_to_all"
        assert config.orchestration.max_agent_cycles == 5
        assert config.tracing.enabled is False
        assert config.seed == 123

    def test_from_json_round_trip(self):
        config = AgentSystemConfig(seed=99)
        j = config.to_json()
        config2 = AgentSystemConfig.from_json(j)
        assert config2.seed == 99

    def test_with_multiple_agents(self):
        config = AgentSystemConfig(
            agents=[
                AgentSpecConfig(agent_id="a1", name="Agent 1", role="analyst"),
                AgentSpecConfig(agent_id="a2", name="Agent 2", capabilities=["coding"]),
            ],
        )
        assert len(config.agents) == 2
        assert config.agents[0].role == "analyst"
        assert config.agents[1].capabilities == ["coding"]


class TestSubConfigs:
    def test_backend_config(self):
        bc = BackendConfig(backend_type="openai", default_response="hello")
        assert bc.backend_type == "openai"

    def test_memory_config(self):
        mc = MemoryConfig(capacity=50, policy="fifo")
        assert mc.capacity == 50
        assert mc.policy == "fifo"

    def test_communication_config(self):
        cc = CommunicationConfig(topology="explicit_graph", adjacency={"a": {"b": True}})
        assert cc.topology == "explicit_graph"
        assert cc.adjacency["a"]["b"] is True

    def test_orchestration_config(self):
        oc = OrchestrationConfig(max_agent_cycles=3, scheduler="top_k", top_k=2)
        assert oc.max_agent_cycles == 3
        assert oc.scheduler == "top_k"
        assert oc.top_k == 2

    def test_tracing_config(self):
        tc = TracingConfig(enabled=False)
        assert tc.enabled is False
