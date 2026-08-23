"""Configuration schema for bavr-agents."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class AgentSpecConfig:
    """Configuration for a single agent."""
    agent_id: str
    name: str
    role: str | None = None
    capabilities: list[str] = field(default_factory=list)
    specialization: str | None = None


@dataclass
class BackendConfig:
    """Configuration for a reasoning backend."""
    backend_type: str = "mock"  # "mock" or custom
    default_response: str = "Mock response"
    responses: list[str] = field(default_factory=list)


@dataclass
class MemoryConfig:
    """Configuration for memory."""
    capacity: int | None = None
    policy: str = "none"  # "none", "fifo", "ttl", "keep_recent"


@dataclass
class CommunicationConfig:
    """Configuration for inter-agent communication."""
    topology: str = "no_communication"  # "all_to_all", "no_communication", "explicit_graph"
    adjacency: dict[str, dict[str, bool]] = field(default_factory=dict)


@dataclass
class OrchestrationConfig:
    """Configuration for the outer orchestration."""
    max_agent_cycles: int = 10
    scheduler: str = "feedback_driven"  # "feedback_driven", "all_agents", "top_k"
    top_k: int = 1
    failure_policy: str = "retain_previous"  # "fail_fast", "retain_previous"


@dataclass
class TracingConfig:
    """Configuration for tracing."""
    enabled: bool = True


@dataclass
class AgentSystemConfig:
    """Complete agent system configuration."""
    agents: list[AgentSpecConfig] = field(default_factory=list)
    backend: BackendConfig = field(default_factory=BackendConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    communication: CommunicationConfig = field(default_factory=CommunicationConfig)
    orchestration: OrchestrationConfig = field(default_factory=OrchestrationConfig)
    tracing: TracingConfig = field(default_factory=TracingConfig)
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AgentSystemConfig:
        sub = {
            "agents": AgentSpecConfig,
            "backend": BackendConfig,
            "memory": MemoryConfig,
            "communication": CommunicationConfig,
            "orchestration": OrchestrationConfig,
            "tracing": TracingConfig,
        }
        kwargs = {}
        for k, v in d.items():
            if k == "agents" and isinstance(v, list):
                kwargs[k] = [AgentSpecConfig(**item) for item in v]
            elif k in sub and isinstance(v, dict):
                kwargs[k] = sub[k](**v)
            else:
                kwargs[k] = v
        return cls(**kwargs)

    @classmethod
    def from_json(cls, s: str) -> AgentSystemConfig:
        return cls.from_dict(json.loads(s))
