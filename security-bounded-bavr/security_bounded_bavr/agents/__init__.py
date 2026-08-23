"""Agent configuration and registry for security-bounded system."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from bavr_agents.agents.base import Agent
from bavr_agents.agents.functional import FunctionalAgent
from bavr_agents.core.types import AgentIdentity, AgentResult, AgentExecutionRequest


@dataclass
class SecurityAgentConfig:
    agent_id: str
    node_id: str
    role: str = "analyst"
    specialization: str = ""
    capabilities: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class SecurityAgentRegistry:
    """Builds and manages agents from SecurityAgentConfig."""

    def __init__(self) -> None:
        self._configs: dict[str, SecurityAgentConfig] = {}
        self._agents: dict[str, Agent] = {}

    def register_config(self, config: SecurityAgentConfig) -> None:
        if config.agent_id in self._configs:
            raise ValueError(f"Duplicate agent_id: {config.agent_id!r}")
        self._configs[config.agent_id] = config

    def register_agent(self, agent: Agent) -> None:
        self._agents[agent.agent_id] = agent

    def build_agent(self, config: SecurityAgentConfig,
                    function: Any = None) -> Agent:
        """Build a FunctionalAgent from config."""
        identity = AgentIdentity(
            agent_id=config.agent_id,
            name=config.agent_id,
            role=config.role,
        )
        if function is not None:
            agent = FunctionalAgent(identity=identity, function=function)
        else:
            # Default no-op agent
            def _noop(req: AgentExecutionRequest) -> dict:
                return {
                    "output": f"output_{config.agent_id}_{req.cycle}",
                    "state": f"state_{config.agent_id}_{req.cycle}",
                    "cycle": req.cycle,
                }
            agent = FunctionalAgent(identity=identity, function=_noop)
        self._agents[config.agent_id] = agent
        return agent

    def get(self, agent_id: str) -> Agent | None:
        return self._agents.get(agent_id)

    def get_config(self, agent_id: str) -> SecurityAgentConfig | None:
        return self._configs.get(agent_id)

    def list_ids(self) -> list[str]:
        return list(self._configs.keys())

    def list_agents(self) -> list[Agent]:
        return list(self._agents.values())

    def get_node_agents(self, node_id: str) -> list[Agent]:
        return [a for aid, a in self._agents.items()
                if self._configs.get(aid, SecurityAgentConfig(agent_id="", node_id="")).node_id == node_id]
