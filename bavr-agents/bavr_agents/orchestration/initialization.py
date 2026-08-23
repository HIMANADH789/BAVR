"""Initialization policies — decides which agents run first."""

from __future__ import annotations

import abc
from typing import Any, Sequence

from bavr_agents.agents.base import Agent


class InitializationPolicy(abc.ABC):
    """Decides which agents run during initialization (cycle 0)."""

    @abc.abstractmethod
    def select_initial_agents(
        self,
        agents: Sequence[Agent],
        task: Any,
        context: Any = None,
    ) -> Sequence[str]:
        """Return agent IDs that should run during initialization."""
        ...


class AllAgentsInitializationPolicy(InitializationPolicy):
    """Default: every registered agent runs once during initialization."""

    def select_initial_agents(
        self,
        agents: Sequence[Agent],
        task: Any,
        context: Any = None,
    ) -> Sequence[str]:
        return [a.agent_id for a in agents]
