"""Base Agent interface."""

from __future__ import annotations

import abc
from typing import Any

from bavr_agents.core.types import (
    AgentExecutionRequest,
    AgentIdentity,
    AgentResult,
)


class Agent(abc.ABC):
    """Abstract base class for all agents.

    An agent receives an explicit AgentExecutionRequest and produces
    an AgentResult.  The agent does NOT know about tensors, BAVR
    propagation, or deterministic protocol internals.
    """

    def __init__(self, identity: AgentIdentity) -> None:
        self._identity = identity

    @property
    def identity(self) -> AgentIdentity:
        return self._identity

    @property
    def agent_id(self) -> str:
        return self._identity.agent_id

    @abc.abstractmethod
    def act(self, request: AgentExecutionRequest) -> AgentResult:
        """Execute one agent action.

        Args:
            request: The execution request containing task, context,
                     messages, control, cycle, and memory.

        Returns:
            An AgentResult with output, state, and metadata.
        """
        ...
