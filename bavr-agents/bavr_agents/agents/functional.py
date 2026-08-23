"""FunctionalAgent — deterministic agent backed by a callable."""

from __future__ import annotations

from typing import Callable

from bavr_agents.agents.base import Agent
from bavr_agents.core.types import (
    AgentExecutionRequest,
    AgentIdentity,
    AgentResult,
)


class FunctionalAgent(Agent):
    """A simple deterministic agent backed by a callable function.

    Useful for tests, toy examples, and experiments without LLM APIs.

    Args:
        identity:  The agent's identity.
        function:  A callable that receives AgentExecutionRequest and returns
                   a dict with at least 'output' and 'state' keys, or any
                   object with .output and .state attributes.
    """

    def __init__(
        self,
        identity: AgentIdentity,
        function: Callable[[AgentExecutionRequest], dict | AgentResult],
    ) -> None:
        super().__init__(identity)
        self._function = function

    def act(self, request: AgentExecutionRequest) -> AgentResult:
        result = self._function(request)

        if isinstance(result, AgentResult):
            return result

        # Expect a dict-like with output and state
        return AgentResult(
            agent_id=self.agent_id,
            output=result.get("output"),
            state=result.get("state"),
            cycle=request.cycle,
            messages_sent=result.get("messages_sent", ()),
            metadata=result.get("metadata", {}),
        )
