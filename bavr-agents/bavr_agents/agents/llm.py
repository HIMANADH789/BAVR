"""LLMAgent — agent backed by a ReasoningBackend."""

from __future__ import annotations

from typing import Any

from bavr_agents.agents.base import Agent
from bavr_agents.backends.base import ReasoningBackend
from bavr_agents.backends.types import ReasoningRequest, ReasoningResult
from bavr_agents.core.types import (
    AgentControl,
    AgentExecutionRequest,
    AgentIdentity,
    AgentMessage,
    AgentResult,
)


class LLMAgent(Agent):
    """An agent whose execution is backed by a ReasoningBackend.

    The agent constructs a reasoning request from the execution request,
    calls the backend, and converts the result into an AgentResult.

    The prompt construction is split into helper methods for inspectability.
    """

    def __init__(
        self,
        identity: AgentIdentity,
        backend: ReasoningBackend,
        system_prompt: str | None = None,
    ) -> None:
        super().__init__(identity)
        self._backend = backend
        self._system_prompt = system_prompt or f"You are {identity.name}."
        if identity.role:
            self._system_prompt += f" Your role: {identity.role}."

    def act(self, request: AgentExecutionRequest) -> AgentResult:
        """Execute by calling the reasoning backend."""
        # Build components
        system_prompt = self.build_system_prompt(request)
        user_input = self.build_user_input(request)
        messages = self.build_messages(request)

        # Construct reasoning request
        reasoning_request = ReasoningRequest(
            messages=messages,
            system_prompt=system_prompt,
            user_message=user_input,
            metadata={"agent_id": self.agent_id, "cycle": request.cycle},
        )

        # Call backend
        result = self._backend.generate(reasoning_request)

        # Parse into AgentResult
        return self.parse_result(result, request)

    def build_system_prompt(self, request: AgentExecutionRequest) -> str:
        """Build the system prompt for the reasoning backend."""
        return self._system_prompt

    def build_user_input(self, request: AgentExecutionRequest) -> str:
        """Build the user input from the execution request."""
        parts: list[str] = []
        parts.append(f"Task: {request.task}")
        if request.control is not None:
            control: AgentControl = request.control
            parts.append(f"Revision control: should_revise={control.should_revise}")
            if control.feedback is not None:
                parts.append(f"Feedback: {control.feedback}")
        return "\n".join(parts)

    def build_messages(self, request: AgentExecutionRequest) -> list[dict[str, str]]:
        """Build message list from incoming messages."""
        messages: list[dict[str, str]] = []
        for msg in request.messages:
            messages.append({
                "role": "user" if msg.sender_id != self.agent_id else "assistant",
                "content": str(msg.content),
            })
        return messages

    def parse_result(
        self, result: ReasoningResult, request: AgentExecutionRequest
    ) -> AgentResult:
        """Parse a ReasoningResult into an AgentResult."""
        return AgentResult(
            agent_id=self.agent_id,
            output=result.content,
            state=result.structured_output or result.content,
            cycle=request.cycle,
            messages_sent=(),
            metadata={
                "finish_reason": result.finish_reason,
                "usage": result.usage,
            },
        )
