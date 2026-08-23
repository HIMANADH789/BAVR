"""Abstract ReasoningBackend interface."""

from __future__ import annotations

import abc

from bavr_agents.backends.types import ReasoningRequest, ReasoningResult


class ReasoningBackend(abc.ABC):
    """Abstract interface for a reasoning backend (LLM or other model).

    The backend only performs model inference. It does NOT own:
    - BAVR recurrence
    - Agent scheduling
    - Deterministic acceptance
    """

    @abc.abstractmethod
    def generate(self, request: ReasoningRequest) -> ReasoningResult:
        """Generate a response from the reasoning backend.

        Args:
            request: The reasoning request.

        Returns:
            A ReasoningResult with the generated content.
        """
        ...
