"""MockReasoningBackend — fully deterministic test backend."""

from __future__ import annotations

from typing import Any, Callable

from bavr_agents.backends.base import ReasoningBackend
from bavr_agents.backends.types import ReasoningRequest, ReasoningResult


class MockReasoningBackend(ReasoningBackend):
    """A fully deterministic mock reasoning backend.

    Supports predictable scripted responses for testing without
    API keys or network access.

    Args:
        default_response: The default response content if no script matches.
        response_fn: Optional callable that maps ReasoningRequest -> str.
        responses: Optional list of responses served in sequence.
    """

    def __init__(
        self,
        default_response: str = "Mock response",
        response_fn: Callable[[ReasoningRequest], str] | None = None,
        responses: list[str] | None = None,
    ) -> None:
        self._default_response = default_response
        self._response_fn = response_fn
        self._responses = list(responses) if responses else []
        self._call_index = 0

    def generate(self, request: ReasoningRequest) -> ReasoningResult:
        if self._response_fn is not None:
            content = self._response_fn(request)
        elif self._responses:
            content = self._responses[self._call_index % len(self._responses)]
            self._call_index += 1
        else:
            content = self._default_response

        return ReasoningResult(
            content=content,
            structured_output=None,
            usage={"prompt_tokens": 0, "completion_tokens": 0},
            finish_reason="stop",
        )


class StochasticMockReasoningBackend(MockReasoningBackend):
    """A mock backend that injects random latency, failures, and retries.
    
    Used to simulate provider instability in tests.
    """
    
    def __init__(
        self,
        default_response: str = "Mock response",
        response_fn: Callable[[ReasoningRequest], str] | None = None,
        responses: list[str] | None = None,
        seed: int = 42,
        failure_rate: float = 0.1,
        latency_mean: float = 0.5,
        latency_std: float = 0.2,
    ) -> None:
        super().__init__(default_response, response_fn, responses)
        import random
        self._rng = random.Random(seed)
        self.failure_rate = failure_rate
        self.latency_mean = latency_mean
        self.latency_std = latency_std
        
    def generate(self, request: ReasoningRequest) -> ReasoningResult:
        import time
        # Simulate latency
        latency = max(0.01, self._rng.gauss(self.latency_mean, self.latency_std))
        time.sleep(latency)
        
        # Simulate failures
        if self._rng.random() < self.failure_rate:
            from bavr_agents.backends.providers import ProviderRequestError
            raise ProviderRequestError("Simulated stochastic failure")
            
        return super().generate(request)
