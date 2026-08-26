"""Provider-neutral Gemini, Groq, and OpenRouter reasoning backends."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from bavr_agents.backends.base import ReasoningBackend
from bavr_agents.backends.rate_limit import (
    ProviderCallRecord,
    ProviderRateLimiter,
    ProviderRatePolicy,
    ProviderRateLimitError,
)
from bavr_agents.backends.types import ReasoningRequest, ReasoningResult


class ProviderRequestError(RuntimeError):
    """A provider request failed after configured retries."""


class HTTPJSONTransport:
    """Small stdlib transport, injectable in tests and free of extra SDKs."""

    def __call__(self, url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> tuple[int, dict[str, str], dict[str, Any]]:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
                return response.status, dict(response.headers), json.loads(body) if body else {}
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8")
            try:
                data = json.loads(body) if body else {}
            except json.JSONDecodeError:
                data = {"error": body[:500]}
            return error.code, dict(error.headers), data


class _HTTPProviderBackend(ReasoningBackend):
    def __init__(
        self,
        *,
        provider: str,
        model: str,
        api_key: str,
        base_url: str,
        timeout: float = 60.0,
        limiter: ProviderRateLimiter | None = None,
        transport: Callable | None = None,
    ) -> None:
        if not api_key:
            raise ValueError(f"{provider} API key is required")
        self.provider = provider
        self.model = model
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._limiter = limiter or ProviderRateLimiter()
        self._transport = transport or HTTPJSONTransport()

    @property
    def call_records(self) -> list[ProviderCallRecord]:
        return list(self._limiter.records)

    def _request(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        last_error: Exception | None = None
        for attempt in range(1, self._limiter.policy.max_retries + 2):
            # Very rough estimation of tokens for TPM check
            estimated_tokens = 256
            if "messages" in payload:
                estimated_tokens = sum(len(str(m.get("content", ""))) // 4 for m in payload["messages"]) + payload.get("max_tokens", 1024)
            elif "contents" in payload:
                estimated_tokens = 1024

            self._limiter.wait_for_slot(estimated_tokens)
            self._limiter.acquire_concurrency()
            try:
                started = time.time()
                status = None
                headers: dict[str, str] = {}
                try:
                    status, headers, response = self._transport(
                        self._base_url, {"Authorization": f"Bearer {self._api_key}"}, payload, self._timeout,
                    )
                    self._limiter.update_from_headers(headers)
                    retry_after = _retry_after(headers)
                    if status == 429:
                        delay = self._limiter.retry_delay(attempt, retry_after)
                        self._limiter.record(ProviderCallRecord(self.provider, self.model, started, time.time(), "rate_limited", attempt, status, "rate_limit", delay))
                        if attempt > self._limiter.policy.max_retries:
                            raise ProviderRateLimitError(f"{self.provider} rate limit persisted after retries")
                        self._limiter._sleep(delay)
                        continue
                    if status >= 400:
                        message = _error_message(response)
                        self._limiter.record(ProviderCallRecord(self.provider, self.model, started, time.time(), "error", attempt, status, "provider_error"))
                        raise ProviderRequestError(f"{self.provider} returned HTTP {status}: {message}")
                    usage = response.get("usage") or response.get("usageMetadata") or {}
                    self._limiter.record(ProviderCallRecord(self.provider, self.model, started, time.time(), "success", attempt, status, usage=usage))
                    return response, usage
                except (urllib.error.URLError, TimeoutError) as error:
                    last_error = error
                    self._limiter.record(ProviderCallRecord(self.provider, self.model, started, time.time(), "network_error", attempt, status, type(error).__name__))
                    if attempt > self._limiter.policy.max_retries:
                        break
                    self._limiter._sleep(self._limiter.retry_delay(attempt))
            finally:
                self._limiter.release_concurrency()
        raise ProviderRequestError(f"{self.provider} request failed after retries: {last_error}") from last_error


class OpenAICompatibleBackend(_HTTPProviderBackend):
    """Backend for Groq and OpenRouter chat-completions APIs."""
    def generate(self, request: ReasoningRequest) -> ReasoningResult:
        messages = list(request.messages)
        if request.system_prompt:
            messages.insert(0, {"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.user_message})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(os.getenv("LLM_TEMPERATURE", "0.1")),
            "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "1024")),
        }
        response, usage = self._request(payload)
        choice = (response.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content", "")
        return ReasoningResult(content=content if isinstance(content, str) else json.dumps(content), usage=usage, finish_reason=choice.get("finish_reason", "stop"), metadata={"provider": self.provider, "model": self.model})


class GroqBackend(OpenAICompatibleBackend):
    def __init__(self, model: str, api_key: str, **kwargs: Any) -> None:
        super().__init__(provider="groq", model=model, api_key=api_key, base_url="https://api.groq.com/openai/v1/chat/completions", **kwargs)


class OpenRouterBackend(OpenAICompatibleBackend):
    def __init__(self, model: str, api_key: str, **kwargs: Any) -> None:
        super().__init__(provider="openrouter", model=model, api_key=api_key, base_url="https://openrouter.ai/api/v1/chat/completions", **kwargs)


class GeminiBackend(_HTTPProviderBackend):
    def __init__(self, model: str, api_key: str, **kwargs: Any) -> None:
        super().__init__(provider="gemini", model=model, api_key=api_key, base_url=f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", **kwargs)

    def _request(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        self._base_url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self._api_key}"
        return super()._request(payload)

    def generate(self, request: ReasoningRequest) -> ReasoningResult:
        parts = []
        if request.system_prompt:
            parts.append({"text": request.system_prompt})
        parts.append({"text": request.user_message})
        response, usage = self._request({"contents": [{"role": "user", "parts": parts}]})
        candidates = response.get("candidates") or [{}]
        content = ((candidates[0].get("content") or {}).get("parts") or [{}])[0].get("text", "")
        return ReasoningResult(content=content, usage=usage, finish_reason=candidates[0].get("finishReason", "STOP"), metadata={"provider": self.provider, "model": self.model})


def backend_from_env(
    *,
    provider: str | None = None,
    model: str | None = None,
    limiter: ProviderRateLimiter | None = None,
    transport: Callable | None = None,
) -> ReasoningBackend:
    """Construct one configured backend without printing or returning secrets."""
    provider = (provider or os.getenv("LLM_PROVIDER", "")).strip().lower()
    mode = os.getenv("LLM_MODE", "mock").strip().lower()
    
    if mode == "stochastic_mock":
        from bavr_agents.backends.mock import StochasticMockReasoningBackend
        return StochasticMockReasoningBackend()
    elif mode == "mock":
        from bavr_agents.backends.mock import MockReasoningBackend
        return MockReasoningBackend()
        
    if mode != "real":
        raise ValueError("Unsupported LLM_MODE; use mock, stochastic_mock, or real")
        
    if not provider:
        if os.getenv("GROQ_API_KEY"):
            provider = "groq"
        else:
            raise ValueError("LLM_PROVIDER is required in real mode: gemini, groq, or openrouter")
            

    common = {"limiter": limiter, "transport": transport}
    if provider == "groq":
        return GroqBackend(model or os.getenv("GROQ_PRIMARY_MODEL", os.getenv("LLM_MODEL", "llama-3.1-8b-instant")), os.getenv("GROQ_API_KEY", os.getenv("LLM_API_KEY", "")), **common)
    if provider == "openrouter":
        return OpenRouterBackend(model or os.getenv("OPENROUTER_FREE_MODEL", os.getenv("LLM_MODEL", "openrouter/free")), os.getenv("OPEN_ROUTER_API_KEY", os.getenv("LLM_API_KEY", "")), **common)
    if provider in {"gemini", "google"}:
        return GeminiBackend(model or os.getenv("GOOGLE_FAST_MODEL", os.getenv("LLM_MODEL", "gemini-2.0-flash")), os.getenv("GOOGLE_API_KEY", os.getenv("LLM_API_KEY", "")), **common)
    raise ValueError("Unsupported LLM_PROVIDER; use gemini, groq, openrouter, or mock")


def build_agent_backends_from_env(
    agent_ids: list[str],
    *,
    assignment_mode: str | None = None,
    limiter_factory: Callable[[], ProviderRateLimiter] | None = None,
) -> dict[str, ReasoningBackend]:
    """Build homogeneous, provider-diverse, or heterogeneous assignments.

    Assignment values come from environment variables named
    ``AGENT_PROVIDER_<ID>`` and ``AGENT_MODEL_<ID>``. Each backend receives its
    own limiter, preventing one agent's traffic from bypassing another's cap.
    """
    mode = (assignment_mode or os.getenv("AGENT_ASSIGNMENT_MODE", "homogeneous")).lower()
    if mode not in {"homogeneous", "provider_diverse", "heterogeneous"}:
        raise ValueError("AGENT_ASSIGNMENT_MODE must be homogeneous, provider_diverse, or heterogeneous")
    backends: dict[str, ReasoningBackend] = {}
    for agent_id in agent_ids:
        env_id = agent_id.upper().replace("-", "_")
        assigned_provider = os.getenv(f"AGENT_PROVIDER_{env_id}") if mode != "homogeneous" else None
        assigned_model = os.getenv(f"AGENT_MODEL_{env_id}") if mode == "heterogeneous" else None
        backends[agent_id] = backend_from_env(
            provider=assigned_provider,
            model=assigned_model,
            limiter=limiter_factory() if limiter_factory else None,
        )
    return backends


def _retry_after(headers: dict[str, str]) -> float | None:
    value = headers.get("Retry-After") or headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _error_message(response: dict[str, Any]) -> str:
    error = response.get("error", response)
    return str(error)[:500]
