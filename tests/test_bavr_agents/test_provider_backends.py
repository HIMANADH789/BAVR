"""Offline tests for provider backends and free-tier pacing."""
from __future__ import annotations

from bavr_agents.backends import (
    GeminiBackend,
    GroqBackend,
    MockReasoningBackend,
    OpenRouterBackend,
    ProviderRateLimiter,
    ProviderRatePolicy,
    ReasoningRequest,
    backend_from_env,
)


def _limiter():
    return ProviderRateLimiter(
        ProviderRatePolicy(min_interval_seconds=0, max_calls_per_minute=10, max_retries=1, backoff_seconds=0),
        sleep=lambda _: None,
    )


def test_groq_parses_openai_compatible_response():
    def transport(url, headers, payload, timeout):
        assert "chat/completions" in url
        assert payload["model"] == "test-model"
        return 200, {}, {"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}], "usage": {"total_tokens": 3}}

    backend = GroqBackend("test-model", "secret", limiter=_limiter(), transport=transport)
    result = backend.generate(ReasoningRequest(system_prompt="system", user_message="question"))
    assert result.content == "hello"
    assert result.metadata == {"provider": "groq", "model": "test-model"}
    assert backend.call_records[0].outcome == "success"


def test_openrouter_retries_rate_limit_without_leaking_key():
    calls = []

    def transport(url, headers, payload, timeout):
        calls.append((url, headers, payload))
        if len(calls) == 1:
            return 429, {"Retry-After": "0"}, {"error": "limited"}
        return 200, {}, {"choices": [{"message": {"content": "ok"}}]}

    backend = OpenRouterBackend("openrouter/free", "secret-value", limiter=_limiter(), transport=transport)
    assert backend.generate(ReasoningRequest(user_message="question")).content == "ok"
    assert len(calls) == 2
    assert [record.outcome for record in backend.call_records] == ["rate_limited", "success"]
    assert all("secret-value" not in repr(record) for record in backend.call_records)


def test_gemini_parses_native_response():
    def transport(url, headers, payload, timeout):
        assert ":generateContent?key=" in url
        assert payload["contents"][0]["parts"][-1]["text"] == "question"
        return 200, {}, {"candidates": [{"content": {"parts": [{"text": "gemini"}]}, "finishReason": "STOP"}], "usageMetadata": {"totalTokenCount": 4}}

    backend = GeminiBackend("gemini-test", "secret", limiter=_limiter(), transport=transport)
    assert backend.generate(ReasoningRequest(user_message="question")).content == "gemini"


def test_backend_factory_keeps_mock_mode_offline(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "mock")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert isinstance(backend_from_env(), MockReasoningBackend)
