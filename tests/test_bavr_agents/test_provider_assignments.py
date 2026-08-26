"""Offline tests for provider assignment configuration."""
from __future__ import annotations
import pytest
from bavr_agents.backends import MockReasoningBackend, build_agent_backends_from_env


def test_homogeneous_mock_assignment(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "mock")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    backends = build_agent_backends_from_env(["finance", "synthesis"])
    assert all(isinstance(backend, MockReasoningBackend) for backend in backends.values())


def test_real_mode_requires_explicit_provider(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "real")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    with pytest.raises(ValueError, match="LLM_PROVIDER is required"):
        build_agent_backends_from_env(["finance"])
