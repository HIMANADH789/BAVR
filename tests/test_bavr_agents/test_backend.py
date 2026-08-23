"""Tests for backends."""

import pytest
from bavr_agents.backends.base import ReasoningBackend
from bavr_agents.backends.mock import MockReasoningBackend
from bavr_agents.backends.types import ReasoningRequest, ReasoningResult


def test_reasoning_backend_is_abstract():
    with pytest.raises(TypeError):
        ReasoningBackend()


def test_mock_default_response():
    backend = MockReasoningBackend(default_response="default")
    result = backend.generate(ReasoningRequest())
    assert result.content == "default"
    assert result.finish_reason == "stop"


def test_mock_sequential_responses():
    backend = MockReasoningBackend(responses=["first", "second", "third"])
    r1 = backend.generate(ReasoningRequest())
    r2 = backend.generate(ReasoningRequest())
    r3 = backend.generate(ReasoningRequest())
    r4 = backend.generate(ReasoningRequest())  # wraps around
    assert r1.content == "first"
    assert r2.content == "second"
    assert r3.content == "third"
    assert r4.content == "first"  # wraps around


def test_mock_response_fn():
    def my_fn(req):
        return f"echo: {req.user_message}"

    backend = MockReasoningBackend(response_fn=my_fn)
    result = backend.generate(ReasoningRequest(user_message="hello"))
    assert result.content == "echo: hello"


def test_mock_result_fields():
    backend = MockReasoningBackend(default_response="test")
    result = backend.generate(ReasoningRequest())
    assert isinstance(result, ReasoningResult)
    assert result.content == "test"
    assert isinstance(result.usage, dict)
    assert result.structured_output is None
