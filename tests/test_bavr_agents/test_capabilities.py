"""Tests for backend capabilities system."""
import pytest
from bavr_agents.backends.capabilities import (
    BackendCapabilities,
    CapabilityError,
)


class TestBackendCapabilities:
    def test_defaults(self):
        caps = BackendCapabilities()
        assert caps.text_generation is True
        assert caps.structured_output is False
        assert caps.tool_calling is False
        assert caps.streaming is False
        assert caps.embeddings is False

    def test_supports_text_generation(self):
        caps = BackendCapabilities()
        assert caps.supports("text_generation") is True

    def test_supports_returns_false_for_missing(self):
        caps = BackendCapabilities()
        assert caps.supports("tool_calling") is False

    def test_supports_unknown_capability(self):
        caps = BackendCapabilities()
        assert caps.supports("nonexistent") is False

    def test_custom_capabilities(self):
        caps = BackendCapabilities(
            text_generation=True,
            structured_output=True,
            tool_calling=True,
            streaming=True,
        )
        assert caps.supports("structured_output") is True
        assert caps.supports("tool_calling") is True
        assert caps.supports("streaming") is True
        assert caps.supports("embeddings") is False

    def test_assert_supports_passes(self):
        caps = BackendCapabilities(text_generation=True)
        caps.assert_supports("text_generation")  # Should not raise

    def test_assert_supports_raises(self):
        caps = BackendCapabilities()
        with pytest.raises(CapabilityError, match="tool_calling"):
            caps.assert_supports("tool_calling")

    def test_error_message_contains_capability_name(self):
        caps = BackendCapabilities()
        with pytest.raises(CapabilityError) as exc_info:
            caps.assert_supports("streaming")
        assert "streaming" in str(exc_info.value)
