"""Backend capability reporting."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BackendCapabilities:
    """Explicit capability reporting for reasoning backends.

    Prevents runtime failures from unsupported feature requests.
    """
    text_generation: bool = True
    structured_output: bool = False
    tool_calling: bool = False
    streaming: bool = False
    embeddings: bool = False

    def supports(self, capability: str) -> bool:
        """Check if a named capability is supported."""
        return getattr(self, capability, False)

    def assert_supports(self, capability: str) -> None:
        """Raise if capability is not supported."""
        if not self.supports(capability):
            raise CapabilityError(
                f"Backend does not support capability: {capability}"
            )


class CapabilityError(Exception):
    """Requested capability is not supported by the backend."""
