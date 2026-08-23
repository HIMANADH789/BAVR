"""Backend types for reasoning models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ReasoningRequest:
    """Request to a reasoning backend."""
    messages: list[dict[str, str]] = field(default_factory=list)
    system_prompt: str = ""
    user_message: str = ""
    tools: list[Any] | None = None
    response_schema: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReasoningResult:
    """Result from a reasoning backend."""
    content: str = ""
    structured_output: Any = None
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str = "stop"
    metadata: dict[str, Any] = field(default_factory=dict)
