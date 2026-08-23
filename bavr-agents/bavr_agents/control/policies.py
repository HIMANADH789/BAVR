"""Control policy types."""

from __future__ import annotations

from enum import Enum, auto


class FailurePolicy(Enum):
    """How to handle agent execution failures."""
    FAIL_FAST = auto()        # Any failure terminates orchestration
    RETAIN_PREVIOUS = auto()  # Preserve previous result on failure


__all__ = ["FailurePolicy"]
