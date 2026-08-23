"""bavr-adapters — adaptation layer between external systems and BAVR core.

This package translates representations and control information between
arbitrary external systems and the generic BAVR recurrent state-correction
architecture.

Dependency direction:

    applications
        →
    bavr-adapters
        →
    bavr-core

bavr-adapters does NOT contain:
- LLM providers
- agents
- RAG
- security logic
- application-specific protocols
"""

from bavr_adapters.core.types import (
    AdapterContext,
    AdapterFeedback,
    DecodedOutput,
    AdapterSession,
    AdapterStepResult,
    AdapterRunResult,
)
from bavr_adapters.core.results import EncodedState, ExternalTransitionResult
from bavr_adapters.core.mapping import StateMapping
from bavr_adapters.core.errors import (
    AdapterError,
    EncodingError,
    DecodingError,
    MappingError,
    ShapeError,
    DeviceError,
)
from bavr_adapters.decoding.control import BAVRControl, DefaultControlDecoder
from bavr_adapters.integration.runner import BAVRAdapterRunner

__all__ = [
    # Core types
    "AdapterContext",
    "AdapterFeedback",
    "DecodedOutput",
    "AdapterSession",
    "AdapterStepResult",
    "AdapterRunResult",
    # New types
    "EncodedState",
    "ExternalTransitionResult",
    "StateMapping",
    # Errors
    "AdapterError",
    "EncodingError",
    "DecodingError",
    "MappingError",
    "ShapeError",
    "DeviceError",
    # Control
    "BAVRControl",
    "DefaultControlDecoder",
    # Runner
    "BAVRAdapterRunner",
]

__version__ = "0.1.0"
