"""Core adapter types and interfaces."""

from bavr_adapters.core.types import (
    AdapterContext,
    AdapterFeedback,
    DecodedOutput,
    AdapterSession,
    AdapterStepResult,
    AdapterRunResult,
)
from bavr_adapters.core.interfaces import (
    StateEncoder,
    StateDecoder,
    ControlDecoder,
    UnitEncoder,
    UnitDecoder,
    ExternalTransition,
)

__all__ = [
    "AdapterContext",
    "AdapterFeedback",
    "DecodedOutput",
    "AdapterSession",
    "AdapterStepResult",
    "AdapterRunResult",
    "StateEncoder",
    "StateDecoder",
    "ControlDecoder",
    "UnitEncoder",
    "UnitDecoder",
    "ExternalTransition",
]
