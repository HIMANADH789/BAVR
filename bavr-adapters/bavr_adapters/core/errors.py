"""Explicit error hierarchy for bavr-adapters."""

from __future__ import annotations


class AdapterError(Exception):
    """Base error for all adapter operations."""


class EncodingError(AdapterError):
    """State encoding failed."""


class DecodingError(AdapterError):
    """State decoding failed."""


class MappingError(AdapterError):
    """External ↔ BAVR unit mapping is invalid."""


class ShapeError(AdapterError):
    """Tensor shape mismatch."""


class FeedbackError(AdapterError):
    """Feedback extraction or construction failed."""


class TransitionError(AdapterError):
    """External transition failed."""


class ConfigurationError(AdapterError):
    """Adapter configuration is invalid."""


class DeviceError(AdapterError):
    """Device/dtype mismatch at the adapter boundary."""
