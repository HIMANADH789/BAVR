"""Application-level errors for security-bounded BAVR."""

from __future__ import annotations


class SecurityBoundedError(Exception):
    """Base error for the security-bounded system."""


class ConfigurationError(SecurityBoundedError):
    """Invalid configuration."""


class PolicyViolationError(SecurityBoundedError):
    """A security policy rejected an action."""


class RetrievalError(SecurityBoundedError):
    """Retrieval backend failure."""


class EvidenceValidationError(SecurityBoundedError):
    """Evidence failed validation."""


class EvidenceRevokedError(SecurityBoundedError):
    """Attempted to use revoked evidence."""


class BudgetExceededError(SecurityBoundedError):
    """Exposure budget exhausted."""


class RetractionError(SecurityBoundedError):
    """Retraction engine failure."""


class OutputVerificationError(SecurityBoundedError):
    """Output failed verification."""


class NodeError(SecurityBoundedError):
    """Node-level error."""


class AgentIntegrationError(SecurityBoundedError):
    """Agent integration error."""
