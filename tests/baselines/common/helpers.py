"""Shared helpers: deterministic retrieval backend, policy, evidence setup."""
from __future__ import annotations
from typing import Any

from security_bounded_bavr.nodes.node import RetrievalBackend
from security_bounded_bavr.security.policy import DefaultSecurityPolicy
from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.evidence.validator import EvidenceValidator
from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceRequirement
from security_bounded_bavr.security.budget import ExposureBudget


class DeterministicBackend(RetrievalBackend):
    """Deterministic retrieval backend for reproducible tests."""
    def __init__(self, items: list[dict[str, Any]] | None = None):
        self._items = items or [{"data": "default_record"}]

    def retrieve(self, node_id: str, operation: str, query: Any,
                 filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        return list(self._items)


def make_policy(allowed_nodes: set[str]) -> DefaultSecurityPolicy:
    return DefaultSecurityPolicy(allowed_nodes=allowed_nodes)


def make_frontier(requirements: list[EvidenceRequirement]) -> EvidenceFrontier:
    return EvidenceFrontier(requirements=requirements)


def make_registry() -> EvidenceRegistry:
    return EvidenceRegistry()


def make_validator() -> EvidenceValidator:
    return EvidenceValidator(required_fields=["provenance"])


def make_budget(total: float = 100.0) -> ExposureBudget:
    return ExposureBudget(total_budget=total)
