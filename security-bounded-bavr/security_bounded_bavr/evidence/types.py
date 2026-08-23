"""Evidence types."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable


class EvidenceStatus(Enum):
    CANDIDATE = auto()
    VERIFIED = auto()
    TRANSFORMED = auto()
    EXPIRED = auto()
    REVOKED = auto()
    REJECTED = auto()


@dataclass
class EvidenceRecord:
    evidence_id: str
    node_id: str
    source_id: str = ""
    content: Any = None
    content_reference: str = ""
    evidence_type: str = "generic"
    provenance: str = ""
    security_class: str = "default"
    authorization_scope: str = "read"
    created_cycle: int = 0
    expires_cycle: int | None = None
    status: EvidenceStatus = EvidenceStatus.CANDIDATE
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_usable(self) -> bool:
        return self.status in (EvidenceStatus.VERIFIED, EvidenceStatus.TRANSFORMED)

    @property
    def is_expired(self) -> bool:
        if self.expires_cycle is None:
            return False
        return self.status == EvidenceStatus.EXPIRED


@dataclass(frozen=True)
class EvidenceRequirement:
    requirement_id: str
    description: str = ""
    evidence_types: frozenset[str] = frozenset({"generic"})
    source_constraints: frozenset[str] = frozenset()
    verification_rule: str = "any"
    required: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


# Type alias for the support checker function
SupportChecker = Callable[[EvidenceRequirement, EvidenceRecord], bool]
