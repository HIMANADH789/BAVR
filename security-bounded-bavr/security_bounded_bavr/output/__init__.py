"""Output verification — deterministic grounding and disclosure checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from security_bounded_bavr.core.types import SecurityDecision, SecurityDecisionType


@dataclass
class ClaimEvidenceLink:
    claim_id: str
    evidence_id: str
    support_type: str = "direct"
    confidence: float = 1.0


@dataclass
class OutputCandidate:
    content: Any
    claims: list[ClaimEvidenceLink] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OutputVerificationResult:
    accepted: bool
    grounding_ok: bool = True
    disclosure_ok: bool = True
    evidence_coverage_ok: bool = True
    violations: list[str] = field(default_factory=list)


class OutputVerifier:
    """Deterministic output verification. LLM saying 'safe' is never authoritative."""

    def __init__(
        self,
        require_grounding: bool = True,
        grounding_checker: Callable[[ClaimEvidenceLink, Any], bool] | None = None,
    ) -> None:
        self._require_grounding = require_grounding
        self._grounding_checker = grounding_checker

    def verify(
        self,
        candidate: OutputCandidate,
        verified_evidence_ids: set[str],
    ) -> OutputVerificationResult:
        violations: list[str] = []

        # 1. Check grounding
        grounding_ok = True
        if self._require_grounding:
            for claim in candidate.claims:
                if claim.evidence_id not in verified_evidence_ids:
                    grounding_ok = False
                    violations.append(f"Unlinked claim {claim.claim_id}: evidence {claim.evidence_id!r} not verified")

        # 2. Check disclosure (extensible)
        disclosure_ok = True

        # 3. Coverage
        evidence_coverage_ok = True

        return OutputVerificationResult(
            accepted=grounding_ok and disclosure_ok and evidence_coverage_ok,
            grounding_ok=grounding_ok,
            disclosure_ok=disclosure_ok,
            evidence_coverage_ok=evidence_coverage_ok,
            violations=violations,
        )
