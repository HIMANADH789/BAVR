"""Evidence frontier — tracks unresolved requirements deterministically."""

from __future__ import annotations

from typing import Any, Callable

from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceRequirement


# Default support checker: type match + source constraint match
def _default_supports(req: EvidenceRequirement, ev: EvidenceRecord) -> bool:
    if req.evidence_types and ev.evidence_type not in req.evidence_types:
        return False
    if req.source_constraints and ev.node_id not in req.source_constraints:
        return False
    return True


class EvidenceFrontier:
    """Maintains evidence requirements and their satisfaction status.

    is_satisfied() is deterministic — it never delegates to an LLM.
    """

    def __init__(
        self,
        requirements: list[EvidenceRequirement] | None = None,
        support_checker: Callable[[EvidenceRequirement, EvidenceRecord], bool] | None = None,
    ) -> None:
        self._requirements: list[EvidenceRequirement] = list(requirements or [])
        self._support_checker = support_checker or _default_supports
        # u_r: 1 = unresolved, 0 = satisfied
        self._status: dict[str, int] = {
            r.requirement_id: 1 for r in self._requirements
        }

    @property
    def requirements(self) -> list[EvidenceRequirement]:
        return list(self._requirements)

    @property
    def is_satisfied(self) -> bool:
        return all(v == 0 for v in self._status.values())

    def unresolved_count(self) -> int:
        return sum(self._status.values())

    def get_unresolved(self) -> list[EvidenceRequirement]:
        return [r for r in self._requirements if self._status[r.requirement_id] == 1]

    def update(self, verified_evidence: list[EvidenceRecord]) -> list[str]:
        """Check verified evidence against requirements. Returns newly satisfied IDs."""
        newly_satisfied = []
        for req in self._requirements:
            if self._status[req.requirement_id] == 0:
                continue
            for ev in verified_evidence:
                if not ev.is_usable:
                    continue
                if self._support_checker(req, ev):
                    self._status[req.requirement_id] = 0
                    newly_satisfied.append(req.requirement_id)
                    break
        return newly_satisfied

    def reopen(self, requirement_ids: list[str]) -> None:
        """Reopen requirements (e.g., after revocation)."""
        for rid in requirement_ids:
            if rid in self._status:
                self._status[rid] = 1

    def snapshot(self) -> dict[str, int]:
        return dict(self._status)
