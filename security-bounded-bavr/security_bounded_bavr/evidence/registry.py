"""Evidence registry — manages candidate and verified evidence."""

from __future__ import annotations

from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceStatus


class EvidenceRegistry:
    def __init__(self) -> None:
        self._records: dict[str, EvidenceRecord] = {}

    def add_candidate(self, record: EvidenceRecord) -> None:
        record.status = EvidenceStatus.CANDIDATE
        self._records[record.evidence_id] = record

    def promote(self, evidence_id: str) -> EvidenceRecord:
        rec = self._get(evidence_id)
        rec.status = EvidenceStatus.VERIFIED
        return rec

    def reject(self, evidence_id: str) -> EvidenceRecord:
        rec = self._get(evidence_id)
        rec.status = EvidenceStatus.REJECTED
        return rec

    def expire(self, current_cycle: int) -> list[str]:
        expired = []
        for rec in self._records.values():
            if (rec.status in (EvidenceStatus.CANDIDATE, EvidenceStatus.VERIFIED)
                    and rec.expires_cycle is not None
                    and current_cycle > rec.expires_cycle):
                rec.status = EvidenceStatus.EXPIRED
                expired.append(rec.evidence_id)
        return expired

    def revoke(self, evidence_id: str) -> EvidenceRecord:
        rec = self._get(evidence_id)
        rec.status = EvidenceStatus.REVOKED
        return rec

    def get(self, evidence_id: str) -> EvidenceRecord | None:
        return self._records.get(evidence_id)

    def get_verified(self) -> list[EvidenceRecord]:
        return [r for r in self._records.values() if r.is_usable]

    def get_active(self) -> list[EvidenceRecord]:
        return [r for r in self._records.values()
                if r.status not in (EvidenceStatus.EXPIRED, EvidenceStatus.REVOKED,
                                     EvidenceStatus.REJECTED)]

    def remove(self, evidence_id: str) -> None:
        self._records.pop(evidence_id, None)

    def _get(self, evidence_id: str) -> EvidenceRecord:
        rec = self._records.get(evidence_id)
        if rec is None:
            raise KeyError(f"Evidence {evidence_id!r} not found")
        return rec

    def __len__(self) -> int:
        return len(self._records)
