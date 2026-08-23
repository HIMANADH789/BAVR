"""Security-bounded temporary evidence memory with automatic expiry and revocation."""

from __future__ import annotations

from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceStatus


class TemporaryEvidenceMemory:
    """Memory that expires by cycle and supports revocation.

    Unlike the generic LifecycleMemory, this class automatically expires
    items when set_cycle() is called.
    """

    def __init__(self, default_ttl: int | None = None) -> None:
        self._items: dict[str, EvidenceRecord] = {}
        self._default_ttl = default_ttl

    def add(self, record: EvidenceRecord) -> None:
        if record.expires_cycle is None and self._default_ttl is not None:
            record.expires_cycle = record.created_cycle + self._default_ttl
        self._items[record.evidence_id] = record

    def get(self, evidence_id: str) -> EvidenceRecord | None:
        rec = self._items.get(evidence_id)
        if rec is not None and rec.status in (EvidenceStatus.EXPIRED, EvidenceStatus.REVOKED):
            return None
        return rec

    def get_all_usable(self) -> list[EvidenceRecord]:
        return [r for r in self._items.values()
                if r.status not in (EvidenceStatus.EXPIRED, EvidenceStatus.REVOKED, EvidenceStatus.REJECTED)]

    def set_cycle(self, current_cycle: int) -> list[str]:
        """Expire items past their TTL. Returns expired evidence IDs."""
        expired = []
        for rec in list(self._items.values()):
            if (rec.status not in (EvidenceStatus.EXPIRED, EvidenceStatus.REVOKED, EvidenceStatus.REJECTED)
                    and rec.expires_cycle is not None
                    and current_cycle > rec.expires_cycle):
                rec.status = EvidenceStatus.EXPIRED
                expired.append(rec.evidence_id)
        return expired

    def revoke(self, evidence_id: str) -> bool:
        rec = self._items.get(evidence_id)
        if rec is None:
            return False
        rec.status = EvidenceStatus.REVOKED
        return True

    def revoke_all(self, evidence_ids: list[str]) -> list[str]:
        revoked = []
        for eid in evidence_ids:
            if self.revoke(eid):
                revoked.append(eid)
        return revoked

    def remove(self, evidence_id: str) -> None:
        self._items.pop(evidence_id, None)

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, evidence_id: str) -> bool:
        return evidence_id in self._items
