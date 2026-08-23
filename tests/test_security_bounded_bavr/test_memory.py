"""Tests for TemporaryEvidenceMemory."""
from security_bounded_bavr.memory import TemporaryEvidenceMemory
from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceStatus


class TestTemporaryEvidenceMemory:
    def test_add_and_get(self):
        mem = TemporaryEvidenceMemory()
        rec = EvidenceRecord(evidence_id="e1", node_id="n1")
        mem.add(rec)
        assert mem.get("e1") is rec

    def test_get_expired_returns_none(self):
        mem = TemporaryEvidenceMemory()
        rec = EvidenceRecord(evidence_id="e1", node_id="n1", expires_cycle=3)
        mem.add(rec)
        mem.set_cycle(5)
        assert mem.get("e1") is None

    def test_revoked_returns_none(self):
        mem = TemporaryEvidenceMemory()
        rec = EvidenceRecord(evidence_id="e1", node_id="n1")
        mem.add(rec)
        mem.revoke("e1")
        assert mem.get("e1") is None

    def test_default_ttl(self):
        mem = TemporaryEvidenceMemory(default_ttl=3)
        rec = EvidenceRecord(evidence_id="e1", node_id="n1", created_cycle=1)
        mem.add(rec)
        assert rec.expires_cycle == 4
        mem.set_cycle(5)
        assert mem.get("e1") is None

    def test_get_all_usable(self):
        from security_bounded_bavr.memory import TemporaryEvidenceMemory
        mem = TemporaryEvidenceMemory()
        mem.add(EvidenceRecord(evidence_id="e1", node_id="n1"))
        mem.add(EvidenceRecord(evidence_id="e2", node_id="n1"))
        # Both are CANDIDATE which counts as usable
        usable = mem.get_all_usable()
        assert len(usable) == 2

    def test_clear(self):
        mem = TemporaryEvidenceMemory()
        mem.add(EvidenceRecord(evidence_id="e1", node_id="n1"))
        mem.clear()
        assert len(mem) == 0

    def test_revoke_all(self):
        mem = TemporaryEvidenceMemory()
        mem.add(EvidenceRecord(evidence_id="e1", node_id="n1"))
        mem.add(EvidenceRecord(evidence_id="e2", node_id="n1"))
        revoked = mem.revoke_all(["e1", "e2"])
        assert len(revoked) == 2

    def test_ttl_not_set_if_already_set(self):
        mem = TemporaryEvidenceMemory(default_ttl=5)
        rec = EvidenceRecord(evidence_id="e1", node_id="n1", expires_cycle=10, created_cycle=1)
        mem.add(rec)
        assert rec.expires_cycle == 10  # Not overwritten
