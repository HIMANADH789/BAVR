"""Tests for evidence types, registry, frontier, validator."""
import pytest
from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceStatus, EvidenceRequirement
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.evidence.validator import EvidenceValidator


class TestEvidenceRecord:
    def test_candidate(self):
        rec = EvidenceRecord(evidence_id="e1", node_id="n1", provenance="test")
        assert rec.status == EvidenceStatus.CANDIDATE
        assert not rec.is_usable

    def test_verified_usable(self):
        rec = EvidenceRecord(evidence_id="e1", node_id="n1", provenance="test")
        rec.status = EvidenceStatus.VERIFIED
        assert rec.is_usable

    def test_expired_not_usable(self):
        rec = EvidenceRecord(evidence_id="e1", node_id="n1", expires_cycle=5)
        rec.status = EvidenceStatus.EXPIRED
        assert not rec.is_usable
        assert rec.is_expired

    def test_no_expiry(self):
        rec = EvidenceRecord(evidence_id="e1", node_id="n1")
        assert not rec.is_expired


class TestEvidenceRegistry:
    def test_add_and_promote(self):
        reg = EvidenceRegistry()
        rec = EvidenceRecord(evidence_id="e1", node_id="n1", provenance="test")
        reg.add_candidate(rec)
        assert len(reg) == 1
        reg.promote("e1")
        assert reg.get("e1").status == EvidenceStatus.VERIFIED

    def test_reject(self):
        reg = EvidenceRegistry()
        reg.add_candidate(EvidenceRecord(evidence_id="e1", node_id="n1"))
        reg.reject("e1")
        assert reg.get("e1").status == EvidenceStatus.REJECTED

    def test_expire(self):
        reg = EvidenceRegistry()
        reg.add_candidate(EvidenceRecord(evidence_id="e1", node_id="n1", expires_cycle=3))
        expired = reg.expire(5)
        assert "e1" in expired

    def test_revoke(self):
        reg = EvidenceRegistry()
        reg.add_candidate(EvidenceRecord(evidence_id="e1", node_id="n1"))
        reg.revoke("e1")
        assert reg.get("e1").status == EvidenceStatus.REVOKED

    def test_get_verified(self):
        reg = EvidenceRegistry()
        reg.add_candidate(EvidenceRecord(evidence_id="e1", node_id="n1"))
        reg.add_candidate(EvidenceRecord(evidence_id="e2", node_id="n1"))
        reg.promote("e1")
        verified = reg.get_verified()
        assert len(verified) == 1
        assert verified[0].evidence_id == "e1"


class TestEvidenceFrontier:
    def test_empty_satisfied(self):
        frontier = EvidenceFrontier(requirements=[])
        assert frontier.is_satisfied

    def test_unsatisfied(self):
        req = EvidenceRequirement(requirement_id="r1", evidence_types=frozenset({"sensor"}))
        frontier = EvidenceFrontier(requirements=[req])
        assert not frontier.is_satisfied
        assert frontier.unresolved_count() == 1

    def test_satisfied_by_matching_evidence(self):
        req = EvidenceRequirement(requirement_id="r1", evidence_types=frozenset({"sensor"}))
        frontier = EvidenceFrontier(requirements=[req])
        ev = EvidenceRecord(evidence_id="e1", node_id="n1", evidence_type="sensor")
        ev.status = EvidenceStatus.VERIFIED
        frontier.update([ev])
        assert frontier.is_satisfied

    def test_not_satisfied_by_wrong_type(self):
        req = EvidenceRequirement(requirement_id="r1", evidence_types=frozenset({"sensor"}))
        frontier = EvidenceFrontier(requirements=[req])
        ev = EvidenceRecord(evidence_id="e1", node_id="n1", evidence_type="document")
        ev.status = EvidenceStatus.VERIFIED
        frontier.update([ev])
        assert not frontier.is_satisfied

    def test_reopen(self):
        req = EvidenceRequirement(requirement_id="r1")
        frontier = EvidenceFrontier(requirements=[req])
        ev = EvidenceRecord(evidence_id="e1", node_id="n1")
        ev.status = EvidenceStatus.VERIFIED
        frontier.update([ev])
        assert frontier.is_satisfied
        frontier.reopen(["r1"])
        assert not frontier.is_satisfied

    def test_snapshot(self):
        req = EvidenceRequirement(requirement_id="r1")
        frontier = EvidenceFrontier(requirements=[req])
        snap = frontier.snapshot()
        assert snap["r1"] == 1  # unresolved


class TestEvidenceValidator:
    def test_valid(self):
        validator = EvidenceValidator(required_fields=["provenance"])
        rec = EvidenceRecord(evidence_id="e1", node_id="n1", provenance="test")
        ok, errors = validator.validate(rec)
        assert ok
        assert errors == []

    def test_missing_provenance(self):
        validator = EvidenceValidator(required_fields=["provenance"])
        rec = EvidenceRecord(evidence_id="e1", node_id="n1", provenance="")
        ok, errors = validator.validate(rec)
        assert not ok
        assert any("provenance" in e for e in errors)

    def test_type_check(self):
        validator = EvidenceValidator(allowed_types={"sensor", "document"})
        rec = EvidenceRecord(evidence_id="e1", node_id="n1", evidence_type="malware",
                             provenance="test")
        ok, errors = validator.validate(rec)
        assert not ok
        assert any("type" in e.lower() for e in errors)

    def test_promote_if_valid(self):
        validator = EvidenceValidator()
        rec = EvidenceRecord(evidence_id="e1", node_id="n1", provenance="test")
        ok, errors = validator.promote_if_valid(rec)
        assert ok
        assert rec.status == EvidenceStatus.VERIFIED
