"""Tests for output verification."""
from security_bounded_bavr.output import OutputVerifier, OutputCandidate, ClaimEvidenceLink


class TestOutputVerifier:
    def test_grounded_output_accepted(self):
        verifier = OutputVerifier(require_grounding=True)
        candidate = OutputCandidate(
            content="answer",
            claims=[ClaimEvidenceLink(claim_id="c1", evidence_id="e1")],
        )
        result = verifier.verify(candidate, verified_evidence_ids={"e1"})
        assert result.accepted
        assert result.grounding_ok

    def test_ungrounded_claim_rejected(self):
        verifier = OutputVerifier(require_grounding=True)
        candidate = OutputCandidate(
            content="answer",
            claims=[ClaimEvidenceLink(claim_id="c1", evidence_id="missing")],
        )
        result = verifier.verify(candidate, verified_evidence_ids={"e1"})
        assert not result.accepted
        assert not result.grounding_ok
        assert len(result.violations) > 0

    def test_no_grounding_required(self):
        verifier = OutputVerifier(require_grounding=False)
        candidate = OutputCandidate(
            content="answer",
            claims=[ClaimEvidenceLink(claim_id="c1", evidence_id="missing")],
        )
        result = verifier.verify(candidate, verified_evidence_ids=set())
        assert result.accepted

    def test_no_claims_accepted(self):
        verifier = OutputVerifier(require_grounding=True)
        candidate = OutputCandidate(content="answer")
        result = verifier.verify(candidate, verified_evidence_ids=set())
        assert result.accepted
