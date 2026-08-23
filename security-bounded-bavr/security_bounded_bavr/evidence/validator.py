"""Evidence validator — validates candidate evidence before promotion."""

from __future__ import annotations

from typing import Any

from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceStatus


class EvidenceValidator:
    """Deterministic evidence validation. No LLM involvement."""

    def __init__(
        self,
        required_fields: list[str] | None = None,
        allowed_types: set[str] | None = None,
        custom_checks: list[Any] | None = None,
    ) -> None:
        self._required_fields = required_fields or []
        self._allowed_types = allowed_types
        self._custom_checks = custom_checks or []

    def validate(self, record: EvidenceRecord) -> tuple[bool, list[str]]:
        errors: list[str] = []

        # Check required fields
        for field_name in self._required_fields:
            val = getattr(record, field_name, None)
            if val is None or (isinstance(val, str) and not val):
                errors.append(f"Missing required field: {field_name}")

        # Check evidence type
        if self._allowed_types and record.evidence_type not in self._allowed_types:
            errors.append(f"Disallowed evidence type: {record.evidence_type!r}")

        # Check provenance exists
        if not record.provenance:
            errors.append("Missing provenance")

        return (len(errors) == 0, errors)

    def promote_if_valid(self, record: EvidenceRecord) -> tuple[bool, list[str]]:
        ok, errors = self.validate(record)
        if ok:
            record.status = EvidenceStatus.VERIFIED
        return ok, errors
