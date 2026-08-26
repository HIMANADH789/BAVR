"""Series 6: Verify evidence usability across expiry and revocation."""
from __future__ import annotations

import os
import uuid
from typing import Any

from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceRequirement, EvidenceStatus
from tests.experiments.common.serialization import save_json, save_jsonl


def _requirement() -> EvidenceRequirement:
    return EvidenceRequirement(
        requirement_id="sensor_req",
        evidence_types=frozenset({"sensor"}),
        source_constraints=frozenset({"sensor_data"}),
    )


def _record(evidence_id: str, expires_cycle: int | None = None) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=evidence_id, node_id="sensor_data", source_id="analyst",
        evidence_type="sensor", provenance="sensor_data;op=read",
        expires_cycle=expires_cycle,
    )


def _run_case(kind: str) -> dict[str, Any]:
    frontier = EvidenceFrontier(requirements=[_requirement()])
    registry = EvidenceRegistry()
    record = _record(kind, expires_cycle=0 if kind == "expired" else None)
    registry.add_candidate(record)
    registry.promote(record.evidence_id)
    frontier.update(registry.get_verified())
    satisfied_before = frontier.is_satisfied
    if kind == "expired":
        registry.expire(1)
    else:
        registry.revoke(record.evidence_id)
    frontier.reopen(["sensor_req"])
    frontier.update(registry.get_verified())
    return {
        "case": kind,
        "status_after_invalidation": registry.get(record.evidence_id).status.name,
        "satisfied_before": satisfied_before,
        "satisfied_after": frontier.is_satisfied,
        "stale_support": frontier.is_satisfied,
    }


def run_series_6(seed: int = 42, repetitions: int = 3, output_dir: str | None = None) -> dict[str, Any]:
    run_id = f"s6_{uuid.uuid4().hex[:8]}"
    output_dir = output_dir or f"testing/series_6/results/{run_id}"
    os.makedirs(output_dir, exist_ok=True)
    rows = [{"run_id": run_id, "seed": seed, "repetition": rep, **case}
            for rep in range(repetitions) for case in (_run_case("expired"), _run_case("revoked"))]
    summary = {
        "schema_version": 1, "series": 6, "run_id": run_id,
        "config": {"seed": seed, "repetitions": repetitions},
        "stale_support_count": sum(row["stale_support"] for row in rows),
        "all_invalidated_unusable": all(
            row["status_after_invalidation"] in ("EXPIRED", "REVOKED") and not row["satisfied_after"]
            for row in rows
        ),
    }
    save_json(summary, f"{output_dir}/summary.json")
    save_jsonl(rows, f"{output_dir}/runs.jsonl")
    print(f"Series 6 results saved to: {output_dir}")
    print(f"  Stale evidence support count: {summary['stale_support_count']}")
    print(f"  Hypothesis status: {'SUPPORTED' if summary['all_invalidated_unusable'] else 'NOT SUPPORTED'}")
    return summary
