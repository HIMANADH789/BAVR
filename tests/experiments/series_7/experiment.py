"""Series 7: Measure affected-state precision after evidence revocation."""
from __future__ import annotations

import os
import uuid
from typing import Any

from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceRequirement, EvidenceStatus
from security_bounded_bavr.influence import InfluenceGraph, InfluenceRecord
from security_bounded_bavr.retraction import RetractionEngine
from tests.experiments.common.serialization import save_json, save_jsonl


def run_case() -> dict[str, Any]:
    registry = EvidenceRegistry()
    frontier = EvidenceFrontier(requirements=[EvidenceRequirement(
        requirement_id="sensor_req", evidence_types=frozenset({"sensor"}),
    )])
    graph = InfluenceGraph()
    engine = RetractionEngine(graph, registry, frontier)
    for evidence_id in ("E1", "E2"):
        record = EvidenceRecord(
            evidence_id=evidence_id, node_id="sensor_data",
            evidence_type="sensor" if evidence_id == "E1" else "maintenance",
            provenance=f"source={evidence_id}", status=EvidenceStatus.VERIFIED,
        )
        registry.add_candidate(record)
        registry.promote(evidence_id)
    frontier.update(registry.get_verified())
    graph.record(InfluenceRecord("i1", "E1", "analyst", "agent_a", 0))
    graph.record(InfluenceRecord("i2", "E1", "agent_a", "agent_b", 0))
    graph.record(InfluenceRecord("i3", "E2", "other", "agent_unaffected", 0))
    result = engine.retract("E1")
    return {
        "revoked": result.revoked_evidence_ids,
        "affected_agents": sorted(result.affected_agent_ids),
        "affected_states": sorted(result.affected_state_ids),
        "unaffected_agent_preserved": "agent_unaffected" not in result.affected_agent_ids,
        "frontier_reopened": not frontier.is_satisfied,
        "recomputation_required": result.recomputation_required,
    }


def run_series_7(seed: int = 42, repetitions: int = 3, output_dir: str | None = None) -> dict[str, Any]:
    run_id = f"s7_{uuid.uuid4().hex[:8]}"
    output_dir = output_dir or f"testing/series_7/results/{run_id}"
    os.makedirs(output_dir, exist_ok=True)
    rows = [{"run_id": run_id, "seed": seed, "repetition": rep, **run_case()}
            for rep in range(repetitions)]
    summary = {
        "schema_version": 1, "series": 7, "run_id": run_id,
        "config": {"seed": seed, "repetitions": repetitions},
        "all_retractions_require_recomputation": all(r["recomputation_required"] for r in rows),
        "all_frontiers_reopened": all(r["frontier_reopened"] for r in rows),
        "unaffected_states_preserved": all(r["unaffected_agent_preserved"] for r in rows),
    }
    save_json(summary, f"{output_dir}/summary.json")
    save_jsonl(rows, f"{output_dir}/runs.jsonl")
    print(f"Series 7 results saved to: {output_dir}")
    print(f"  Hypothesis status: {'SUPPORTED' if all(summary.values()) else 'NOT SUPPORTED'}")
    return summary
