"""Series 10: Record scheduler work as agent count grows."""
from __future__ import annotations
import os
import uuid
from security_bounded_bavr.agents import SecurityAgentConfig
from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.evidence.types import EvidenceRequirement
from security_bounded_bavr.influence import InfluenceGraph
from security_bounded_bavr.orchestration.schedulers import FrontierDrivenScheduler
from tests.experiments.common.serialization import save_json, save_jsonl

COUNTS = (2, 5, 10, 20)

def run_series_10(seed=42, repetitions=3, output_dir=None):
    run_id = f"s10_{uuid.uuid4().hex[:8]}"
    output_dir = output_dir or f"testing/series_10/results/{run_id}"
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    requirement = EvidenceRequirement(requirement_id="r", source_constraints=frozenset({"node_0"}))
    for count in COUNTS:
        configs = {f"agent_{i}": SecurityAgentConfig(agent_id=f"agent_{i}", node_id="node_0" if i == 0 else f"node_{i}") for i in range(count)}
        frontier = EvidenceFrontier([requirement])
        selected = FrontierDrivenScheduler().select_agents(tuple(configs), frontier, EvidenceRegistry(), InfluenceGraph(), configs)
        rows.append({"run_id": run_id, "seed": seed, "repetition": 0, "agent_count": count, "selected_count": len(selected), "selected": selected})
    summary = {"schema_version": 1, "series": 10, "run_id": run_id, "config": {"seed": seed, "repetitions": repetitions, "counts": COUNTS}, "measurements": rows, "linear_scan_observed": all(r["selected_count"] == 1 for r in rows)}
    save_json(summary, f"{output_dir}/summary.json")
    save_jsonl(rows, f"{output_dir}/runs.jsonl")
    print(f"Series 10 results saved to: {output_dir}")
    print(f"  Hypothesis status: {'SUPPORTED' if summary['linear_scan_observed'] else 'NOT SUPPORTED'}")
    return summary
