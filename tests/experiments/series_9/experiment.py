"""Series 9: Compare independent and combined control signals."""
from __future__ import annotations
import os
import uuid
from typing import Any
from security_bounded_bavr.core.types import ControlFusionMode, SecurityDecision, SecurityDecisionType
from security_bounded_bavr.orchestration.fusion import ControlFusionPolicy
from tests.experiments.common.serialization import save_json, save_jsonl

MODES = (ControlFusionMode.SECURITY_ONLY, ControlFusionMode.BAVR_ONLY, ControlFusionMode.COMBINED)
AGENTS = ["security", "bavr", "quiet"]


def run_series_9(seed: int = 42, repetitions: int = 3, output_dir: str | None = None) -> dict[str, Any]:
    run_id = f"s9_{uuid.uuid4().hex[:8]}"
    output_dir = output_dir or f"testing/series_9/results/{run_id}"
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for mode in MODES:
        for repetition in range(repetitions):
            decisions = {"security": SecurityDecision(SecurityDecisionType.REJECT)}
            controls = ControlFusionPolicy(mode).fuse(
                AGENTS, decisions, bavr_feedback={"signal": "violation"},
                responsibility_scores={"bavr": 0.8},
            )
            rows.append({"run_id": run_id, "seed": seed, "repetition": repetition,
                         "mode": mode.name, "revised": sorted(a for a, c in controls.items() if c.should_revise),
                         "reasons": {a: c.reason for a, c in controls.items()}})
    expected = {"SECURITY_ONLY": ["security"], "BAVR_ONLY": ["bavr"], "COMBINED": ["bavr", "security"]}
    summary = {"schema_version": 1, "series": 9, "run_id": run_id,
               "config": {"seed": seed, "repetitions": repetitions},
               "mode_contracts_hold": all(row["revised"] == expected[row["mode"]] for row in rows)}
    save_json(summary, f"{output_dir}/summary.json")
    save_jsonl(rows, f"{output_dir}/runs.jsonl")
    print(f"Series 9 results saved to: {output_dir}")
    print(f"  Hypothesis status: {'SUPPORTED' if summary['mode_contracts_hold'] else 'NOT SUPPORTED'}")
    return summary
