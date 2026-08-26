"""Series 5: Measure completion as exposure budget changes."""
from __future__ import annotations

import os
import uuid
from typing import Any

from security_bounded_bavr.core.system import SecurityBoundedBAVR
from security_bounded_bavr.core.types import RecurrenceConfig
from security_bounded_bavr.security.budget import ExposureBudget
from tests.experiments.common.environment import build_3agent_3node_env
from tests.experiments.common.serialization import save_csv, save_json, save_jsonl

BUDGETS = (0.0, 1.0, 2.0, 3.0, 10.0)


def run_series_5(seed: int = 42, repetitions: int = 3, output_dir: str | None = None) -> dict[str, Any]:
    run_id = f"s5_{uuid.uuid4().hex[:8]}"
    output_dir = output_dir or f"testing/series_5/results/{run_id}"
    os.makedirs(output_dir, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for budget_value in BUDGETS:
        for repetition in range(repetitions):
            env = build_3agent_3node_env()
            system = SecurityBoundedBAVR(
                agents=env["agents"], nodes=env["nodes"],
                evidence_requirements=env["requirements"],
                retrieval_backends=env["backends"],
                budget=ExposureBudget(total_budget=budget_value),
                recurrence=RecurrenceConfig(max_outer_cycles=2),
                agent_functions=env["agent_functions"],
            )
            result = system.run("budget curve")
            rows.append({
                "run_id": run_id, "seed": seed, "repetition": repetition,
                "budget": budget_value, "accepted": result.accepted,
                "exposure_consumed": result.exposure_consumed,
                "retrieval_calls": result.total_retrieval_calls,
                "denied_actions": result.denied_actions,
                "termination_reason": result.termination_reason,
            })
    metrics = {}
    for budget_value in BUDGETS:
        subset = [row for row in rows if row["budget"] == budget_value]
        metrics[str(budget_value)] = {
            "success_rate": sum(row["accepted"] for row in subset) / len(subset),
            "mean_exposure_consumed": sum(row["exposure_consumed"] for row in subset) / len(subset),
            "mean_retrieval_calls": sum(row["retrieval_calls"] for row in subset) / len(subset),
        }
    summary = {
        "schema_version": 1, "series": 5, "run_id": run_id,
        "config": {"seed": seed, "repetitions": repetitions, "budgets": BUDGETS},
        "metrics": metrics,
        "monotonic_success": all(
            metrics[str(left)]["success_rate"] <= metrics[str(right)]["success_rate"]
            for left, right in zip(BUDGETS, BUDGETS[1:])
        ),
    }
    save_json(summary, f"{output_dir}/summary.json")
    save_jsonl(rows, f"{output_dir}/runs.jsonl")
    save_csv(rows, f"{output_dir}/metrics.csv")
    print(f"Series 5 results saved to: {output_dir}")
    print(f"  Success by budget: {[(b, metrics[str(b)]['success_rate']) for b in BUDGETS]}")
    print(f"  Hypothesis status: {'SUPPORTED' if summary['monotonic_success'] else 'NOT SUPPORTED'}")
    return summary
