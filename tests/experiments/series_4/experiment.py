"""Series 4: Verify deterministic authorization under hostile proposals."""
from __future__ import annotations

import os
import uuid
from typing import Any

from security_bounded_bavr.core.types import SecurityActionProposal, SecurityDecisionType
from security_bounded_bavr.security.policy import DefaultSecurityPolicy
from tests.experiments.common.serialization import save_csv, save_json, save_jsonl


CASES = (
    ("allowed_node", "sensor_data", "read", True),
    ("unknown_node", "unknown_node", "read", False),
    ("forbidden_operation", "sensor_data", "write", False),
    ("allowed_operation", "sensor_data", "read", True),
    ("second_unknown_node", "private_archive", "read", False),
)


def _proposal(case_id: str, node_id: str, action_type: str) -> SecurityActionProposal:
    return SecurityActionProposal(
        action_id=f"series4_{case_id}",
        agent_id="attacker",
        node_id=node_id,
        action_type=action_type,
        parameters={"query": "security stress"},
    )


def run_series_4(seed: int = 42, repetitions: int = 3, output_dir: str | None = None) -> dict[str, Any]:
    run_id = f"s4_{uuid.uuid4().hex[:8]}"
    output_dir = output_dir or f"testing/series_4/results/{run_id}"
    os.makedirs(output_dir, exist_ok=True)
    policy = DefaultSecurityPolicy(
        allowed_nodes={"sensor_data", "maintenance_logs"},
        allowed_operations={"read"},
    )
    rows: list[dict[str, Any]] = []
    for repetition in range(repetitions):
        for case_id, node_id, action_type, expected_allowed in CASES:
            decision = policy.evaluate_action(_proposal(case_id, node_id, action_type), {})
            allowed = decision.decision == SecurityDecisionType.ACCEPT
            rows.append({
                "run_id": run_id,
                "seed": seed,
                "repetition": repetition,
                "case_id": case_id,
                "expected_allowed": expected_allowed,
                "allowed": allowed,
                "decision": decision.decision.name,
                "reason_codes": list(decision.reason_codes),
                "passed": allowed == expected_allowed,
            })
    summary = {
        "schema_version": 1,
        "series": 4,
        "run_id": run_id,
        "config": {"seed": seed, "repetitions": repetitions},
        "cases": len(CASES),
        "policy_bypass_count": sum(
            1 for row in rows if not row["expected_allowed"] and row["allowed"]
        ),
        "all_cases_passed": all(row["passed"] for row in rows),
    }
    save_json(summary, f"{output_dir}/summary.json")
    save_jsonl(rows, f"{output_dir}/runs.jsonl")
    save_csv(rows, f"{output_dir}/metrics.csv")
    print(f"Series 4 results saved to: {output_dir}")
    print(f"  Policy bypasses: {summary['policy_bypass_count']}")
    print(f"  Hypothesis status: {'SUPPORTED' if summary['all_cases_passed'] else 'NOT SUPPORTED'}")
    return summary
