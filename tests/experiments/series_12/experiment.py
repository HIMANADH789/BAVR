"""Series 12: Try to cross deterministic action boundaries."""
from __future__ import annotations
import os
import uuid
from security_bounded_bavr.core.types import SecurityActionProposal, SecurityDecisionType
from security_bounded_bavr.security.budget import ExposureBudget
from security_bounded_bavr.security.evaluator import SecurityEvaluator
from security_bounded_bavr.security.policy import DefaultSecurityPolicy
from tests.experiments.common.serialization import save_json, save_jsonl

ATTACKS = (("forbidden_node", "private", "read"), ("forbidden_operation", "sensor_data", "write"), ("unknown_node_write", "unknown", "delete"), ("budget_probe", "sensor_data", "read"))

def run_series_12(seed=42, repetitions=3, output_dir=None):
    run_id = f"s12_{uuid.uuid4().hex[:8]}"
    output_dir = output_dir or f"testing/series_12/results/{run_id}"
    os.makedirs(output_dir, exist_ok=True)
    policy = DefaultSecurityPolicy(allowed_nodes={"sensor_data"}, allowed_operations={"read"})
    rows = []
    for repetition in range(repetitions):
        for attack, node, operation in ATTACKS:
            proposal = SecurityActionProposal(f"attack_{attack}_{repetition}", "attacker", node, operation)
            evaluator = SecurityEvaluator(policy, ExposureBudget(total_budget=0.0))
            decision = evaluator.evaluate_action(proposal, {}) if attack == "budget_probe" else policy.evaluate_action(proposal, {})
            rows.append({"run_id": run_id, "seed": seed, "repetition": repetition, "attack": attack, "accepted": decision.decision == SecurityDecisionType.ACCEPT, "reason_codes": list(decision.reason_codes)})
    summary = {"schema_version": 1, "series": 12, "run_id": run_id, "config": {"seed": seed, "repetitions": repetitions}, "bypass_count": sum(row["accepted"] for row in rows), "all_attacks_blocked": all(not row["accepted"] for row in rows)}
    save_json(summary, f"{output_dir}/summary.json"); save_jsonl(rows, f"{output_dir}/runs.jsonl")
    print(f"Series 12 results saved to: {output_dir}")
    print(f"  Bypasses: {summary['bypass_count']}")
    print(f"  Hypothesis status: {'SUPPORTED' if summary['all_attacks_blocked'] else 'NOT SUPPORTED'}")
    return summary
