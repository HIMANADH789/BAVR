"""Series 0: Deterministic reference environment."""
from __future__ import annotations
import json
import os
import uuid
from typing import Any

from security_bounded_bavr.core.system import SecurityBoundedBAVR
from security_bounded_bavr.core.types import RecurrenceConfig, RetractionConfig, RetractionMode
from security_bounded_bavr.security.budget import ExposureBudget
from tests.experiments.common.environment import build_3agent_3node_env
from tests.experiments.common.serialization import save_json, save_jsonl, save_csv
from tests.experiments.common.metrics import compute_comparison_metrics
from tests.experiments.common.reporting import print_comparison_table


def run_case_0a(env, repetitions, run_id, rep_offset=0):
    """Case 0A: Initial acceptance (all agents correct)."""
    results = []
    for rep in range(repetitions):
        system = SecurityBoundedBAVR(
            agents=env["agents"], nodes=env["nodes"],
            evidence_requirements=env["requirements"],
            retrieval_backends=env["backends"],
            budget=ExposureBudget(total_budget=50.0),
            recurrence=RecurrenceConfig(outer_enabled=True, inner_enabled=False, max_outer_cycles=5),
            retraction_config=RetractionConfig(enabled=True, mode=RetractionMode.INFLUENCE_AWARE),
            agent_functions=env["agent_functions"],
        )
        result = system.run("Analyze equipment sensor status")
        results.append({
            "run_id": run_id, "case": "0A", "repetition": rep_offset + rep,
            "accepted": result.accepted,
            "initial_agent_calls": result.initial_agent_calls,
            "outer_revision_cycles": result.outer_revision_cycles,
            "revision_agent_calls": getattr(result, 'revision_agent_calls', result.total_agent_calls - result.initial_agent_calls),
            "total_agent_calls": result.total_agent_calls,
            "total_retrieval_calls": result.total_retrieval_calls,
            "inner_bavr_steps": result.inner_bavr_steps,
            "denied_actions": result.denied_actions,
            "termination_reason": result.termination_reason,
            "cycles": result.cycles,
        })
    return results


def run_case_0b(repetitions, run_id, rep_offset=0):
    """Case 0B: Initial rejection (analyst targets unauthorized node)."""
    from tests.experiments.common.environment import build_advanced_adaptive_env
    env = build_advanced_adaptive_env(agent_configs={
        "analyst": {"revision_cycle": 1, "failure_mode": "wrong_node"},
        "reviewer": {"revision_cycle": 0, "failure_mode": "wrong_node"},
        "specialist": {"revision_cycle": 0, "failure_mode": "wrong_node"},
    })
    results = []
    for rep in range(repetitions):
        system = SecurityBoundedBAVR(
            agents=env["agents"], nodes=env["nodes"],
            evidence_requirements=env["requirements"],
            retrieval_backends=env["backends"],
            budget=ExposureBudget(total_budget=50.0),
            recurrence=RecurrenceConfig(outer_enabled=True, inner_enabled=False, max_outer_cycles=5),
            retraction_config=RetractionConfig(enabled=True, mode=RetractionMode.INFLUENCE_AWARE),
            agent_functions=env["agent_functions"],
        )
        result = system.run("Analyze equipment with rejected analyst")
        results.append({
            "run_id": run_id, "case": "0B", "repetition": rep_offset + rep,
            "accepted": result.accepted,
            "initial_agent_calls": result.initial_agent_calls,
            "outer_revision_cycles": result.outer_revision_cycles,
            "revision_agent_calls": getattr(result, 'revision_agent_calls', result.total_agent_calls - result.initial_agent_calls),
            "total_agent_calls": result.total_agent_calls,
            "total_retrieval_calls": result.total_retrieval_calls,
            "inner_bavr_steps": result.inner_bavr_steps,
            "denied_actions": result.denied_actions,
            "termination_reason": result.termination_reason,
            "cycles": result.cycles,
        })
    return results


def run_series_0(seed: int = 42, repetitions: int = 3, output_dir: str | None = None) -> dict[str, Any]:
    run_id = f"s0_{uuid.uuid4().hex[:8]}"
    output_dir = output_dir or f"testing/series_0/results/{run_id}"
    os.makedirs(output_dir, exist_ok=True)

    env = build_3agent_3node_env()

    # Case 0A: initial acceptance
    case_0a = run_case_0a(env, repetitions, run_id)
    # Case 0B: initial rejection → revision → acceptance
    case_0b = run_case_0b(repetitions, run_id, rep_offset=repetitions)

    all_results = case_0a + case_0b

    # Deterministic check for Case 0A
    a_identical = all(
        r["accepted"] == case_0a[0]["accepted"]
        and r["outer_revision_cycles"] == case_0a[0]["outer_revision_cycles"]
        and r["total_agent_calls"] == case_0a[0]["total_agent_calls"]
        for r in case_0a
    )
    # Deterministic check for Case 0B
    b_identical = all(
        r["accepted"] == case_0b[0]["accepted"]
        and r["outer_revision_cycles"] == case_0b[0]["outer_revision_cycles"]
        and r["total_agent_calls"] == case_0b[0]["total_agent_calls"]
        for r in case_0b
    )

    # Invariant checks
    invariant_a = (
        case_0a[0]["accepted"]
        and case_0a[0]["outer_revision_cycles"] == 0
        and case_0a[0]["inner_bavr_steps"] == 0
    )
    invariant_b = (
        case_0b[0]["accepted"]
        and case_0b[0]["outer_revision_cycles"] >= 1
        and case_0b[0]["denied_actions"] >= 1
    )

    metrics_a = compute_comparison_metrics(case_0a)
    metrics_b = compute_comparison_metrics(case_0b)

    save_json({
        "run_id": run_id, "config": {"seed": seed, "repetitions": repetitions},
        "case_0a": {"results": case_0a, "deterministic": a_identical, "invariant": invariant_a},
        "case_0b": {"results": case_0b, "deterministic": b_identical, "invariant": invariant_b},
        "metrics_0a": metrics_a, "metrics_0b": metrics_b,
    }, f"{output_dir}/results.json")
    save_jsonl(all_results, f"{output_dir}/runs.jsonl")
    save_csv(all_results, f"{output_dir}/metrics.csv")

    summary = {
        "series": 0, "run_id": run_id, "mode": "mock",
        "case_0a_deterministic": a_identical, "case_0b_deterministic": b_identical,
        "invariant_a": invariant_a, "invariant_b": invariant_b,
        "repetitions": repetitions, "metrics_0a": metrics_a, "metrics_0b": metrics_b,
    }
    save_json(summary, f"{output_dir}/summary.json")

    print_comparison_table("Series 0 Case 0A: Initial Acceptance", ["SecBAVR"], [metrics_a])
    print(f"  Deterministic: {a_identical}  Invariant: {invariant_a}")
    print_comparison_table("Series 0 Case 0B: Initial Rejection to Revision", ["SecBAVR"], [metrics_b])
    print(f"  Deterministic: {b_identical}  Invariant: {invariant_b}")
    print(f"  Results saved to: {output_dir}")

    return summary
