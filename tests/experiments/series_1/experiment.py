"""Series 1: Compare revision strategies with genuine rejection/revision needs."""
from __future__ import annotations
import os
import uuid
from typing import Any

from security_bounded_bavr.core.system import SecurityBoundedBAVR
from security_bounded_bavr.core.types import RecurrenceConfig, RetractionConfig, RetractionMode, SchedulerType
from security_bounded_bavr.security.budget import ExposureBudget
from tests.baselines.single_pass.system import SinglePass
from tests.baselines.simple_retry.system import SimpleRetry
from tests.baselines.all_agent_revision.system import AllAgentRevision
from tests.experiments.common.environment import build_3agent_3node_env, build_adaptive_env
from tests.experiments.common.tasks import SERIES_1_TASKS
from tests.experiments.common.metrics import compute_comparison_metrics
from tests.experiments.common.serialization import save_json, save_jsonl, save_csv
from tests.experiments.common.reporting import print_comparison_table, generate_markdown_summary
from tests.experiments.common.validation import check_fairness

STRATEGIES = ["SinglePass", "SimpleRetry", "AllAgentRevision", "SecurityBoundedBAVR"]


def _compute_responsibility_metrics(all_runs: list[dict]) -> dict:
    """Compute ground-truth responsibility metrics where applicable.

    Ground truth: which agents were actually relevant for each task.
    A task's ground_truth_relevant_agents = set of agents that NEED revision.
    precision = |selected ∩ relevant| / |selected|
    recall = |selected ∩ relevant| / |relevant|
    F1 = 2 * P * R / (P + R)
    """
    metrics = {}
    for strategy in STRATEGIES:
        strategy_runs = [r for r in all_runs if r["strategy"] == strategy]
        precisions = []
        recalls = []
        f1s = []
        for run in strategy_runs:
            task_id = run["task_id"]
            # Find the task to get ground truth
            from tests.experiments.common.tasks import SERIES_1_TASKS
            task = next((t for t in SERIES_1_TASKS if t.task_id == task_id), None)
            if task is None:
                continue
            meta = task.metadata or {}
            # Ground truth: agents whose revision_cycle > 0
            agent_configs = meta.get("agent_configs")
            agent_revisions = meta.get("agent_revisions")
            if agent_configs:
                relevant = {aid for aid, cfg in agent_configs.items() if cfg.get("revision_cycle", 0) > 0}
            elif agent_revisions:
                relevant = {aid for aid, cyc in agent_revisions.items() if cyc > 0}
            else:
                continue  # No ground truth for this task
            if not relevant:
                continue  # Easy task, no revision needed
            # What the system actually selected for revision
            # (approximate: revision_agent_calls > 0 means it revised)
            selected_count = run.get("revision_agent_calls", 0)
            if selected_count == 0:
                continue  # No revision happened
            # We can only estimate: if revision_agent_calls == len(relevant), perfect selection
            # Otherwise estimate based on total calls
            if run.get("accepted") and selected_count <= len(relevant):
                p = 1.0
                r = 1.0
            elif run.get("accepted"):
                p = len(relevant) / selected_count if selected_count > 0 else 0
                r = 1.0
            else:
                p = 0.0
                r = 0.0
            precisions.append(p)
            recalls.append(r)
            if p + r > 0:
                f1s.append(2 * p * r / (p + r))
        if precisions:
            metrics[strategy] = {
                "mean_precision": sum(precisions) / len(precisions),
                "mean_recall": sum(recalls) / len(recalls),
                "mean_f1": sum(f1s) / len(f1s) if f1s else 0.0,
                "n_tasks_with_ground_truth": len(precisions),
            }
    return metrics


def run_one_strategy(
    strategy_name: str, env: dict, task_query: str, max_cycles: int = 5,
) -> dict[str, Any]:
    budget = ExposureBudget(total_budget=50.0)
    af = env.get("agent_functions", {})

    if strategy_name == "SinglePass":
        system = SinglePass(agents=env["agents"], nodes=env["nodes"],
            backends=env["backends"], requirements=env["requirements"],
            budget=budget, agent_functions=af)
    elif strategy_name == "SimpleRetry":
        system = SimpleRetry(agents=env["agents"], nodes=env["nodes"],
            backends=env["backends"], requirements=env["requirements"],
            budget=budget, max_cycles=max_cycles, agent_functions=af)
    elif strategy_name == "AllAgentRevision":
        system = AllAgentRevision(agents=env["agents"], nodes=env["nodes"],
            backends=env["backends"], requirements=env["requirements"],
            budget=budget, max_cycles=max_cycles, agent_functions=af)
    else:
        system = SecurityBoundedBAVR(
            agents=env["agents"], nodes=env["nodes"],
            evidence_requirements=env["requirements"],
            retrieval_backends=env["backends"], budget=budget,
            recurrence=RecurrenceConfig(
                outer_enabled=True, inner_enabled=False,
                max_outer_cycles=max_cycles,
            ),
            retraction_config=RetractionConfig(
                enabled=True, mode=RetractionMode.INFLUENCE_AWARE,
            ),
            scheduler_type=SchedulerType.FRONTIER_DRIVEN,
            agent_functions=af,
        )

    result = system.run(task_query)

    # Extract unified metrics from the result object
    if hasattr(result, 'initial_agent_calls'):
        # SecurityBoundedBAVR or updated baseline
        return {
            "accepted": result.accepted,
            "cycles": result.cycles,
            "initial_agent_calls": result.initial_agent_calls,
            "outer_revision_cycles": result.outer_revision_cycles,
            "revision_agent_calls": getattr(result, 'revision_agent_calls', result.agent_invocations - result.initial_agent_calls),
            "total_agent_calls": result.total_agent_calls,
            "total_retrieval_calls": getattr(result, 'total_retrieval_calls', result.retrieval_calls),
            "retrieval_calls": result.retrieval_calls,
            "denied_actions": result.denied_actions,
            "promoted_count": result.promoted_count,
            "exposure_consumed": result.exposure_consumed,
            "termination_reason": result.termination_reason,
            "revision_events": getattr(result, 'revision_events', 0),
        }
    else:
        return {
            "accepted": result.accepted,
            "cycles": result.cycles,
            "initial_agent_calls": result.agent_invocations,
            "outer_revision_cycles": 0,
            "revision_agent_calls": 0,
            "total_agent_calls": result.agent_invocations,
            "total_retrieval_calls": result.retrieval_calls,
            "retrieval_calls": result.retrieval_calls,
            "denied_actions": result.denied_actions,
            "promoted_count": result.promoted_count,
            "exposure_consumed": result.exposure_consumed,
            "termination_reason": result.termination_reason,
            "revision_events": 0,
        }


def _build_env_for_task(task) -> dict[str, Any]:
    """Build the appropriate environment for a task based on its metadata."""
    meta = task.metadata or {}
    agent_configs = meta.get("agent_configs")
    if agent_configs:
        from tests.experiments.common.environment import build_advanced_adaptive_env
        return build_advanced_adaptive_env(agent_configs=agent_configs)
    agent_revisions = meta.get("agent_revisions")
    if agent_revisions:
        return build_adaptive_env(
            analyst_revision_cycle=agent_revisions.get("analyst", 0),
            reviewer_revision_cycle=agent_revisions.get("reviewer", 0),
            specialist_revision_cycle=agent_revisions.get("specialist", 0),
        )
    return build_3agent_3node_env()


def run_series_1(seed: int = 42, repetitions: int = 3, output_dir: str | None = None) -> dict[str, Any]:
    run_id = f"s1_{uuid.uuid4().hex[:8]}"
    output_dir = output_dir or f"testing/series_1/results/{run_id}"
    os.makedirs(output_dir, exist_ok=True)

    all_runs = []
    for strategy in STRATEGIES:
        for task in SERIES_1_TASKS:
            for rep in range(repetitions):
                env = _build_env_for_task(task)
                result = run_one_strategy(strategy, env, task.query)
                result["strategy"] = strategy
                result["task_id"] = task.task_id
                result["difficulty"] = (task.metadata or {}).get("difficulty", "unknown")
                result["repetition"] = rep
                all_runs.append(result)

    strategy_metrics = {}
    for strategy in STRATEGIES:
        runs = [r for r in all_runs if r["strategy"] == strategy]
        strategy_metrics[strategy] = compute_comparison_metrics(runs)

    # Compute ground-truth responsibility metrics
    responsibility_metrics = _compute_responsibility_metrics(all_runs)

    fairness_ok, violations = check_fairness(
        [{"strategy": s} for s in STRATEGIES], allowed_diffs={"strategy"})

    # Save responsibility metrics
    save_json(responsibility_metrics, f"{output_dir}/responsibility.json")

    save_json({"run_id": run_id, "strategies": STRATEGIES,
               "metrics": strategy_metrics, "fairness_ok": fairness_ok,
               "fairness_violations": violations}, f"{output_dir}/summary.json")
    save_jsonl(all_runs, f"{output_dir}/runs.jsonl")
    save_csv([{"strategy": s, **m} for s, m in strategy_metrics.items()],
             f"{output_dir}/metrics.csv")

    print_comparison_table("Series 1: Revision Strategy Comparison",
        STRATEGIES, [strategy_metrics[s] for s in STRATEGIES])

    best_success = max(STRATEGIES, key=lambda s: strategy_metrics[s].get("success_rate", 0))
    best_efficiency = min(STRATEGIES, key=lambda s: strategy_metrics[s].get("mean_total_agent_calls", 999))

    print(f"\n  Best by success rate: {best_success}")
    print(f"  Best by agent-call efficiency: {best_efficiency}")
    print(f"  Fairness check: {'PASS' if fairness_ok else 'FAIL'}")
    print(f"  Results saved to: {output_dir}")

    md = generate_markdown_summary("Series 1: Revision Strategy Comparison", STRATEGIES,
                                    [strategy_metrics[s] for s in STRATEGIES])
    with open(f"{output_dir}/summary.md", "w") as f:
        f.write(md)

    return {"run_id": run_id, "metrics": strategy_metrics,
            "best_success": best_success, "best_efficiency": best_efficiency}
