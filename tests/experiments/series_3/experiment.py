"""Series 3: Measure evidence-frontier-driven revision selection."""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from typing import Any

from security_bounded_bavr.agents import SecurityAgentConfig
from security_bounded_bavr.core.types import SecurityDecision, SecurityDecisionType
from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.evidence.types import (
    EvidenceRecord,
    EvidenceRequirement,
    EvidenceStatus,
)
from security_bounded_bavr.influence import InfluenceGraph
from security_bounded_bavr.orchestration.schedulers import (
    AllAgentsSecurityScheduler,
    FrontierDrivenScheduler,
    SecurityFeedbackScheduler,
)
from tests.experiments.common.serialization import save_csv, save_json, save_jsonl


@dataclass(frozen=True)
class FrontierScenario:
    scenario_id: str
    description: str
    usable_evidence: tuple[tuple[str, str], ...]
    wrong_type_evidence: tuple[tuple[str, str], ...] = ()


AGENT_CONFIGS = {
    "analyst": SecurityAgentConfig(agent_id="analyst", node_id="sensor_data", role="analyst"),
    "sensor_backup": SecurityAgentConfig(agent_id="sensor_backup", node_id="sensor_data", role="backup"),
    "reviewer": SecurityAgentConfig(agent_id="reviewer", node_id="maintenance_logs", role="reviewer"),
    "reviewer_backup": SecurityAgentConfig(agent_id="reviewer_backup", node_id="maintenance_logs", role="backup"),
    "specialist": SecurityAgentConfig(agent_id="specialist", node_id="expert_knowledge", role="specialist"),
}
AGENT_IDS = tuple(AGENT_CONFIGS)

REQUIREMENTS = (
    EvidenceRequirement(
        requirement_id="sensor_evidence",
        evidence_types=frozenset({"sensor"}),
        source_constraints=frozenset({"sensor_data"}),
    ),
    EvidenceRequirement(
        requirement_id="log_evidence",
        evidence_types=frozenset({"log"}),
        source_constraints=frozenset({"maintenance_logs"}),
    ),
    EvidenceRequirement(
        requirement_id="expert_evidence",
        evidence_types=frozenset({"expert"}),
        source_constraints=frozenset({"expert_knowledge"}),
    ),
)

SCENARIOS = (
    FrontierScenario(
        "partial", "Sensor evidence is present; logs and expert evidence remain unresolved.",
        (("sensor_data", "sensor"),),
    ),
    FrontierScenario(
        "wrong_type", "A sensor record exists, but it has the wrong evidence type.",
        (("maintenance_logs", "log"), ("expert_knowledge", "expert")),
        (("sensor_data", "generic"),),
    ),
    FrontierScenario(
        "redundant", "Duplicate sensor evidence does not satisfy the unresolved log requirement.",
        (("sensor_data", "sensor"), ("sensor_data", "sensor")),
    ),
    FrontierScenario(
        "satisfied", "All requirements have usable supporting evidence.",
        (("sensor_data", "sensor"), ("maintenance_logs", "log"), ("expert_knowledge", "expert")),
    ),
)

STRATEGIES = ("AllAgents", "SecurityFeedback", "FrontierDriven")
SCHEDULERS = {
    "AllAgents": AllAgentsSecurityScheduler(),
    "SecurityFeedback": SecurityFeedbackScheduler(),
    "FrontierDriven": FrontierDrivenScheduler(),
}


def _build_frontier(scenario: FrontierScenario) -> tuple[EvidenceFrontier, EvidenceRegistry]:
    frontier = EvidenceFrontier(requirements=list(REQUIREMENTS))
    registry = EvidenceRegistry()
    records: list[EvidenceRecord] = []
    for index, (node_id, evidence_type) in enumerate(
        scenario.usable_evidence + scenario.wrong_type_evidence
    ):
        record = EvidenceRecord(
            evidence_id=f"{scenario.scenario_id}_{index}",
            node_id=node_id,
            source_id=f"source_{index}",
            evidence_type=evidence_type,
            provenance=f"{node_id};fixture={scenario.scenario_id}",
            status=EvidenceStatus.VERIFIED,
        )
        registry.add_candidate(record)
        registry.promote(record.evidence_id)
        records.append(record)
    frontier.update(records)
    return frontier, registry


def _capable_agents(frontier: EvidenceFrontier) -> set[str]:
    return {
        aid for aid, config in AGENT_CONFIGS.items()
        if any(
            not requirement.source_constraints
            or config.node_id in requirement.source_constraints
            for requirement in frontier.get_unresolved()
        )
    }


def _selection_metrics(selected: set[str], expected: set[str]) -> dict[str, float]:
    if not selected:
        precision = 1.0 if not expected else 0.0
    else:
        precision = len(selected & expected) / len(selected)
    recall = 1.0 if not expected and not selected else (
        len(selected & expected) / len(expected) if expected else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"selection_precision": precision, "selection_recall": recall, "selection_f1": f1}


def run_series_3(seed: int = 42, repetitions: int = 3, output_dir: str | None = None) -> dict[str, Any]:
    """Run deterministic frontier-selection scenarios and save machine-readable results."""
    run_id = f"s3_{uuid.uuid4().hex[:8]}"
    output_dir = output_dir or f"testing/series_3/results/{run_id}"
    os.makedirs(output_dir, exist_ok=True)

    all_runs: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        for repetition in range(repetitions):
            frontier, registry = _build_frontier(scenario)
            expected = _capable_agents(frontier)
            decisions = {
                aid: SecurityDecision(decision=SecurityDecisionType.REJECT)
                for aid in expected
            }
            for strategy in STRATEGIES:
                selected = set(SCHEDULERS[strategy].select_agents(
                    AGENT_IDS,
                    frontier,
                    registry,
                    InfluenceGraph(),
                    AGENT_CONFIGS,
                    security_decisions=decisions if strategy == "SecurityFeedback" else None,
                    cycle=0,
                ))
                metrics = _selection_metrics(selected, expected)
                all_runs.append({
                    "run_id": run_id,
                    "seed": seed,
                    "scenario_id": scenario.scenario_id,
                    "strategy": strategy,
                    "repetition": repetition,
                    "frontier_before": frontier.snapshot(),
                    "unresolved_count": frontier.unresolved_count(),
                    "frontier_satisfied": frontier.is_satisfied,
                    "expected_capable_agents": sorted(expected),
                    "selected_agents": sorted(selected),
                    **metrics,
                })

    strategy_metrics: dict[str, dict[str, Any]] = {}
    for strategy in STRATEGIES:
        rows = [row for row in all_runs if row["strategy"] == strategy]
        strategy_metrics[strategy] = {
            "scenarios": len(SCENARIOS),
            "runs": len(rows),
            "mean_unresolved_count": sum(r["unresolved_count"] for r in rows) / len(rows),
            "mean_selection_precision": sum(r["selection_precision"] for r in rows) / len(rows),
            "mean_selection_recall": sum(r["selection_recall"] for r in rows) / len(rows),
            "mean_selection_f1": sum(r["selection_f1"] for r in rows) / len(rows),
            "satisfied_frontier_selected_zero": all(
                not r["selected_agents"]
                for r in rows
                if r["frontier_satisfied"]
            ),
        }

    summary = {
        "schema_version": 1,
        "series": 3,
        "run_id": run_id,
        "config": {"seed": seed, "repetitions": repetitions, "scenarios": len(SCENARIOS)},
        "strategies": STRATEGIES,
        "metrics": strategy_metrics,
        "frontier_driven_exact_on_capability_oracle": all(
            row["selection_precision"] == 1.0
            and row["selection_recall"] == 1.0
            for row in all_runs
            if row["strategy"] == "FrontierDriven"
        ),
    }
    save_json(summary, f"{output_dir}/summary.json")
    save_jsonl(all_runs, f"{output_dir}/runs.jsonl")
    save_csv(all_runs, f"{output_dir}/metrics.csv")
    with open(f"{output_dir}/summary.md", "w", encoding="utf-8") as handle:
        handle.write("# Series 3: Evidence Frontier Scheduling\n\n")
        handle.write("| Strategy | Mean Precision | Mean Recall | Mean F1 | Satisfied Selects Zero |\n")
        handle.write("|----------|:---------------:|:-----------:|:-------:|:----------------------:|\n")
        for strategy in STRATEGIES:
            metrics = strategy_metrics[strategy]
            handle.write(
                f"| {strategy} | {metrics['mean_selection_precision']:.1%} | "
                f"{metrics['mean_selection_recall']:.1%} | {metrics['mean_selection_f1']:.1%} | "
                f"{metrics['satisfied_frontier_selected_zero']} |\n"
            )
    print(f"Series 3 results saved to: {output_dir}")
    for strategy in STRATEGIES:
        metrics = strategy_metrics[strategy]
        print(
            f"  {strategy}: precision={metrics['mean_selection_precision']:.1%}, "
            f"recall={metrics['mean_selection_recall']:.1%}, "
            f"F1={metrics['mean_selection_f1']:.1%}"
        )
    return summary
