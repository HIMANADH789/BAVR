"""Series 8: Compare outer recurrence with optional inner BAVR execution."""
from __future__ import annotations

import os
import uuid
from typing import Any

import torch
from bavr import BAVR, Discrepancy, ProtocolResult
from bavr.attribution import GradientResponsibilityAttributor
from bavr.control import MaxStepStoppingController
from bavr.correction import BidirectionalCorrectionTransport, GatedStateCorrector, WeightedCorrectionInjector
from bavr.discrepancy import MLPDiscrepancyEncoder
from bavr.propagation import AttentionStatePropagator
from bavr.protocol import DeterministicProtocol, DifferentiableProtocolMixin
from security_bounded_bavr.core.system import SecurityBoundedBAVR
from security_bounded_bavr.core.types import RecurrenceConfig
from security_bounded_bavr.security.budget import ExposureBudget
from tests.experiments.common.environment import build_3agent_3node_env
from tests.experiments.common.serialization import save_csv, save_json, save_jsonl


class AcceptProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
    def evaluate(self, provisional_hidden: torch.Tensor) -> ProtocolResult:
        return ProtocolResult(accepted=True, discrepancy=Discrepancy(values=torch.zeros(1)))

    def differentiable_objective(self, provisional_hidden: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), dtype=provisional_hidden.dtype)


def _engine() -> BAVR:
    protocol = AcceptProtocol()
    return BAVR(
        propagator=AttentionStatePropagator(8, num_heads=2),
        protocol=protocol,
        discrepancy_encoder=MLPDiscrepancyEncoder(1, 8, 8),
        attributor=GradientResponsibilityAttributor(protocol),
        injector=WeightedCorrectionInjector(8, 8),
        transporter=BidirectionalCorrectionTransport(8, num_steps=1),
        corrector=GatedStateCorrector(8, 8),
        stopping_controller=MaxStepStoppingController(max_steps=2),
    )


def run_series_8(seed: int = 42, repetitions: int = 3, output_dir: str | None = None) -> dict[str, Any]:
    run_id = f"s8_{uuid.uuid4().hex[:8]}"
    output_dir = output_dir or f"testing/series_8/results/{run_id}"
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for inner_enabled in (False, True):
        for repetition in range(repetitions):
            env = build_3agent_3node_env()
            def encoder(agent_results):
                return torch.zeros((len(agent_results), 8))
            system = SecurityBoundedBAVR(
                agents=env["agents"], nodes=env["nodes"],
                evidence_requirements=env["requirements"], retrieval_backends=env["backends"],
                budget=ExposureBudget(total_budget=50),
                recurrence=RecurrenceConfig(
                    max_outer_cycles=2, inner_enabled=inner_enabled, max_inner_steps=2,
                ),
                agent_functions=env["agent_functions"],
                bavr_engine=_engine() if inner_enabled else None,
                state_encoder=encoder if inner_enabled else None,
            )
            result = system.run("outer inner ablation")
            rows.append({
                "run_id": run_id, "seed": seed, "repetition": repetition,
                "inner_enabled": inner_enabled, "accepted": result.accepted,
                "outer_cycles": result.cycles, "inner_steps": result.inner_bavr_steps,
                "inner_invocations": result.inner_bavr_invocations,
            })
    summary = {
        "schema_version": 1, "series": 8, "run_id": run_id,
        "config": {"seed": seed, "repetitions": repetitions},
        "outer_only_inner_steps_zero": all(
            r["inner_steps"] == 0 for r in rows if not r["inner_enabled"]
        ),
        "inner_enabled_executes": all(r["inner_steps"] > 0 for r in rows if r["inner_enabled"]),
    }
    save_json(summary, f"{output_dir}/summary.json")
    save_jsonl(rows, f"{output_dir}/runs.jsonl")
    save_csv(rows, f"{output_dir}/metrics.csv")
    print(f"Series 8 results saved to: {output_dir}")
    print(f"  Hypothesis status: {'SUPPORTED' if all(summary.values()) else 'NOT SUPPORTED'}")
    return summary
