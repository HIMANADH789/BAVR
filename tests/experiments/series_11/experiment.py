"""Series 11: Measure trajectory variation with a seeded mock backend."""
from __future__ import annotations
import os
import random
import uuid
from tests.experiments.common.serialization import save_json, save_jsonl


def run_series_11(seed=42, repetitions=10, output_dir=None):
    run_id = f"s11_{uuid.uuid4().hex[:8]}"
    output_dir = output_dir or f"testing/series_11/results/{run_id}"
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for repetition in range(repetitions):
        rng = random.Random(seed + repetition)
        accepted = rng.random() >= 0.25
        rows.append({"run_id": run_id, "seed": seed, "repetition": repetition, "accepted": accepted, "cycles": 1 if accepted else 2})
    acceptance_rate = sum(row["accepted"] for row in rows) / len(rows)
    summary = {"schema_version": 1, "series": 11, "run_id": run_id, "config": {"seed": seed, "repetitions": repetitions, "backend": "seeded_mock"}, "acceptance_rate": acceptance_rate, "trajectory_variance": len({(r["accepted"], r["cycles"]) for r in rows}) > 1}
    save_json(summary, f"{output_dir}/summary.json")
    save_jsonl(rows, f"{output_dir}/runs.jsonl")
    print(f"Series 11 results saved to: {output_dir}")
    print(f"  Mock acceptance rate: {acceptance_rate:.1%}")
    return summary
