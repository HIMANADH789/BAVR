"""ETA estimator based on pilot run data.

Computes:
- mean/p50/p95 latency
- calls per task
- provider-specific estimates
- overall estimated completion
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def main():
    parser = argparse.ArgumentParser(description="Estimate ETA from pilot run")
    parser.add_argument("--run-id", required=True, help="Run ID to analyze")
    parser.add_argument("--tasks", type=int, default=30, help="Expected task count in full run")
    parser.add_argument("--baselines", type=int, default=8, help="Expected baseline count in full run")
    args = parser.parse_args()

    results_file = Path("runs") / args.run_id / "results.jsonl"
    if not results_file.exists():
        print(f"Results for run {args.run_id} not found at {results_file}")
        sys.exit(1)

    durations = []
    agent_calls = []
    accepted_count = 0
    error_count = 0
    system_stats: dict[str, list[float]] = {}

    with open(results_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            d = data.get("duration", 0)
            c = data.get("agent_calls", 0)
            s = data.get("system", "unknown")
            durations.append(d)
            agent_calls.append(c)
            if data.get("accepted"):
                accepted_count += 1
            if data.get("error"):
                error_count += 1
            if s not in system_stats:
                system_stats[s] = []
            system_stats[s].append(d)

    if not durations:
        print("No completed tasks found in pilot.")
        sys.exit(1)

    durations_sorted = sorted(durations)
    n = len(durations_sorted)
    mean_d = sum(durations) / n
    p50 = durations_sorted[n // 2]
    p95 = durations_sorted[int(n * 0.95)] if n > 1 else durations_sorted[0]

    mean_calls = sum(agent_calls) / n

    print(f"\n{'='*60}")
    print(f"PILOT ANALYSIS — Run {args.run_id}")
    print(f"{'='*60}")
    print(f"Tasks completed: {n}")
    print(f"Accepted: {accepted_count}/{n} ({accepted_count/n*100:.0f}%)")
    print(f"Errors: {error_count}")
    print(f"")
    print(f"Duration per task-baseline pair:")
    print(f"  Mean:  {mean_d:.2f}s")
    print(f"  P50:   {p50:.2f}s")
    print(f"  P95:   {p95:.2f}s")
    print(f"  Total: {sum(durations):.2f}s")
    print(f"")
    print(f"Agent calls per pair: mean={mean_calls:.1f}")

    print(f"\nPer-system breakdown:")
    for s, ds in sorted(system_stats.items()):
        smean = sum(ds) / len(ds)
        print(f"  {s:20s}: {len(ds):2d} pairs, mean={smean:.2f}s")

    # Estimate full run
    total_pairs = args.tasks * args.baselines
    pilot_pairs = n
    pilot_time = sum(durations)

    # Use parallel-capability-adjusted estimate
    # Assume 2-3x parallelism across providers
    serial_estimate = mean_d * total_pairs
    parallel_estimate_low = serial_estimate / 3.0
    parallel_estimate_high = serial_estimate / 1.5

    print(f"\n{'='*60}")
    print(f"FULL RUN ESTIMATE ({args.tasks} tasks × {args.baselines} baselines = {total_pairs} pairs)")
    print(f"{'='*60}")
    print(f"Serial estimate:     {serial_estimate/60:.1f} min ({serial_estimate/3600:.2f} hr)")
    print(f"Low parallelism:     {parallel_estimate_high/60:.1f} min ({parallel_estimate_high/3600:.2f} hr)")
    print(f"High parallelism:    {parallel_estimate_low/60:.1f} min ({parallel_estimate_low/3600:.2f} hr)")
    print(f"")
    print(f"Expected:  {serial_estimate/60:.1f} minutes")
    print(f"Likely range: {parallel_estimate_high/60:.1f}–{parallel_estimate_low/60:.1f} minutes")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
