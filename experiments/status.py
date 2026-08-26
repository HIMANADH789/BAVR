"""Status script to monitor a running experiment."""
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
    parser = argparse.ArgumentParser(description="Show experiment run status")
    parser.add_argument("--run-id", required=True, help="Run ID to check")
    args = parser.parse_args()

    run_dir = Path("runs") / args.run_id
    status_file = run_dir / "status.json"
    summary_file = run_dir / "summary.json"
    checkpoint_file = run_dir / "checkpoint.json"
    config_file = run_dir / "config.json"

    if not status_file.exists():
        print(f"Run {args.run_id} not found at {run_dir}")
        return

    with open(status_file) as f:
        status = json.load(f)

    print(f"\n{'='*60}")
    print(f"RUN STATUS — {args.run_id}")
    print(f"{'='*60}")
    print(f"  Status:        {status.get('status', 'unknown')}")
    print(f"  Experiment:    {status.get('experiment', 'unknown')}")
    print(f"  Mode:          {status.get('mode', 'unknown')}")
    print(f"  Progress:      {status.get('tasks_completed', 0)}/{status.get('tasks_total', '?')}")
    print(f"  Current Task:  {status.get('current_task', '-')}")
    print(f"  Current Base:  {status.get('current_baseline', '-')}")
    print(f"  Provider Calls: {status.get('provider_calls', 0)}")
    if status.get("total_duration_seconds"):
        print(f"  Duration:      {status['total_duration_seconds']:.1f}s")
    print(f"  Last Update:   {status.get('last_update', '-')}")

    if checkpoint_file.exists():
        with open(checkpoint_file) as f:
            cp = json.load(f)
        print(f"  Checkpoint:    {cp.get('total_completed', 0)} pairs completed")

    if summary_file.exists():
        with open(summary_file) as f:
            sm = json.load(f)
        print(f"\n  SUMMARY:")
        print(f"    Accepted:    {sm.get('accepted', 0)}/{sm.get('total_pairs', 0)}")
        print(f"    Avg Duration: {sm.get('avg_duration', 0):.2f}s")
        print(f"    Total Time:  {sm.get('total_duration', 0):.1f}s")

    print(f"\n  Log files:")
    for fname in ["stdout.log", "stderr.log", "events.jsonl", "metrics.jsonl", "results.jsonl"]:
        fpath = run_dir / fname
        if fpath.exists():
            size = fpath.stat().st_size
            print(f"    {fname}: {size} bytes")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
