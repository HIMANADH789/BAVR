"""Series 0 CLI entry point."""
from __future__ import annotations
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    parser = argparse.ArgumentParser(description="Series 0: Deterministic Reference")
    parser.add_argument("--mode", default="mock", choices=["mock", "env"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "env":
        from dotenv import load_dotenv
        load_dotenv()
        if not os.environ.get("LLM_API_KEY"):
            print("ERROR: LLM_API_KEY not set. Cannot run in env mode.")
            sys.exit(1)

    from tests.experiments.series_0.experiment import run_series_0
    summary = run_series_0(seed=args.seed, repetitions=args.repetitions, output_dir=args.output)
    deterministic = (
        summary["case_0a_deterministic"]
        and summary["case_0b_deterministic"]
    )
    print(f"\n  Hypothesis status: {'SUPPORTED' if deterministic else 'NOT SUPPORTED'}")


if __name__ == "__main__":
    main()
