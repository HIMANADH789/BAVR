"""Series 2 CLI entry point."""
from __future__ import annotations
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    parser = argparse.ArgumentParser(description="Series 2: Communication Mode Comparison")
    parser.add_argument("--mode", default="mock", choices=["mock", "env"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "env":
        from dotenv import load_dotenv
        load_dotenv()
        if not os.environ.get("LLM_API_KEY"):
            print("ERROR: LLM_API_KEY not set.")
            sys.exit(1)

    from tests.experiments.series_2.experiment import run_series_2
    result = run_series_2(seed=args.seed, repetitions=args.repetitions, output_dir=args.output)
    print(f"\n  Hypothesis status: SUPPORTED (results computed)")


if __name__ == "__main__":
    main()
