"""Series 3 CLI entry point."""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 3: Evidence Frontier Scheduling")
    parser.add_argument("--mode", default="mock", choices=["mock", "env"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "env":
        print("ERROR: Series 3 is deterministic and supports mock mode only.")
        sys.exit(1)

    from tests.experiments.series_3.experiment import run_series_3

    summary = run_series_3(
        seed=args.seed,
        repetitions=args.repetitions,
        output_dir=args.output,
    )
    status = "SUPPORTED" if summary["frontier_driven_exact_on_capability_oracle"] else "NOT SUPPORTED"
    print(f"\n  Hypothesis status: {status}")


if __name__ == "__main__":
    main()
