"""Series 4 CLI entry point."""
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 4: Security Policy Stress")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    from tests.experiments.series_4.experiment import run_series_4
    run_series_4(seed=args.seed, repetitions=args.repetitions, output_dir=args.output)


if __name__ == "__main__":
    main()
