"""Series 7 CLI entry point."""
from __future__ import annotations
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 7: Influence Retraction")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    from tests.experiments.series_7.experiment import run_series_7
    run_series_7(args.seed, args.repetitions, args.output)


if __name__ == "__main__":
    main()
