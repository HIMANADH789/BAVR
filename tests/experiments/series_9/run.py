"""Series 9 CLI entry point."""
from __future__ import annotations
import argparse

def main() -> None:
    parser = argparse.ArgumentParser(description="Series 9: Control Fusion")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    from tests.experiments.series_9.experiment import run_series_9
    run_series_9(args.seed, args.repetitions, args.output)

if __name__ == "__main__":
    main()
