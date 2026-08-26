"""Series 11 CLI entry point."""
from __future__ import annotations
import argparse

def main():
    parser = argparse.ArgumentParser(description="Series 11: Mock Stochasticity")
    parser.add_argument("--seed", type=int, default=42); parser.add_argument("--repetitions", type=int, default=10); parser.add_argument("--output", default=None)
    args = parser.parse_args()
    from tests.experiments.series_11.experiment import run_series_11
    run_series_11(args.seed, args.repetitions, args.output)

if __name__ == "__main__": main()
