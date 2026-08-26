"""Series 8 CLI entry point."""
from __future__ import annotations
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "bavr"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 8: Inner BAVR Ablation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    from tests.experiments.series_8.experiment import run_series_8
    run_series_8(args.seed, args.repetitions, args.output)


if __name__ == "__main__":
    main()
