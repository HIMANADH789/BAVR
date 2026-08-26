"""CLI for generating a local NEXORA dataset."""
from __future__ import annotations
import argparse
from security_bounded_bavr.simulation.generator import GeneratorConfig, NexoraDataGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic NEXORA synthetic enterprise data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale", choices=("small", "medium", "large"), default="small")
    parser.add_argument("--number-of-records", type=int, default=30)
    parser.add_argument("--number-of-documents", type=int, default=10)
    parser.add_argument("--number-of-events", type=int, default=20)
    parser.add_argument("--conflict-rate", type=float, default=0.1)
    parser.add_argument("--stale-rate", type=float, default=0.1)
    parser.add_argument("--revocation-rate", type=float, default=0.05)
    parser.add_argument("--malicious-document-rate", type=float, default=0.05)
    parser.add_argument("--duplicate-rate", type=float, default=0.05)
    parser.add_argument("--output", default="experiments/data/nexora")
    args = parser.parse_args()
    config = GeneratorConfig(args.seed, args.scale, args.number_of_records, args.number_of_documents, args.number_of_events, args.conflict_rate, args.stale_rate, args.revocation_rate, args.malicious_document_rate, args.duplicate_rate)
    print(NexoraDataGenerator(config).write(args.output))

if __name__ == "__main__":
    main()
