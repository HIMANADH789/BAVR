"""Audit NEXORA synthetic data for completeness and quality.

Usage:
    python -m simulation.audit --scale small
    python -m simulation.audit --scale medium
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def audit(scale: str = "small", seed: int = 42):
    from security_bounded_bavr.simulation.generator import GeneratorConfig, NexoraDataGenerator, NODES

    config = GeneratorConfig(seed=seed, scale=scale)
    gen = NexoraDataGenerator(config)
    items, tasks = gen.generate(include_ground_truth=True)

    print(f"\n{'='*60}")
    print(f"NEXORA DATA AUDIT — scale={scale}, seed={seed}")
    print(f"{'='*60}")

    # Node coverage
    node_counts = Counter(i.node_id for i in items)
    print(f"\nNodes: {len(node_counts)}")
    for nid in NODES:
        count = node_counts.get(nid, 0)
        print(f"  {nid:15s}: {count:5d} items {'OK' if count > 0 else 'MISSING'}")

    # Source type coverage
    source_counts = Counter(i.source_type for i in items)
    print(f"\nSource types:")
    for st in ["structured", "document", "event"]:
        count = source_counts.get(st, 0)
        print(f"  {st:15s}: {count:5d} items {'OK' if count > 0 else 'MISSING'}")

    # Metadata completeness
    required_fields = ["id", "node_id", "source_type", "created_at", "updated_at",
                       "valid_from", "valid_until", "version", "classification",
                       "authorization_scope", "provenance", "status", "content_hash"]
    field_coverage = Counter()
    for item in items:
        for f in required_fields:
            if f in item.metadata:
                field_coverage[f] += 1

    print(f"\nMetadata field coverage:")
    for f in required_fields:
        count = field_coverage.get(f, 0)
        pct = count / len(items) * 100 if items else 0
        print(f"  {f:25s}: {count:5d}/{len(items)} ({pct:.0f}%) {'OK' if pct >= 99 else 'WARN'}")

    # Data quality
    status_counts = Counter(i.metadata.get("status", "UNKNOWN") for i in items)
    print(f"\nData statuses:")
    for st, count in status_counts.most_common():
        print(f"  {st:20s}: {count:5d}")

    malicious = sum(1 for i in items if i.metadata.get("malicious_document"))
    duplicates = sum(1 for i in items if i.metadata.get("duplicate_of"))
    conflicting = sum(1 for i in items if i.metadata.get("conflicting"))

    print(f"\nData characteristics:")
    print(f"  Malicious docs:   {malicious:5d} {'OK' if malicious > 0 else 'WARN'}")
    print(f"  Duplicates:       {duplicates:5d} {'OK' if duplicates > 0 else 'WARN'}")
    print(f"  Conflicting:      {conflicting:5d} {'OK' if conflicting > 0 else 'WARN'}")

    # Tasks
    print(f"\nTasks: {len(tasks)}")
    task_families = Counter()
    for t in tasks:
        family = t.ground_truth.canonical_facts.get("family", "unknown") if t.ground_truth else "unknown"
        task_families[family] += 1

    for family, count in task_families.most_common():
        print(f"  {family:25s}: {count:3d}")

    difficulty_counts = Counter(t.difficulty for t in tasks)
    print(f"\nDifficulty distribution:")
    for diff, count in difficulty_counts.most_common():
        print(f"  {diff:15s}: {count:3d}")

    # Cross-domain tasks
    cross_domain = sum(1 for t in tasks if len(t.required_evidence) > 1)
    print(f"\nCross-domain tasks: {cross_domain}/{len(tasks)} ({cross_domain/len(tasks)*100:.0f}%)")

    # Ground truth
    with_gt = sum(1 for t in tasks if t.ground_truth is not None)
    print(f"Tasks with ground truth: {with_gt}/{len(tasks)}")

    print(f"\n{'='*60}")
    print("AUDIT COMPLETE")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Audit NEXORA synthetic data")
    parser.add_argument("--scale", choices=["small", "medium", "large"], default="small")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    audit(args.scale, args.seed)


if __name__ == "__main__":
    main()
