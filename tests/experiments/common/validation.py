"""Fairness and integrity checks."""
from __future__ import annotations
from typing import Any


def check_fairness(configs: list[dict[str, Any]], allowed_diffs: set[str]) -> tuple[bool, list[str]]:
    """Check that configurations differ only in allowed fields."""
    if len(configs) < 2:
        return True, []

    base = configs[0]
    violations = []
    for i, cfg in enumerate(configs[1:], 1):
        for key in set(list(base.keys()) + list(cfg.keys())):
            if key in allowed_diffs:
                continue
            if base.get(key) != cfg.get(key):
                violations.append(f"Config {i} differs in '{key}': {base.get(key)} vs {cfg.get(key)}")

    return len(violations) == 0, violations
