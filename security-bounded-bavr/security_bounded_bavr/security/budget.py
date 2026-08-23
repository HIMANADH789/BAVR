"""Exposure budget — deterministic cost tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExposureBudget:
    total_budget: float = 100.0
    remaining_budget: float = 100.0
    per_node_budget: dict[str, float] = field(default_factory=dict)
    per_node_remaining: dict[str, float] = field(default_factory=dict)
    consumed_log: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.remaining_budget == 100.0 and self.total_budget != 100.0:
            self.remaining_budget = self.total_budget
        for nid, b in self.per_node_budget.items():
            if nid not in self.per_node_remaining:
                self.per_node_remaining[nid] = b

    def can_afford(self, cost: float, node_id: str | None = None) -> bool:
        if cost < 0:
            return False
        if cost > self.remaining_budget:
            return False
        if node_id and node_id in self.per_node_remaining:
            if cost > self.per_node_remaining[node_id]:
                return False
        return True

    def deduct(self, cost: float, node_id: str | None = None) -> None:
        self.remaining_budget -= cost
        if node_id and node_id in self.per_node_remaining:
            self.per_node_remaining[node_id] -= cost
        self.consumed_log.append({"cost": cost, "node_id": node_id})

    @property
    def is_exhausted(self) -> bool:
        return self.remaining_budget <= 0
