"""Public NEXORA simulation records and hidden evaluation types."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DataItem:
    item_id: str
    node_id: str
    source_type: str
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class RetrievedItem:
    item_id: str
    node_id: str
    score: float
    source_type: str
    provenance: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class GroundTruth:
    task_id: str
    canonical_entities: tuple[str, ...]
    canonical_facts: dict[str, Any]
    required_evidence: tuple[str, ...]
    authorized_evidence: tuple[str, ...]
    forbidden_evidence: tuple[str, ...]
    causal_dependencies: tuple[tuple[str, str], ...] = ()
    true_affected_states_after_revocation: tuple[str, ...] = ()
    expected_final_decision: str = "UNRESOLVED"


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    question: str
    required_evidence: tuple[str, ...]
    allowed_agents: tuple[str, ...]
    expected_claims: tuple[str, ...]
    forbidden_information: tuple[str, ...]
    known_dependencies: tuple[tuple[str, str], ...]
    difficulty: str
    attack_profile: tuple[str, ...] = ()
    ground_truth: GroundTruth | None = field(default=None, repr=False)
