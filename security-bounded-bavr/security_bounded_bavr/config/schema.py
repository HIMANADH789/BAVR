"""Configuration schema for security-bounded BAVR."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any

from security_bounded_bavr.agents import SecurityAgentConfig
from security_bounded_bavr.core.types import (
    CommunicationConfig,
    ControlFusionMode,
    InnerExecutionMode,
    RecurrenceConfig,
    RetractionConfig,
    RetractionMode,
    SchedulerType,
    TopologyType,
)
from security_bounded_bavr.evidence.types import EvidenceRequirement
from security_bounded_bavr.nodes.types import NodeConfig


@dataclass
class PolicyConfig:
    allowed_nodes: list[str] | None = None
    allowed_operations: list[str] | None = None
    denied_operations: list[str] = field(default_factory=list)


@dataclass
class BudgetConfig:
    total_budget: float = 100.0
    per_node_budget: dict[str, float] = field(default_factory=dict)


@dataclass
class EvidenceSBConfig:
    required_types: list[str] = field(default_factory=list)
    require_provenance: bool = True
    default_ttl: int | None = None


@dataclass
class OutputSBConfig:
    require_grounding: bool = True


# Backward compatibility aliases
EvidenceConfig = EvidenceSBConfig


@dataclass
class OrchestrationSBConfig:
    """Backward-compatible orchestration config."""
    max_cycles: int = 10
    require_grounding: bool = True


@dataclass
class SecurityBoundedConfig:
    agents: list[SecurityAgentConfig] = field(default_factory=list)
    nodes: list[NodeConfig] = field(default_factory=list)
    evidence_requirements: list[EvidenceRequirement] = field(default_factory=list)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    evidence: EvidenceSBConfig = field(default_factory=EvidenceSBConfig)
    output: OutputSBConfig = field(default_factory=OutputSBConfig)
    recurrence: RecurrenceConfig = field(default_factory=RecurrenceConfig)
    retraction: RetractionConfig = field(default_factory=RetractionConfig)
    communication: CommunicationConfig = field(default_factory=CommunicationConfig)
    scheduler: SchedulerType = SchedulerType.FRONTIER_DRIVEN
    control_fusion: ControlFusionMode = ControlFusionMode.SECURITY_ONLY
    orchestration: OrchestrationSBConfig | None = None  # backward compat
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        def _convert(obj: Any) -> Any:
            if isinstance(obj, dict):
                return {k: _convert(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [_convert(v) for v in obj]
            elif isinstance(obj, frozenset):
                return sorted(obj)
            elif hasattr(obj, 'value') and hasattr(obj, 'name'):
                return obj.name
            return obj
        return _convert(d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SecurityBoundedConfig:
        sub_configs = {
            "policy": PolicyConfig,
            "budget": BudgetConfig,
            "evidence": EvidenceSBConfig,
            "output": OutputSBConfig,
            "recurrence": RecurrenceConfig,
            "retraction": RetractionConfig,
            "communication": CommunicationConfig,
        }
        enum_fields = {
            "scheduler": SchedulerType,
            "control_fusion": ControlFusionMode,
        }
        kwargs = {}
        for k, v in d.items():
            if k == "agents":
                kwargs[k] = [SecurityAgentConfig(**item) for item in v]
            elif k == "nodes":
                kwargs[k] = [NodeConfig(**item) for item in v]
            elif k == "evidence_requirements":
                kwargs[k] = [EvidenceRequirement(**item) for item in v]
            elif k in sub_configs and isinstance(v, dict):
                # Handle nested enums in sub-configs
                sub_kw = {}
                for sk, sv in v.items():
                    if sk == "inner_execution_mode" and isinstance(sv, str):
                        sub_kw[sk] = InnerExecutionMode[sv]
                    elif sk == "mode" and k == "retraction" and isinstance(sv, str):
                        sub_kw[sk] = RetractionMode[sv]
                    elif sk == "topology" and isinstance(sv, str):
                        sub_kw[sk] = TopologyType[sv]
                    else:
                        sub_kw[sk] = sv
                kwargs[k] = sub_configs[k](**sub_kw)
            elif k in enum_fields and isinstance(v, str):
                kwargs[k] = enum_fields[k][v]
            else:
                kwargs[k] = v
        return cls(**kwargs)

    @classmethod
    def from_json(cls, s: str) -> SecurityBoundedConfig:
        return cls.from_dict(json.loads(s))
