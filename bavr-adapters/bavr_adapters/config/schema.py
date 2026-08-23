"""Configuration objects for bavr-adapters."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any


def _asdict_recursive(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _asdict_recursive(v) for k, v in asdict(obj).items()}
    return obj


@dataclass
class EncodingConfig:
    """Configuration for state encoding."""
    default_step: int = 0
    wrap_encoded: bool = False
    validate_nan: bool = False


@dataclass
class DecodingConfig:
    """Configuration for state decoding."""
    clone: bool = False


@dataclass
class RunnerConfig:
    """Configuration for the adapter runner."""
    max_steps: int = 10


@dataclass
class AdapterConfig:
    """Complete adapter configuration."""
    encoding: EncodingConfig = field(default_factory=EncodingConfig)
    decoding: DecodingConfig = field(default_factory=DecodingConfig)
    runner: RunnerConfig = field(default_factory=RunnerConfig)

    def to_dict(self) -> dict[str, Any]:
        return _asdict_recursive(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AdapterConfig:
        sub = {
            "encoding": EncodingConfig,
            "decoding": DecodingConfig,
            "runner": RunnerConfig,
        }
        kwargs = {}
        for k, v in d.items():
            if k in sub and isinstance(v, dict):
                kwargs[k] = sub[k](**v)
            else:
                kwargs[k] = v
        return cls(**kwargs)

    @classmethod
    def from_json(cls, s: str) -> AdapterConfig:
        return cls.from_dict(json.loads(s))
