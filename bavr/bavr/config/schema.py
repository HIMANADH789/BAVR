"""Configuration objects for the BAVR research library.

Every scientific hyperparameter has one explicit source of truth.
All configs are serializable, validatable, and inspectable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Literal


def _asdict_recursive(obj: Any) -> Any:
    """Recursively convert dataclass to dict."""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _asdict_recursive(v) for k, v in asdict(obj).items()}
    return obj


@dataclass
class PropagationConfig:
    """Configuration for state propagation."""
    hidden_dim: int = 16
    num_heads: int = 1
    attention_dim: int | None = None
    dropout: float = 0.0
    gru_bias: bool = True


@dataclass
class ProtocolConfig:
    """Configuration for deterministic protocol."""
    threshold: float = 5.0
    num_units: int = 4
    supports_differentiable: bool = True
    supports_gradient_attribution: bool = True
    supports_counterfactual: bool = True


@dataclass
class DiscrepancyConfig:
    """Configuration for discrepancy encoder."""
    discrepancy_dim: int = 4
    hidden_dim: int = 32
    embedding_dim: int = 16


@dataclass
class AttributionConfig:
    """Configuration for responsibility attribution."""
    method: Literal["gradient", "counterfactual", "hybrid", "uniform"] = "gradient"
    epsilon: float = 1e-8
    temperature: float = 1.0
    counterfactual_intervention: Literal["zero", "mean", "mask"] = "zero"
    hybrid_lambda: float = 0.5
    weights: list[float] | None = None


@dataclass
class CorrectionConfig:
    """Configuration for correction pipeline."""
    d_delta: int = 16
    hidden_dim: int = 16
    transport_steps: int = 3
    alpha: float = 0.5
    beta: float = 0.5
    gamma: float = 1.0
    correction_gate_type: str = "sigmoid"


@dataclass
class StoppingConfig:
    """Configuration for stopping controller."""
    max_steps: int = 10
    residual_tolerance: float = 1e-6
    state_tolerance: float = 1e-6
    patience: int | None = None


@dataclass
class NumericalConfig:
    """Configuration for numerical safety."""
    epsilon: float = 1e-8
    dtype: str = "float32"
    nan_policy: Literal["raise", "warn"] = "raise"
    inf_policy: Literal["raise", "warn"] = "raise"
    gradient_clip_norm: float | None = None


@dataclass
class LossWeights:
    """Weights for the composite BAVR loss."""
    violation: float = 1.0
    progress: float = 0.0
    efficiency: float = 0.0
    stability: float = 0.0
    diversity: float = 0.0
    progress_margin: float = 0.01


@dataclass
class TrainingConfig:
    """Configuration for BAVR training."""
    outer_steps: int = 100
    truncated_bptt: int | None = None
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    gradient_clip_norm: float | None = 1.0
    seed: int = 42
    loss_weights: LossWeights = field(default_factory=LossWeights)
    device: str = "cpu"
    log_interval: int = 10
    checkpoint_interval: int | None = None


@dataclass
class BAVRConfig:
    """Complete BAVR configuration."""
    propagation: PropagationConfig = field(default_factory=PropagationConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    discrepancy: DiscrepancyConfig = field(default_factory=DiscrepancyConfig)
    attribution: AttributionConfig = field(default_factory=AttributionConfig)
    correction: CorrectionConfig = field(default_factory=CorrectionConfig)
    stopping: StoppingConfig = field(default_factory=StoppingConfig)
    numerical: NumericalConfig = field(default_factory=NumericalConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return _asdict_recursive(self)

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BAVRConfig:
        """Deserialize from dictionary."""
        # Build nested configs by recursing into known sub-config classes
        sub_configs = {
            "propagation": PropagationConfig,
            "protocol": ProtocolConfig,
            "discrepancy": DiscrepancyConfig,
            "attribution": AttributionConfig,
            "correction": CorrectionConfig,
            "stopping": StoppingConfig,
            "numerical": NumericalConfig,
            "training": TrainingConfig,
        }
        sub_config_inner = {
            "loss_weights": LossWeights,
        }

        kwargs = {}
        for k, v in d.items():
            if k in sub_configs and isinstance(v, dict):
                sub_cls = sub_configs[k]
                inner = {}
                for sk, sv in v.items():
                    if sk in sub_config_inner and isinstance(sv, dict):
                        inner[sk] = sub_config_inner[sk](**sv)
                    else:
                        inner[sk] = sv
                kwargs[k] = sub_cls(**inner)
            else:
                kwargs[k] = v

        return cls(**kwargs)

    @classmethod
    def from_json(cls, s: str) -> BAVRConfig:
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(s))
