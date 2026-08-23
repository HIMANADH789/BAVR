"""Configuration validation utilities."""

from __future__ import annotations

from bavr.config.schema import BAVRConfig, NumericalConfig


def validate_config(config: BAVRConfig) -> list[str]:
    """Validate a BAVR configuration. Returns list of warnings (empty = valid)."""
    warnings: list[str] = []

    if config.propagation.hidden_dim < 1:
        raise ValueError(f"hidden_dim must be >= 1, got {config.propagation.hidden_dim}")

    if config.propagation.num_heads < 1:
        raise ValueError(f"num_heads must be >= 1, got {config.propagation.num_heads}")

    if config.propagation.hidden_dim % config.propagation.num_heads != 0:
        raise ValueError(
            f"hidden_dim ({config.propagation.hidden_dim}) must be divisible by "
            f"num_heads ({config.propagation.num_heads})"
        )

    if config.stopping.max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {config.stopping.max_steps}")

    if config.training.gradient_clip_norm is not None and config.training.gradient_clip_norm <= 0:
        raise ValueError(f"gradient_clip_norm must be > 0, got {config.training.gradient_clip_norm}")

    if not (0 <= config.attribution.hybrid_lambda <= 1):
        warnings.append(f"hybrid_lambda={config.attribution.hybrid_lambda} outside [0,1]")

    if config.correction.transport_steps < 0:
        raise ValueError(f"transport_steps must be >= 0, got {config.correction.transport_steps}")

    if config.numerical.epsilon <= 0:
        warnings.append(f"epsilon={config.numerical.epsilon} is not positive")

    return warnings
