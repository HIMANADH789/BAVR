"""BAVREvaluator — bridges agent results to BAVR evaluation.

This module owns the integration boundary:
    agent results
      → tensor conversion
      → bavr-core
      → evaluation feedback

The evaluator converts agent results to a tensor representation,
then runs BAVR directly. It does NOT rely on bavr-adapters for encoding
because agent results are not raw tensors — they are structured agent outputs.

The adapter is used for decoding if provided.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import torch

from bavr.core.engine import BAVR
from bavr.core.types import BAVRState, Discrepancy, ProtocolResult, StepResult


@dataclass
class BAVRAgentEvaluation:
    """Result of evaluating agent state through BAVR."""
    accepted: bool
    feedback: Any
    bavr_result: Any
    metadata: dict[str, Any] = field(default_factory=dict)


def _default_state_converter(
    agent_results: Mapping[str, Any],
    num_units: int = 4,
    hidden_dim: int = 16,
) -> torch.Tensor:
    """Convert agent results to a [N, d] tensor.

    Default: deterministic embedding based on agent_id hash.
    Produces a stable, deterministic tensor for testing.
    """
    agents = list(agent_results.keys())
    N = max(len(agents), num_units)
    result = torch.zeros(N, hidden_dim)
    for i, agent_id in enumerate(agents):
        h = hashlib.sha256(agent_id.encode()).digest()
        # Use hash bytes to seed the tensor values
        for j in range(hidden_dim):
            result[i, j] = float(h[j % len(h)]) / 255.0
    return result


class BAVREvaluator:
    """Evaluates the joint agent state through BAVR.

    The evaluator converts agent results to a tensor, then runs
    a single BAVR recurrence step.

    Args:
        engine:            The BAVR engine.
        state_converter:   Callable(agent_results) -> torch.Tensor [N, d].
                           Defaults to deterministic hash-based embedding.
        num_units:         Number of BAVR units (N).
        hidden_dim:        Hidden dimension (d).
    """

    def __init__(
        self,
        engine: BAVR,
        state_converter: Callable[[Mapping[str, Any]], torch.Tensor] | None = None,
        num_units: int = 4,
        hidden_dim: int = 16,
    ) -> None:
        self._engine = engine
        self._state_converter = state_converter or (
            lambda results: _default_state_converter(results, num_units, hidden_dim)
        )
        self._num_units = num_units
        self._hidden_dim = hidden_dim

    def evaluate(
        self,
        agent_results: Mapping[str, Any],
        context: Any = None,
    ) -> BAVRAgentEvaluation:
        """Evaluate the joint agent state through BAVR.

        Args:
            agent_results: Mapping from agent_id to AgentResult.
            context:       Optional context (unused in default impl).

        Returns:
            A BAVRAgentEvaluation with accepted, feedback, and bavr_result.
        """
        # Convert agent results to tensor
        hidden = self._state_converter(agent_results)

        # Create BAVR state
        bavr_state = BAVRState(hidden=hidden, step=0)

        # Run one BAVR step
        step_result: StepResult = self._engine.step(bavr_state)

        return BAVRAgentEvaluation(
            accepted=step_result.accepted,
            feedback=step_result.protocol_result,
            bavr_result=step_result,
            metadata={},
        )
