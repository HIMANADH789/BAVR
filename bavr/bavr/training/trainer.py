"""BAVR Trainer — minimal reusable training loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn

from bavr.config.schema import TrainingConfig
from bavr.core.types import BAVRState, Trajectory
from bavr.training.unroll import BAVRUnroller
from bavr.training.objectives import CompositeLoss, LossOutput
from bavr.training.checkpoint import save_checkpoint


@dataclass
class TrainStepResult:
    """Result of a single training step."""
    step: int
    loss: LossOutput
    gradient_norm: float | None = None
    acceptance_rate: float = 0.0
    mean_residual: float = 0.0


class BAVRTrainer:
    """Trains a BAVR engine end-to-end.

    Args:
        engine:         The BAVR engine (nn.Module).
        config:         Training configuration.
        initial_state_fn: Callable that produces BAVRState for each step.
        loss_fn:        Optional composite loss. Defaults to BAVRLoss.
    """

    def __init__(
        self,
        engine: nn.Module,
        config: TrainingConfig | None = None,
        initial_state_fn: Callable[[], BAVRState] | None = None,
        loss_fn: CompositeLoss | None = None,
    ) -> None:
        self.engine = engine
        self.config = config or TrainingConfig()
        self.initial_state_fn = initial_state_fn
        self.loss_fn = loss_fn or CompositeLoss(self.config.loss_weights)

        self.optimizer = torch.optim.Adam(
            engine.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        self.unroller = BAVRUnroller(
            engine=engine,
            max_steps=self.config.outer_steps,
            truncate_after=self.config.truncated_bptt,
        )

        self.global_step = 0
        self.history: list[TrainStepResult] = []

    def train_step(self, initial_state: BAVRState | None = None) -> TrainStepResult:
        """Execute one training step.

        Args:
            initial_state: Optional initial state. Uses initial_state_fn if None.

        Returns:
            TrainStepResult with loss and diagnostics.
        """
        self.engine.train()

        if initial_state is None and self.initial_state_fn is not None:
            initial_state = self.initial_state_fn()
        elif initial_state is None:
            raise ValueError("No initial_state provided and no initial_state_fn configured")

        # Unroll
        trajectory: Trajectory = self.unroller.unroll(initial_state, return_trajectory=True)

        # Extract protocol differentiable objective if available
        protocol_fn = None
        if hasattr(self.engine, 'protocol') and hasattr(self.engine.protocol, 'differentiable_objective'):
            protocol_fn = self.engine.protocol.differentiable_objective

        # Compute loss
        loss_output = self.loss_fn.compute(trajectory, protocol_fn=protocol_fn)

        # Backward
        self.optimizer.zero_grad()
        loss_output.total.backward()

        # Gradient clipping
        grad_norm = None
        if self.config.gradient_clip_norm is not None:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.engine.parameters(), self.config.gradient_clip_norm
            ).item()

        self.optimizer.step()
        self.global_step += 1

        # Diagnostics
        accepted_count = sum(trajectory.accepted_flags)
        total_steps = len(trajectory.accepted_flags)
        acceptance_rate = accepted_count / max(total_steps, 1)

        mean_residual = 0.0
        if trajectory.discrepancies:
            residuals = [d.values.sum().item() for d in trajectory.discrepancies]
            mean_residual = sum(residuals) / len(residuals)

        result = TrainStepResult(
            step=self.global_step,
            loss=loss_output,
            gradient_norm=grad_norm,
            acceptance_rate=acceptance_rate,
            mean_residual=mean_residual,
        )
        self.history.append(result)
        return result

    def train(
        self,
        num_steps: int | None = None,
        callback: Callable[[TrainStepResult], None] | None = None,
    ) -> list[TrainStepResult]:
        """Run multiple training steps.

        Args:
            num_steps:   Number of steps. Uses config if None.
            callback:    Optional callback after each step.

        Returns:
            List of TrainStepResult.
        """
        n = num_steps or self.config.log_interval
        results = []
        for _ in range(n):
            result = self.train_step()
            results.append(result)
            if callback:
                callback(result)
        return results
