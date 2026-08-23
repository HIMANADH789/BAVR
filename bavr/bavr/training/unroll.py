"""BAVR Unroller — explicit differentiable unrolling of the BAVR recurrence.

Returns a Trajectory with all intermediate states, discrepancies,
responsibilities, and corrections across K recurrence steps.

Supports:
- full backpropagation through K steps
- truncated BPTT (detach after n steps)
- active masks
"""

from __future__ import annotations

from typing import Any

import torch

from bavr.core.types import (
    BAVRState, Trajectory, Discrepancy, AttributionResult, StepResult,
)


class BAVRUnroller:
    """Unrolls the BAVR recurrence explicitly.

    Args:
        engine:            The BAVR engine.
        max_steps:         Maximum recurrence steps K.
        truncate_after:    If set, detach states after this many steps (truncated BPTT).
    """

    def __init__(
        self,
        engine: Any,
        max_steps: int = 10,
        truncate_after: int | None = None,
    ) -> None:
        self.engine = engine
        self.max_steps = max_steps
        self.truncate_after = truncate_after

    def unroll(
        self,
        initial_state: BAVRState,
        return_trajectory: bool = True,
    ) -> Trajectory | StepResult:
        """Unroll the BAVR recurrence.

        Args:
            initial_state:      H^{(0)}.
            return_trajectory:  If True, return full Trajectory. Otherwise, return last StepResult.

        Returns:
            Trajectory or final StepResult.
        """
        trajectory = Trajectory()
        trajectory.states.append(initial_state)

        state = initial_state

        for k in range(self.max_steps):
            result: StepResult = self.engine.step(state)

            # Record trajectory
            if result.propagation_result is not None:
                trajectory.provisional_states.append(result.propagation_result.provisional_hidden)
            if result.protocol_result.discrepancy is not None:
                trajectory.discrepancies.append(result.protocol_result.discrepancy)
            trajectory.responsibilities.append(result.attribution)
            trajectory.correction_seeds.append(result.correction_seed)
            trajectory.transported_corrections.append(result.transported_correction)
            trajectory.accepted_flags.append(result.accepted)
            trajectory.diagnostics.append(result.diagnostics)

            trajectory.states.append(result.state)
            state = result.state

            # Truncated BPTT: detach if configured
            if self.truncate_after is not None and (k + 1) % self.truncate_after == 0:
                if k < self.max_steps - 1:  # Don't detach the final state
                    state = BAVRState(
                        hidden=state.hidden.detach(),
                        step=state.step,
                        active_mask=state.active_mask,
                    )

            if result.accepted:
                break

        if return_trajectory:
            return trajectory
        return result
