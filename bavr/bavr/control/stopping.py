"""Default stopping controller.

The **primary** stopping condition is protocol acceptance.
This controller also enforces a maximum outer-recurrence budget.
"""

from __future__ import annotations

from bavr.core.types import ProtocolResult
from bavr.protocol.base import StoppingController


class MaxStepStoppingController(StoppingController):
    """Stops when the protocol accepts or when the budget is exhausted.

    Args:
        max_steps: Maximum number of outer recurrences K_max.
    """

    def __init__(self, max_steps: int = 10) -> None:
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.max_steps = max_steps

    def should_stop(
        self,
        protocol_result: ProtocolResult,
        step: int,
    ) -> bool:
        """Return True when the recurrence should halt.

        Stops if:
          1. The protocol accepted the candidate state, OR
          2. The step counter has reached or exceeded max_steps.
        """
        if protocol_result.accepted:
            return True
        if step >= self.max_steps - 1:
            return True
        return False
