"""Finalization — produces final output after deterministic acceptance."""

from __future__ import annotations

import abc
from typing import Any, Mapping

from bavr_agents.core.types import AgentResult, OrchestrationState


class Finalizer(abc.ABC):
    """Produces the final application-facing result after acceptance."""

    @abc.abstractmethod
    def finalize(
        self,
        task: Any,
        state: OrchestrationState,
        evaluation: Any = None,
    ) -> Any:
        """Create the final output.

        Must NOT change accepted=True to accepted=False or vice versa.
        """
        ...


class StateFinalizer(Finalizer):
    """Simple generic finalizer: collects all agent outputs."""

    def finalize(
        self,
        task: Any,
        state: OrchestrationState,
        evaluation: Any = None,
    ) -> dict[str, Any]:
        """Combine agent outputs into a final result dict."""
        outputs = {}
        for agent_id, result in state.agent_results.items():
            outputs[agent_id] = {
                "output": result.output,
                "state": result.state,
            }
        return {
            "task": task,
            "agent_outputs": outputs,
            "cycle": state.cycle,
        }
