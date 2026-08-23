"""Control types for BAVR feedback interpretation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from bavr_agents.core.types import AgentControl, AgentResult


class AgentControlInterpreter:
    """Interprets BAVR feedback into per-agent AgentControl objects.

    The default implementation is conservative:
    - Preserves feedback as-is
    - Preserves responsibility information
    - Sets should_revise based on the BAVRControl's accepted field
    """

    def interpret(
        self,
        feedback: Any,
        agent_results: Mapping[str, AgentResult],
        cycle: int,
        context: Any = None,
    ) -> Mapping[str, AgentControl]:
        """Interpret BAVR feedback into per-agent controls.

        Args:
            feedback: BAVR feedback (AdapterFeedback or BAVRControl).
            agent_results: Current agent results.
            cycle: Current outer cycle.
            context: Optional context.

        Returns:
            Mapping from agent_id to AgentControl.
        """
        controls: dict[str, AgentControl] = {}

        # Extract responsibility from feedback if available
        node_responsibility = getattr(feedback, "node_responsibility", None)
        if node_responsibility is None:
            # Try to get from attribution
            attribution = getattr(feedback, "attribution", None)
            if attribution is not None:
                node_responsibility = getattr(attribution, "node_scores", None)

        # Determine accepted state
        accepted = getattr(feedback, "accepted", False)

        agent_ids = list(agent_results.keys())
        for i, agent_id in enumerate(agent_ids):
            responsibility = None
            if node_responsibility is not None and i < len(node_responsibility):
                responsibility = float(node_responsibility[i].item())

            should_revise = not accepted

            controls[agent_id] = AgentControl(
                agent_id=agent_id,
                cycle=cycle,
                should_revise=should_revise,
                responsibility=responsibility,
                feedback=feedback,
                correction=getattr(feedback, "transported_correction", None),
            )

        return controls
