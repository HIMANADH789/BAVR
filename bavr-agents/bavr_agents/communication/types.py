"""Communication types — kept separate from BAVR propagation types."""

from __future__ import annotations

from typing import Any, Sequence

from bavr_agents.core.types import AgentMessage


class NoCommunicationPolicy:
    """Default policy: no inter-agent communication."""

    def generate(
        self,
        previous_state: Any = None,
        new_state: Any = None,
        revision_decision: Any = None,
        controls: Any = None,
    ) -> Sequence[AgentMessage]:
        return ()


class RevisionBroadcastPolicy:
    """Broadcast revised agent outputs to other agents."""

    def generate(
        self,
        previous_state: Any = None,
        new_state: Any = None,
        revision_decision: Any = None,
        controls: Any = None,
    ) -> Sequence[AgentMessage]:
        from bavr_agents.core.types import RevisionDecision

        messages: list[AgentMessage] = []

        if revision_decision is None or not isinstance(revision_decision, RevisionDecision):
            return ()
        if new_state is None:
            return ()

        agent_results: dict = getattr(new_state, "agent_results", {})
        selected = set(revision_decision.selected_agent_ids)
        all_ids = set(agent_results.keys())

        msg_counter = 0
        for agent_id in selected:
            result = agent_results.get(agent_id)
            if result is None:
                continue
            recipients = tuple(all_ids - {agent_id})
            messages.append(AgentMessage(
                message_id=f"broadcast_{agent_id}_{msg_counter}",
                sender_id=agent_id,
                content=result.output,
                message_type="revision_broadcast",
                recipients=recipients,
            ))
            msg_counter += 1

        return tuple(messages)
