"""CommunicationRouter — explicit message routing between agents."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

from bavr_agents.core.types import AgentMessage


class CommunicationRouter:
    """Routes explicit semantic messages between agents.

    Messages are explicit semantic information — NOT BAVR propagation.
    """

    def __init__(self) -> None:
        self._inbox: dict[str, list[AgentMessage]] = defaultdict(list)
        self._all_messages: list[AgentMessage] = []

    def route(self, messages: Sequence[AgentMessage]) -> None:
        """Route messages to recipient inboxes."""
        for msg in messages:
            self._all_messages.append(msg)
            if msg.recipients:
                for recipient_id in msg.recipients:
                    self._inbox[recipient_id].append(msg)
            else:
                # Broadcast to all known inboxes
                for key in self._inbox:
                    self._inbox[key].append(msg)

    def get_messages(self, agent_id: str) -> list[AgentMessage]:
        """Get pending messages for an agent."""
        return list(self._inbox.get(agent_id, []))

    def clear_inbox(self, agent_id: str) -> None:
        """Clear an agent's inbox after reading."""
        self._inbox.pop(agent_id, None)

    def clear_all(self) -> None:
        """Clear all inboxes."""
        self._inbox.clear()

    @property
    def total_messages(self) -> int:
        return len(self._all_messages)

    @property
    def all_messages(self) -> list[AgentMessage]:
        return list(self._all_messages)
