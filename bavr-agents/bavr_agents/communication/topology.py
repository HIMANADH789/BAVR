"""Communication topology definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Mapping, Sequence


class TopologyType(Enum):
    """Supported communication topologies."""
    ALL_TO_ALL = auto()       # Every agent can message every other
    BROADCAST = auto()        # One sender, all receive
    EXPLICIT_GRAPH = auto()   # Custom adjacency matrix
    NO_COMMUNICATION = auto()  # No inter-agent messaging


@dataclass
class CommunicationTopology:
    """Configurable communication topology.

    For EXPLICIT_GRAPH, provide adjacency where T[i][j] = True means
    agent i can send to agent j.

    This is NOT the same as BAVR's continuous propagation graph.
    This controls semantic message routing only.
    """

    topology_type: TopologyType = TopologyType.ALL_TO_ALL
    adjacency: dict[str, dict[str, bool]] = field(default_factory=dict)

    def can_communicate(self, sender_id: str, recipient_id: str) -> bool:
        """Check if sender can send to recipient."""
        if self.topology_type == TopologyType.NO_COMMUNICATION:
            return False
        if self.topology_type == TopologyType.ALL_TO_ALL:
            return sender_id != recipient_id
        if self.topology_type == TopologyType.BROADCAST:
            return True  # Any agent can broadcast
        if self.topology_type == TopologyType.EXPLICIT_GRAPH:
            return self.adjacency.get(sender_id, {}).get(recipient_id, False)
        return False

    def get_recipients(self, sender_id: str, all_agent_ids: Sequence[str]) -> list[str]:
        """Get valid recipients for a sender."""
        return [
            aid for aid in all_agent_ids
            if self.can_communicate(sender_id, aid)
        ]

    @classmethod
    def all_to_all(cls) -> CommunicationTopology:
        return cls(topology_type=TopologyType.ALL_TO_ALL)

    @classmethod
    def no_communication(cls) -> CommunicationTopology:
        return cls(topology_type=TopologyType.NO_COMMUNICATION)
