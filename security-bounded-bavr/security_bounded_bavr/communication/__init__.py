"""Cross-node semantic information flow."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

from security_bounded_bavr.core.types import (
    InformationPacket,
    SecurityDecision,
    SecurityDecisionType,
    CommunicationConfig,
    TopologyType,
)


class InformationPropagationPolicy(abc.ABC):
    """Evaluates whether a message may be sent between agents/nodes."""

    @abc.abstractmethod
    def evaluate(self, packet: InformationPacket,
                 authorization_state: dict[str, bool] | None = None) -> SecurityDecision:
        ...


class DefaultPropagationPolicy(InformationPropagationPolicy):
    """Configurable propagation policy using topology + allow-lists."""

    def __init__(
        self,
        topology: CommunicationConfig | None = None,
        allowed_source_nodes: set[str] | None = None,
        allowed_dest_nodes: set[str] | None = None,
        allowed_source_agents: set[str] | None = None,
        allowed_dest_agents: set[str] | None = None,
    ) -> None:
        self._topology = topology or CommunicationConfig()
        self._allowed_src_nodes = allowed_source_nodes
        self._allowed_dst_nodes = allowed_dest_nodes
        self._allowed_src_agents = allowed_source_agents
        self._allowed_dst_agents = allowed_dest_agents

    def evaluate(self, packet: InformationPacket,
                 authorization_state: dict[str, bool] | None = None) -> SecurityDecision:
        # Check topology
        if self._topology.topology == TopologyType.NO_COMMUNICATION:
            return SecurityDecision(
                decision=SecurityDecisionType.REJECT,
                reason_codes=("no_communication",),
                violations=("Communication is disabled",),
            )

        if self._topology.topology == TopologyType.EXPLICIT_GRAPH:
            allowed = self._topology.adjacency.get(
                packet.source_agent_id, {}
            ).get(packet.destination_agent_id, False)
            if not allowed:
                return SecurityDecision(
                    decision=SecurityDecisionType.REJECT,
                    reason_codes=("topology_denied",),
                    violations=(f"Edge {packet.source_agent_id} -> {packet.destination_agent_id} not in graph",),
                )

        # Check node allow-lists
        if self._allowed_src_nodes and packet.source_node_id not in self._allowed_src_nodes:
            return SecurityDecision(
                decision=SecurityDecisionType.REJECT,
                reason_codes=("source_node_denied",),
            )
        if self._allowed_dst_nodes and packet.destination_node_id not in self._allowed_dst_nodes:
            return SecurityDecision(
                decision=SecurityDecisionType.REJECT,
                reason_codes=("dest_node_denied",),
            )

        # Check agent allow-lists
        if self._allowed_src_agents and packet.source_agent_id not in self._allowed_src_agents:
            return SecurityDecision(
                decision=SecurityDecisionType.REJECT,
                reason_codes=("source_agent_denied",),
            )
        if self._allowed_dst_agents and packet.destination_agent_id not in self._allowed_dst_agents:
            return SecurityDecision(
                decision=SecurityDecisionType.REJECT,
                reason_codes=("dest_agent_denied",),
            )

        # Check expiry
        if packet.expiry_cycle is not None:
            # Caller must pass current cycle via metadata to check
            pass

        return SecurityDecision(
            decision=SecurityDecisionType.ACCEPT,
            exposure_cost=packet.exposure_cost,
        )


@dataclass
class MessageRecord:
    packet: InformationPacket
    decision: SecurityDecision
    delivered: bool = False


class CommunicationRouter:
    """Routes authorized messages between agents/nodes."""

    def __init__(self, policy: InformationPropagationPolicy | None = None) -> None:
        self._policy = policy or DefaultPropagationPolicy()
        self._inbox: dict[str, list[InformationPacket]] = {}
        self._records: list[MessageRecord] = []

    @property
    def policy(self) -> InformationPropagationPolicy:
        return self._policy

    def send(self, packet: InformationPacket,
             authorization_state: dict[str, bool] | None = None) -> SecurityDecision:
        """Evaluate and route a message. Returns the security decision."""
        decision = self._policy.evaluate(packet, authorization_state)
        self._records.append(MessageRecord(packet=packet, decision=decision))

        if decision.decision == SecurityDecisionType.ACCEPT:
            dest = packet.destination_agent_id
            if dest not in self._inbox:
                self._inbox[dest] = []
            self._inbox[dest].append(packet)
            # Update delivered flag
            self._records[-1].delivered = True

        return decision

    def receive(self, agent_id: str) -> list[InformationPacket]:
        """Get pending messages for an agent."""
        return list(self._inbox.get(agent_id, []))

    def clear_inbox(self, agent_id: str) -> None:
        self._inbox.pop(agent_id, None)

    def get_records(self) -> list[MessageRecord]:
        return list(self._records)

    @property
    def total_messages_sent(self) -> int:
        return sum(1 for r in self._records if r.delivered)

    @property
    def total_messages_denied(self) -> int:
        return sum(1 for r in self._records if not r.delivered)
