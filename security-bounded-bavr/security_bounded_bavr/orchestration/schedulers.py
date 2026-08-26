"""Security-specific schedulers for the outer recurrence."""

from __future__ import annotations

import abc
from typing import Any, Mapping, Sequence

from security_bounded_bavr.agents import SecurityAgentConfig, SecurityAgentRegistry
from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.influence import InfluenceGraph


class SecurityRevisionScheduler(abc.ABC):
    """Abstract scheduler that selects which agents to revise."""

    @abc.abstractmethod
    def select_agents(
        self,
        agent_ids: Sequence[str],
        frontier: EvidenceFrontier,
        evidence_registry: EvidenceRegistry,
        influence_graph: InfluenceGraph,
        agent_configs: Mapping[str, SecurityAgentConfig],
        security_decisions: Mapping[str, Any] | None = None,
        cycle: int = 0,
    ) -> list[str]:
        """Return list of agent_ids selected for revision."""
        ...


class FrontierDrivenScheduler(SecurityRevisionScheduler):
    """Selects agents based on unresolved evidence requirements + node mapping.

    If a requirement needs evidence from node N, agents assigned to node N
    are selected. Also selects agents affected by retraction.
    """

    def select_agents(
        self,
        agent_ids: Sequence[str],
        frontier: EvidenceFrontier,
        evidence_registry: EvidenceRegistry,
        influence_graph: InfluenceGraph,
        agent_configs: Mapping[str, SecurityAgentConfig],
        security_decisions: Mapping[str, Any] | None = None,
        cycle: int = 0,
    ) -> list[str]:
        selected: set[str] = set()

        # 1. Select agents whose nodes have unresolved requirements
        unresolved = frontier.get_unresolved()
        for req in unresolved:
            for aid in agent_ids:
                cfg = agent_configs.get(aid)
                if cfg is None:
                    continue
                # Check if agent's node could satisfy this requirement
                if req.source_constraints:
                    if cfg.node_id in req.source_constraints:
                        selected.add(aid)
                else:
                    # No source constraint — all agents with evidence types could help
                    selected.add(aid)

        # 2. Select agents affected by retraction (have invalidated evidence)
        for aid in agent_ids:
            affected_evidence = influence_graph.get_evidence_for_agent(aid)
            for eid in affected_evidence:
                rec = evidence_registry.get(eid)
                if rec and not rec.is_usable:
                    selected.add(aid)
                    break

        if frontier.requirements and frontier.is_satisfied and not selected:
            return []

        # 3. If no specific agents selected, select all (fallback)
        if not selected:
            selected = set(agent_ids)

        return sorted(selected)


class AllAgentsSecurityScheduler(SecurityRevisionScheduler):
    """Baseline: always revise all agents."""

    def select_agents(
        self,
        agent_ids: Sequence[str],
        frontier: EvidenceFrontier,
        evidence_registry: EvidenceRegistry,
        influence_graph: InfluenceGraph,
        agent_configs: Mapping[str, SecurityAgentConfig],
        security_decisions: Mapping[str, Any] | None = None,
        cycle: int = 0,
    ) -> list[str]:
        return sorted(agent_ids)


class SecurityFeedbackScheduler(SecurityRevisionScheduler):
    """Selects agents that received policy rejections."""

    def select_agents(
        self,
        agent_ids: Sequence[str],
        frontier: EvidenceFrontier,
        evidence_registry: EvidenceRegistry,
        influence_graph: InfluenceGraph,
        agent_configs: Mapping[str, SecurityAgentConfig],
        security_decisions: Mapping[str, Any] | None = None,
        cycle: int = 0,
    ) -> list[str]:
        selected: set[str] = set()
        if security_decisions:
            for aid, dec in security_decisions.items():
                from security_bounded_bavr.core.types import SecurityDecisionType
                if hasattr(dec, 'decision') and dec.decision == SecurityDecisionType.REJECT:
                    selected.add(aid)

        # Fallback to all if none specifically rejected
        if not selected:
            selected = set(agent_ids)
        return sorted(selected)
