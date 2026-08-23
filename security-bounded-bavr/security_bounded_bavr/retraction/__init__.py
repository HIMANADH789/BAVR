"""Retraction engine — authorization-aware influence retraction."""

from __future__ import annotations

from typing import Any

from security_bounded_bavr.core.types import RetractionResult
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.influence import InfluenceGraph


class RetractionEngine:
    """Detects affected agents/states when evidence is revoked and propagates retraction."""

    def __init__(
        self,
        influence_graph: InfluenceGraph,
        evidence_registry: EvidenceRegistry,
        frontier: EvidenceFrontier,
    ) -> None:
        self._graph = influence_graph
        self._registry = evidence_registry
        self._frontier = frontier

    def retract(self, evidence_id: str) -> RetractionResult:
        """Execute retraction for a revoked evidence item."""
        result = RetractionResult(revoked_evidence_ids=[evidence_id])

        # 1. Revoke in registry
        try:
            self._registry.revoke(evidence_id)
        except KeyError:
            pass

        # 2. Identify affected agents
        affected = self._graph.get_affected_agents(evidence_id)
        result.affected_agent_ids = affected

        # 3. Identify dependent evidence
        dep_evidence = self._graph.get_evidence_for_agent(evidence_id)
        # (In a full impl, we'd traverse the graph; here we mark direct deps)

        # 4. Propagate: invalidate dependent evidence
        invalidated = []
        for agent_id in affected:
            agent_evidence = self._graph.get_evidence_for_agent(agent_id)
            for eid in agent_evidence:
                if eid != evidence_id:
                    rec = self._registry.get(eid)
                    if rec and rec.is_usable:
                        self._registry.revoke(eid)
                        invalidated.append(eid)
        result.affected_state_ids = invalidated

        # 5. Update frontier: reopen requirements satisfied only by revoked evidence
        verified = self._registry.get_verified()
        reopened = self._frontier.update(verified)
        # If verified count dropped, some requirements may need reopening
        # For simplicity: re-check all unresolved against current verified
        unresolved = [r for r in self._frontier.requirements
                      if self._frontier.snapshot().get(r.requirement_id, 1) == 1]

        result.propagated_influence = len(affected)
        result.recomputation_required = len(affected) > 0 or len(invalidated) > 0

        return result
