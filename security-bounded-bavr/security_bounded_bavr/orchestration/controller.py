"""Security controller — bridges security components."""

from __future__ import annotations

from typing import Any

from security_bounded_bavr.core.types import SecurityActionProposal, SecurityDecision
from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.evidence.types import EvidenceRecord
from security_bounded_bavr.evidence.validator import EvidenceValidator
from security_bounded_bavr.influence import InfluenceGraph, InfluenceRecord
from security_bounded_bavr.memory import TemporaryEvidenceMemory
from security_bounded_bavr.retrieval.registry import RetrievalRegistry
from security_bounded_bavr.retrieval.request import RetrievalRequest
from security_bounded_bavr.retraction import RetractionEngine
from security_bounded_bavr.security.budget import ExposureBudget
from security_bounded_bavr.security.evaluator import SecurityEvaluator
from security_bounded_bavr.security.policy import SecurityPolicy


class SecurityController:
    """Application-level security controller."""

    def __init__(
        self,
        policy: SecurityPolicy,
        evaluator: SecurityEvaluator,
        evidence_registry: EvidenceRegistry,
        evidence_frontier: EvidenceFrontier,
        evidence_validator: EvidenceValidator,
        temporary_memory: TemporaryEvidenceMemory,
        exposure_budget: ExposureBudget,
        influence_graph: InfluenceGraph,
        retraction_engine: RetractionEngine,
        retrieval_registry: RetrievalRegistry,
        max_cycles: int = 10,
    ) -> None:
        self._policy = policy
        self._evaluator = evaluator
        self._evidence_registry = evidence_registry
        self._frontier = evidence_frontier
        self._validator = evidence_validator
        self._memory = temporary_memory
        self._budget = exposure_budget
        self._influence = influence_graph
        self._retraction = retraction_engine
        self._retrieval = retrieval_registry
        self._max_cycles = max_cycles

    def evaluate_proposal(self, proposal: SecurityActionProposal,
                          authorization_state: dict[str, bool] | None = None) -> SecurityDecision:
        return self._evaluator.evaluate_action(proposal, authorization_state)

    def execute_retrieval(self, proposal: SecurityActionProposal) -> list[EvidenceRecord]:
        request = RetrievalRequest(
            node_id=proposal.node_id,
            operation=proposal.action_type,
            query=proposal.parameters.get("query", ""),
            filters=proposal.parameters.get("filters", {}),
            requester=proposal.agent_id,
            purpose=proposal.purpose,
        )
        result = self._retrieval.execute(request)

        records = []
        for i, item in enumerate(result.items):
            rec = EvidenceRecord(
                evidence_id=f"ev_{proposal.action_id}_{i}",
                node_id=proposal.node_id,
                source_id=proposal.agent_id,
                content=item,
                evidence_type=proposal.parameters.get("evidence_type", "generic"),
                provenance=f"node={proposal.node_id};op={proposal.action_type}",
                created_cycle=0,
            )
            self._evidence_registry.add_candidate(rec)
            records.append(rec)
        return records

    def validate_and_promote(self, records: list[EvidenceRecord]) -> list[EvidenceRecord]:
        promoted = []
        for rec in records:
            ok, errors = self._validator.promote_if_valid(rec)
            if ok:
                promoted.append(rec)
        return promoted

    def update_frontier(self) -> list[str]:
        verified = self._evidence_registry.get_verified()
        return self._frontier.update(verified)

    def expire_memory(self, cycle: int) -> list[str]:
        expired = self._memory.set_cycle(cycle)
        self._evidence_registry.expire(cycle)
        return expired

    def revoke_evidence(self, evidence_id: str) -> None:
        self._evidence_registry.revoke(evidence_id)
        self._memory.revoke(evidence_id)

    def check_retraction(self, evidence_id: str) -> Any:
        return self._retraction.retract(evidence_id)

    def record_influence(self, record: InfluenceRecord) -> None:
        self._influence.record(record)
