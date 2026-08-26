"""Focused tests for Series 3 frontier scheduling contracts."""
from __future__ import annotations

from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceRequirement, EvidenceStatus
from security_bounded_bavr.influence import InfluenceGraph
from security_bounded_bavr.orchestration.schedulers import FrontierDrivenScheduler
from security_bounded_bavr.agents import SecurityAgentConfig


def _configs():
    return {
        "sensor": SecurityAgentConfig(agent_id="sensor", node_id="sensor_data"),
        "logs": SecurityAgentConfig(agent_id="logs", node_id="maintenance_logs"),
        "other": SecurityAgentConfig(agent_id="other", node_id="other"),
    }


def _frontier():
    return EvidenceFrontier(requirements=[
        EvidenceRequirement(
            requirement_id="sensor_req",
            evidence_types=frozenset({"sensor"}),
            source_constraints=frozenset({"sensor_data"}),
        ),
        EvidenceRequirement(
            requirement_id="log_req",
            evidence_types=frozenset({"log"}),
            source_constraints=frozenset({"maintenance_logs"}),
        ),
    ])


def _verified(frontier, node_id, evidence_type):
    registry = EvidenceRegistry()
    record = EvidenceRecord(
        evidence_id="e1",
        node_id=node_id,
        evidence_type=evidence_type,
        status=EvidenceStatus.VERIFIED,
    )
    registry.add_candidate(record)
    registry.promote(record.evidence_id)
    frontier.update([record])
    return registry


def test_frontier_selects_only_agents_for_unresolved_requirements():
    frontier = _frontier()
    registry = _verified(frontier, "sensor_data", "sensor")
    selected = FrontierDrivenScheduler().select_agents(
        ["sensor", "logs", "other"], frontier, registry, InfluenceGraph(), _configs()
    )
    assert selected == ["logs"]


def test_wrong_type_evidence_keeps_requirement_unresolved():
    frontier = _frontier()
    registry = _verified(frontier, "sensor_data", "generic")
    selected = FrontierDrivenScheduler().select_agents(
        ["sensor", "logs", "other"], frontier, registry, InfluenceGraph(), _configs()
    )
    assert selected == ["logs", "sensor"]


def test_satisfied_frontier_has_no_revision_work():
    frontier = _frontier()
    registry = _verified(frontier, "sensor_data", "sensor")
    record = EvidenceRecord(
        evidence_id="e2",
        node_id="maintenance_logs",
        evidence_type="log",
        status=EvidenceStatus.VERIFIED,
    )
    registry.add_candidate(record)
    registry.promote(record.evidence_id)
    frontier.update([record])
    assert frontier.is_satisfied
    assert FrontierDrivenScheduler().select_agents(
        ["sensor", "logs", "other"], frontier, registry, InfluenceGraph(), _configs()
    ) == []
