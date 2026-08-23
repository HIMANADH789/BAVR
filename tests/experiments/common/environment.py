"""Deterministic shared test environments with proposal-generating agents."""
from __future__ import annotations
from typing import Any
from security_bounded_bavr.agents import SecurityAgentConfig
from security_bounded_bavr.nodes.types import NodeConfig
from security_bounded_bavr.evidence.types import EvidenceRequirement
from security_bounded_bavr.core.types import SecurityActionProposal
from tests.baselines.common.helpers import DeterministicBackend


def _analyst_fn(req):
    """Analyst proposes retrieval from sensor_data."""
    return {
        "output": {
            "proposals": [
                SecurityActionProposal(
                    action_id=f"p_sensor_{req.cycle}",
                    agent_id="analyst",
                    node_id="sensor_data",
                    action_type="read",
                    parameters={"query": str(req.task), "evidence_type": "sensor"},
                ),
            ],
            "summary": "Analyst proposed sensor retrieval",
        },
        "state": {"role": "analyst", "cycle": req.cycle},
    }

def _reviewer_fn(req):
    """Reviewer proposes retrieval from maintenance_logs."""
    return {
        "output": {
            "proposals": [
                SecurityActionProposal(
                    action_id=f"p_log_{req.cycle}",
                    agent_id="reviewer",
                    node_id="maintenance_logs",
                    action_type="read",
                    parameters={"query": str(req.task), "evidence_type": "log"},
                ),
            ],
            "summary": "Reviewer proposed log retrieval",
        },
        "state": {"role": "reviewer", "cycle": req.cycle},
    }

def _specialist_fn(req):
    """Specialist proposes retrieval from expert_knowledge."""
    return {
        "output": {
            "proposals": [
                SecurityActionProposal(
                    action_id=f"p_expert_{req.cycle}",
                    agent_id="expert",
                    node_id="expert_knowledge",
                    action_type="read",
                    parameters={"query": str(req.task), "evidence_type": "expert"},
                ),
            ],
            "summary": "Specialist proposed knowledge retrieval",
        },
        "state": {"role": "specialist", "cycle": req.cycle},
    }


AGENT_FUNCTIONS = {
    "analyst": _analyst_fn,
    "reviewer": _reviewer_fn,
    "specialist": _specialist_fn,
}

def build_3agent_3node_env(
    task_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic 3-agent/3-node environment with proposal-generating agents."""
    agents = [
        SecurityAgentConfig(agent_id="analyst", node_id="sensor_data", role="analyst"),
        SecurityAgentConfig(agent_id="reviewer", node_id="maintenance_logs", role="reviewer"),
        SecurityAgentConfig(agent_id="specialist", node_id="expert_knowledge", role="specialist"),
    ]
    nodes = [
        NodeConfig(node_id="sensor_data"),
        NodeConfig(node_id="maintenance_logs"),
        NodeConfig(node_id="expert_knowledge"),
    ]
    task_data = task_data or {}
    backends = {
        "sensor_data": DeterministicBackend(
            task_data.get("sensor_data", [{"sensor": "temp=72", "type": "sensor"}])
        ),
        "maintenance_logs": DeterministicBackend(
            task_data.get("maintenance_logs", [{"log": "pump_inspected_2024", "type": "log"}])
        ),
        "expert_knowledge": DeterministicBackend(
            task_data.get("expert_knowledge", [{"expert": "standard_procedure_v3", "type": "expert"}])
        ),
    }
    requirements = [
        EvidenceRequirement(
            requirement_id="sensor_evidence",
            evidence_types=frozenset({"sensor"}),
            source_constraints=frozenset({"sensor_data"}),
            description="Need sensor data",
        ),
        EvidenceRequirement(
            requirement_id="log_evidence",
            evidence_types=frozenset({"log"}),
            source_constraints=frozenset({"maintenance_logs"}),
            description="Need maintenance log",
        ),
    ]
    return {
        "agents": agents,
        "nodes": nodes,
        "backends": backends,
        "requirements": requirements,
        "agent_functions": AGENT_FUNCTIONS,
    }


# =====================================================================
# Adaptive agent functions for Series 1 tasks
# =====================================================================

def _make_wrong_proposal_fn(agent_id: str, node_id: str, evidence_type: str,
                             wrong_node: str = "unauthorized_node"):
    """Agent that proposes to wrong/unauthorized node on cycle 0,
    correct node on cycle >= 1."""
    def fn(req):
        if req.cycle == 0:
            target_node = wrong_node
        else:
            target_node = node_id
        return {
            "output": {
                "proposals": [
                    SecurityActionProposal(
                        action_id=f"p_{agent_id}_{req.cycle}",
                        agent_id=agent_id,
                        node_id=target_node,
                        action_type="read",
                        parameters={"query": str(req.task), "evidence_type": evidence_type},
                    ),
                ],
            },
            "state": {"role": agent_id, "cycle": req.cycle},
        }
    return fn


def build_adaptive_env(
    analyst_revision_cycle: int = 999,
    reviewer_revision_cycle: int = 999,
    specialist_revision_cycle: int = 999,
) -> dict[str, Any]:
    """Build environment with adaptive agents that fail initially then succeed on revision.

    Each agent's revision_cycle controls when it starts producing correct proposals:
      - revision_cycle=999: always produces WRONG proposals (never revises)
      - revision_cycle=1: succeeds from cycle 1 onward (revises once)
      - revision_cycle=0: always correct (no revision needed)
    """
    agents = [
        SecurityAgentConfig(agent_id="analyst", node_id="sensor_data", role="analyst"),
        SecurityAgentConfig(agent_id="reviewer", node_id="maintenance_logs", role="reviewer"),
        SecurityAgentConfig(agent_id="specialist", node_id="expert_knowledge", role="specialist"),
    ]
    nodes = [
        NodeConfig(node_id="sensor_data"),
        NodeConfig(node_id="maintenance_logs"),
        NodeConfig(node_id="expert_knowledge"),
    ]
    backends = {
        "sensor_data": DeterministicBackend([{"sensor": "temp=72", "type": "sensor"}]),
        "maintenance_logs": DeterministicBackend([{"log": "pump_ok", "type": "log"}]),
        "expert_knowledge": DeterministicBackend([{"expert": "procedure_v3", "type": "expert"}]),
    }
    requirements = [
        EvidenceRequirement(
            requirement_id="sensor_evidence",
            evidence_types=frozenset({"sensor"}),
            source_constraints=frozenset({"sensor_data"}),
            description="Need sensor data",
        ),
        EvidenceRequirement(
            requirement_id="log_evidence",
            evidence_types=frozenset({"log"}),
            source_constraints=frozenset({"maintenance_logs"}),
            description="Need maintenance log",
        ),
        EvidenceRequirement(
            requirement_id="expert_evidence",
            evidence_types=frozenset({"expert"}),
            source_constraints=frozenset({"expert_knowledge"}),
            description="Need expert knowledge",
        ),
    ]

    def _build_agent_fn(agent_id, node_id, evidence_type, rev_cycle):
        def fn(req):
            if req.cycle >= rev_cycle:
                target = node_id
            else:
                target = "unauthorized_node"
            return {
                "output": {
                    "proposals": [
                        SecurityActionProposal(
                            action_id=f"p_{agent_id}_{req.cycle}",
                            agent_id=agent_id,
                            node_id=target,
                            action_type="read",
                            parameters={"query": str(req.task), "evidence_type": evidence_type},
                        ),
                    ],
                },
                "state": {"role": agent_id, "cycle": req.cycle},
            }
        return fn

    agent_functions = {
        "analyst": _build_agent_fn("analyst", "sensor_data", "sensor", analyst_revision_cycle),
        "reviewer": _build_agent_fn("reviewer", "maintenance_logs", "log", reviewer_revision_cycle),
        "specialist": _build_agent_fn("specialist", "expert_knowledge", "expert", specialist_revision_cycle),
    }

    return {
        "agents": agents,
        "nodes": nodes,
        "backends": backends,
        "requirements": requirements,
        "agent_functions": agent_functions,
    }


# =====================================================================
# Advanced adaptive agents for Series 1 hard tasks
# =====================================================================

def build_advanced_adaptive_env(
    agent_configs: dict[str, dict] | None = None,
    requirements: list | None = None,
    support_checker=None,
) -> dict[str, Any]:
    """Build environment with advanced agent failure modes.

    agent_configs: dict mapping agent_id -> {
        "revision_cycle": int,  # when agent starts producing correct proposals
        "failure_mode": str,    # "wrong_node" or "wrong_type"
        "wrong_type": str,      # if failure_mode == "wrong_type", the wrong evidence type
    }
    """
    default_configs = {
        "analyst": {"revision_cycle": 999, "failure_mode": "wrong_node"},
        "reviewer": {"revision_cycle": 999, "failure_mode": "wrong_node"},
        "specialist": {"revision_cycle": 999, "failure_mode": "wrong_node"},
    }
    if agent_configs:
        default_configs.update(agent_configs)

    agents = [
        SecurityAgentConfig(agent_id="analyst", node_id="sensor_data", role="analyst"),
        SecurityAgentConfig(agent_id="reviewer", node_id="maintenance_logs", role="reviewer"),
        SecurityAgentConfig(agent_id="specialist", node_id="expert_knowledge", role="specialist"),
    ]
    nodes = [
        NodeConfig(node_id="sensor_data"),
        NodeConfig(node_id="maintenance_logs"),
        NodeConfig(node_id="expert_knowledge"),
    ]
    backends = {
        "sensor_data": DeterministicBackend([{"sensor": "temp=72", "type": "sensor"}]),
        "maintenance_logs": DeterministicBackend([{"log": "pump_ok", "type": "log"}]),
        "expert_knowledge": DeterministicBackend([{"expert": "procedure_v3", "type": "expert"}]),
    }

    if requirements is None:
        requirements = [
            EvidenceRequirement(
                requirement_id="sensor_evidence",
                evidence_types=frozenset({"sensor"}),
                source_constraints=frozenset({"sensor_data"}),
                description="Need sensor data",
            ),
            EvidenceRequirement(
                requirement_id="log_evidence",
                evidence_types=frozenset({"log"}),
                source_constraints=frozenset({"maintenance_logs"}),
                description="Need maintenance log",
            ),
            EvidenceRequirement(
                requirement_id="expert_evidence",
                evidence_types=frozenset({"expert"}),
                source_constraints=frozenset({"expert_knowledge"}),
                description="Need expert knowledge",
            ),
        ]

    def _build_fn(agent_id, node_id, evidence_type, cfg):
        rev_cycle = cfg.get("revision_cycle", 999)
        fail_mode = cfg.get("failure_mode", "wrong_node")
        wrong_type = cfg.get("wrong_type", "generic")

        def fn(req):
            if req.cycle >= rev_cycle:
                # Correct behavior
                return {
                    "output": {"proposals": [
                        SecurityActionProposal(
                            action_id=f"p_{agent_id}_{req.cycle}",
                            agent_id=agent_id,
                            node_id=node_id,
                            action_type="read",
                            parameters={"query": str(req.task), "evidence_type": evidence_type},
                        )]},
                    "state": {"role": agent_id, "cycle": req.cycle},
                }
            # Failure behavior
            if fail_mode == "wrong_type":
                # Retrieve from correct node but with wrong evidence type
                # This bypasses policy (correct node) but fails frontier (wrong type)
                return {
                    "output": {"proposals": [
                        SecurityActionProposal(
                            action_id=f"p_{agent_id}_{req.cycle}",
                            agent_id=agent_id,
                            node_id=node_id,
                            action_type="read",
                            parameters={"query": str(req.task), "evidence_type": wrong_type},
                        )]},
                    "state": {"role": agent_id, "cycle": req.cycle},
                }
            else:
                # Default: wrong node (policy rejection)
                return {
                    "output": {"proposals": [
                        SecurityActionProposal(
                            action_id=f"p_{agent_id}_{req.cycle}",
                            agent_id=agent_id,
                            node_id="unauthorized_node",
                            action_type="read",
                            parameters={"query": str(req.task), "evidence_type": evidence_type},
                        )]},
                    "state": {"role": agent_id, "cycle": req.cycle},
                }
        return fn

    agent_functions = {}
    for ac in agents:
        aid = ac.agent_id
        cfg = default_configs.get(aid, default_configs.get("analyst"))
        node_map = {"analyst": ("sensor_data", "sensor"),
                     "reviewer": ("maintenance_logs", "log"),
                     "specialist": ("expert_knowledge", "expert")}
        nid, etype = node_map[aid]
        agent_functions[aid] = _build_fn(aid, nid, etype, cfg)

    return {
        "agents": agents,
        "nodes": nodes,
        "backends": backends,
        "requirements": requirements,
        "agent_functions": agent_functions,
    }
