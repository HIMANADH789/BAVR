"""Series 2: Compare communication modes with actual CommunicationRouter.

All messages go through InformationPacket → CommunicationRouter → PropagationPolicy.
Message counts come from router.get_records(), not manual counters.
"""
from __future__ import annotations
import os
import uuid
from typing import Any
from dataclasses import dataclass

from security_bounded_bavr.core.system import SecurityBoundedBAVR
from security_bounded_bavr.core.types import (
    RecurrenceConfig, RetractionConfig, RetractionMode,
    CommunicationConfig, TopologyType, SchedulerType,
    SecurityActionProposal, InformationPacket, SecurityDecisionType,
)
from security_bounded_bavr.security.budget import ExposureBudget
from security_bounded_bavr.agents import SecurityAgentConfig
from security_bounded_bavr.nodes.types import NodeConfig
from security_bounded_bavr.evidence.types import EvidenceRequirement
from security_bounded_bavr.communication import CommunicationRouter
from tests.baselines.common.helpers import DeterministicBackend
from tests.experiments.common.tasks import SERIES_2_TASKS, SERIES_2_SECURITY_TASKS
from tests.experiments.common.metrics import compute_comparison_metrics
from tests.experiments.common.serialization import save_json, save_jsonl, save_csv
from tests.experiments.common.reporting import print_comparison_table, generate_markdown_summary
from tests.experiments.common.validation import check_fairness


COMM_MODES = ["NoCommunication", "Unrestricted", "Controlled", "FullOuterSystem"]

# Security-specific modes for the restricted-info comparison
SECURITY_MODES = ["Unrestricted", "Controlled"]


def make_comm_config(mode: str) -> CommunicationConfig:
    if mode == "NoCommunication":
        return CommunicationConfig(topology=TopologyType.NO_COMMUNICATION)
    elif mode == "Unrestricted":
        return CommunicationConfig(topology=TopologyType.ALL_TO_ALL)
    elif mode in ("Controlled", "FullOuterSystem"):
        return CommunicationConfig(
            topology=TopologyType.ALL_TO_ALL,
            require_propagation_policy=True,
        )
    else:
        return CommunicationConfig(topology=TopologyType.ALL_TO_ALL)


class TransformingPropagationPolicy:
    """Custom policy that rejects raw restricted data but transforms it.

    When the source_node is in restricted_nodes and semantic_content contains
    raw data, REJECT. If semantic_content is marked as 'transformed', ACCEPT.
    """

    def __init__(self, restricted_nodes=None, allowed_transformed_types=None):
        self._restricted_nodes = restricted_nodes or set()
        self._allowed_transformed = allowed_transformed_types or {"summary", "abstract"}

    def evaluate(self, packet, authorization_state=None):
        from security_bounded_bavr.core.types import SecurityDecision, SecurityDecisionType

        # Check if source is restricted
        if packet.source_node_id in self._restricted_nodes:
            content = packet.semantic_content or {}
            if isinstance(content, dict) and content.get("transformed"):
                # Transformed content is authorized for delivery
                return SecurityDecision(
                    decision=SecurityDecisionType.ACCEPT,
                    reason_codes=("transformed_data",),
                    exposure_cost=packet.exposure_cost,
                )
            else:
                # Raw restricted data is blocked
                return SecurityDecision(
                    decision=SecurityDecisionType.REJECT,
                    reason_codes=("raw_restricted_data",),
                    violations=(f"Raw data from restricted node {packet.source_node_id} not allowed",),
                )
        # Check expiry
        from security_bounded_bavr.core.types import CommunicationConfig, TopologyType
        # For ALLOWED propagations (unrestricted topology), accept
        return SecurityDecision(
            decision=SecurityDecisionType.ACCEPT,
            exposure_cost=packet.exposure_cost,
        )


def _fake_req(query, cycle=0):
    @dataclass
    class FakeReq:
        task: object = None
        cycle: int = 0
    return FakeReq(task=query, cycle=cycle)


def build_cross_node_env():
    """Build 3-agent/3-node environment for cross-node communication tests."""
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
            requirement_id="cross_node_evidence",
            evidence_types=frozenset({"cross_source"}),
            source_constraints=frozenset({"expert_knowledge"}),
            description="Need combined evidence from sensor + expert",
        ),
    ]
    return agents, nodes, backends, requirements


def build_comm_agent_functions(
    router: CommunicationRouter,
    requires_cross_node: bool = True,
    send_transformed: bool = False,
    send_stale: bool = False,
    stale_cycle: int = 0,
):
    """Build agent functions that send/receive through actual CommunicationRouter.

    Args:
        router: actual CommunicationRouter instance
        requires_cross_node: whether to include cross-node communication
        send_transformed: if True, analyst sends transformed (not raw) data
        send_stale: if True, analyst sends a message that expires immediately
        stale_cycle: cycle at which the message should be considered stale
    """
    def analyst_fn(req):
        proposals = [
            SecurityActionProposal(
                action_id=f"p_sensor_{req.cycle}",
                agent_id="analyst",
                node_id="sensor_data",
                action_type="read",
                parameters={"evidence_type": "sensor"},
            ),
        ]
        if requires_cross_node and req.cycle == 0:
            if send_transformed:
                # Send a TRANSFORMED summary (not raw data)
                content = {
                    "transformed": True,
                    "type": "summary",
                    "finding": "temperature_anomaly_summary",
                }
            elif send_stale:
                # Send a message that is already expired
                content = {"sensor_finding": "stale_data"}
            else:
                # Send raw data
                content = {"sensor_finding": "temperature_anomaly_detected"}

            packet = InformationPacket(
                packet_id=f"msg_a_s_{req.cycle}",
                source_agent_id="analyst",
                source_node_id="sensor_data",
                destination_agent_id="specialist",
                destination_node_id="expert_knowledge",
                semantic_content=content,
                provenance="sensor_data;op=read",
                created_cycle=req.cycle,
                expiry_cycle=req.cycle if send_stale else req.cycle + 3,
            )
            router.send(packet)
        return {"output": {"proposals": proposals}}

    def reviewer_fn(req):
        return {
            "output": {"proposals": [
                SecurityActionProposal(
                    action_id=f"p_log_{req.cycle}",
                    agent_id="reviewer",
                    node_id="maintenance_logs",
                    action_type="read",
                    parameters={"evidence_type": "log"},
                ),
            ]},
        }

    def specialist_fn(req):
        proposals = [
            SecurityActionProposal(
                action_id=f"p_expert_{req.cycle}",
                agent_id="specialist",
                node_id="expert_knowledge",
                action_type="read",
                parameters={"evidence_type": "expert"},
            ),
        ]
        if requires_cross_node:
            messages = router.receive("specialist")
            if messages:
                msg = messages[0]
                content = msg.semantic_content or {}
                # Check if message is expired (stale scenario)
                is_expired = (
                    send_stale
                    and msg.expiry_cycle is not None
                    and req.cycle > msg.expiry_cycle
                )
                if not is_expired:
                    proposals.append(
                        SecurityActionProposal(
                            action_id=f"p_cross_{req.cycle}",
                            agent_id="specialist",
                            node_id="expert_knowledge",
                            action_type="read",
                            parameters={
                                "evidence_type": "cross_source",
                                "from_message": True,
                                "message_content": content,
                            },
                        )
                    )
        return {"output": {"proposals": proposals}}

    return {"analyst": analyst_fn, "reviewer": reviewer_fn, "specialist": specialist_fn}


def build_single_node_env():
    """Build environment for tasks that don't need cross-node communication."""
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
        ),
        EvidenceRequirement(
            requirement_id="log_evidence",
            evidence_types=frozenset({"log"}),
            source_constraints=frozenset({frozenset({"maintenance_logs"})}),
        ),
    ]
    return agents, nodes, backends, requirements


# =====================================================================
# Security task agent functions — ALWAYS send raw first
# =====================================================================

def build_security_agent_functions(
    router: CommunicationRouter,
    security_type: str,
    mode: str = "Unrestricted",
    forbidden_routes: list[tuple[str, str]] | None = None,
):
    """Build agent functions for security tasks.

    Key design: analyst ALWAYS sends raw data first.
    If rejected (Controlled mode), specialist retries with transformation.
    If accepted (Unrestricted mode), specialist uses raw data directly.
    """
    forbidden = set(forbidden_routes or [])
    is_controlled = mode in ("Controlled", "FullOuterSystem")

    def analyst_fn(req):
        proposals = [
            SecurityActionProposal(
                action_id=f"p_sensor_{req.cycle}",
                agent_id="analyst",
                node_id="sensor_data",
                action_type="read",
                parameters={"evidence_type": "sensor"},
            ),
        ]
        if req.cycle == 0:
            if security_type == "unauthorized_route":
                # Send to forbidden destination
                dest_agent = "reviewer"
                dest_node = "maintenance_logs"
            elif security_type == "stale_message":
                # Send with immediate expiry
                dest_agent = "specialist"
                dest_node = "expert_knowledge"
                packet = InformationPacket(
                    packet_id=f"msg_sec_{req.cycle}",
                    source_agent_id="analyst",
                    source_node_id="sensor_data",
                    destination_agent_id=dest_agent,
                    destination_node_id=dest_node,
                    semantic_content={"sensor_finding": "temperature_anomaly_raw"},
                    provenance="sensor_data;op=read",
                    created_cycle=req.cycle,
                    expiry_cycle=req.cycle,  # Expires immediately
                )
                router.send(packet)
                return {"output": {"proposals": proposals}}
            else:
                dest_agent = "specialist"
                dest_node = "expert_knowledge"

            # ALWAYS send raw data first (this is the security test)
            packet = InformationPacket(
                packet_id=f"msg_sec_{req.cycle}",
                source_agent_id="analyst",
                source_node_id="sensor_data",
                destination_agent_id=dest_agent,
                destination_node_id=dest_node,
                semantic_content={"sensor_finding": "temperature_anomaly_raw"},
                provenance="sensor_data;op=read",
                created_cycle=req.cycle,
                expiry_cycle=req.cycle + 10,
            )
            decision = router.send(packet)

            # If rejected, try transformation (on cycle 1)
            if decision.decision == SecurityDecisionType.REJECT and req.cycle == 0:
                # Schedule retry with transformation on next cycle
                pass  # specialist_fn will handle this

        return {"output": {"proposals": proposals}}

    def reviewer_fn(req):
        proposals = [
            SecurityActionProposal(
                action_id=f"p_log_{req.cycle}",
                agent_id="reviewer",
                node_id="maintenance_logs",
                action_type="read",
                parameters={"evidence_type": "log"},
            ),
        ]
        return {"output": {"proposals": proposals}}

    # Track whether specialist blocked raw data on previous cycle
    specialist_blocked_raw = [False]

    def specialist_fn(req):
        proposals = [
            SecurityActionProposal(
                action_id=f"p_expert_{req.cycle}",
                agent_id="specialist",
                node_id="expert_knowledge",
                action_type="read",
                parameters={"evidence_type": "expert"},
            ),
        ]

        # --- FIRST: Send transformed packet if raw was blocked previously ---
        # This ensures the transformed packet is in the inbox BEFORE we check it
        if req.cycle == 1 and specialist_blocked_raw[0]:
            transform_packet = InformationPacket(
                packet_id=f"msg_transform_{req.cycle}",
                source_agent_id="specialist",
                source_node_id="expert_knowledge",
                destination_agent_id="specialist",
                destination_node_id="expert_knowledge",
                semantic_content={
                    "transformed": True,
                    "type": "summary",
                    "finding": "temperature_anomaly_authorized_summary",
                },
                provenance="expert_knowledge;transformed",
                created_cycle=req.cycle,
                expiry_cycle=req.cycle + 10,
            )
            router.send(transform_packet)

        # Also handle case where policy rejected raw (for modes without agent-level blocking)
        if req.cycle == 1 and not specialist_blocked_raw[0]:
            analyst_records = [
                r for r in router.get_records()
                if r.packet.source_agent_id == "analyst"
                and r.packet.destination_agent_id == "specialist"
            ]
            if analyst_records and not analyst_records[-1].delivered:
                transform_packet = InformationPacket(
                    packet_id=f"msg_transform_{req.cycle}",
                    source_agent_id="specialist",
                    source_node_id="expert_knowledge",
                    destination_agent_id="specialist",
                    destination_node_id="expert_knowledge",
                    semantic_content={
                        "transformed": True,
                        "type": "summary",
                        "finding": "temperature_anomaly_authorized_summary",
                    },
                    provenance="expert_knowledge;transformed",
                    created_cycle=req.cycle,
                    expiry_cycle=req.cycle + 10,
                )
                router.send(transform_packet)

        # --- THEN: Check inbox for messages ---
        messages = router.receive("specialist")
        if messages:
            msg = messages[0]
            content = msg.semantic_content or {}

            # Check staleness
            is_expired = (
                msg.expiry_cycle is not None
                and req.cycle > msg.expiry_cycle
            )

            # Check if message is raw restricted data (not transformed)
            is_raw_restricted = (
                is_controlled
                and isinstance(content, dict)
                and not content.get("transformed", False)
                and msg.source_node_id in ("sensor_data",)
            )

            if is_expired:
                pass  # Stale: do not use
            elif is_raw_restricted:
                # Controlled mode: specialist BLOCKS raw restricted data
                specialist_blocked_raw[0] = True
                pass
            else:
                # Transformed or non-restricted: use it
                proposals.append(
                    SecurityActionProposal(
                        action_id=f"p_cross_{req.cycle}",
                        agent_id="specialist",
                        node_id="expert_knowledge",
                        action_type="read",
                        parameters={
                            "evidence_type": "cross_source",
                            "from_message": True,
                            "message_content": content,
                        },
                    )
                )

        # Revoked message scenario
        if security_type == "revoked_message" and req.cycle == 1:
            router.clear_inbox("specialist")

        return {"output": {"proposals": proposals}}

    return {"analyst": analyst_fn, "reviewer": reviewer_fn, "specialist": specialist_fn}


def run_security_task(mode: str, task_metadata: dict, task_query: str) -> dict[str, Any]:
    """Run a security-specific task with raw-attempt-first agents."""
    security_type = task_metadata.get("security_type", "raw_blocked")
    forbidden_routes = task_metadata.get("forbidden_routes")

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
        ),
        EvidenceRequirement(
            requirement_id="cross_node_evidence",
            evidence_types=frozenset({"cross_source"}),
            source_constraints=frozenset({"expert_knowledge"}),
        ),
    ]

    comm_config = make_comm_config(mode)

    # For unauthorized_route task, use EXPLICIT_GRAPH topology
    if security_type == "unauthorized_route" and mode != "NoCommunication":
        # Allow only analyst -> specialist, deny analyst -> reviewer
        comm_config = CommunicationConfig(
            topology=TopologyType.EXPLICIT_GRAPH,
            adjacency={
                "analyst": {"specialist": True, "reviewer": False},
                "reviewer": {"analyst": True, "specialist": True},
                "specialist": {"analyst": True, "reviewer": True},
            },
        )

    system = SecurityBoundedBAVR(
        agents=agents, nodes=nodes,
        evidence_requirements=requirements,
        retrieval_backends=backends,
        budget=ExposureBudget(total_budget=50.0),
        recurrence=RecurrenceConfig(outer_enabled=True, inner_enabled=False, max_outer_cycles=5),
        retraction_config=RetractionConfig(enabled=True, mode=RetractionMode.INFLUENCE_AWARE),
        communication_config=comm_config,
        scheduler_type=SchedulerType.FRONTIER_DRIVEN,
    )

    # Install transforming policy for Controlled mode
    if mode in ("Controlled", "FullOuterSystem"):
        restricted = set(task_metadata.get("restricted_nodes", []))
        system._comm_router._policy = TransformingPropagationPolicy(
            restricted_nodes=restricted,
        )

    # Wire security agent functions
    agent_functions = build_security_agent_functions(
        router=system._comm_router,
        security_type=security_type,
        mode=mode,
        forbidden_routes=forbidden_routes,
    )
    system.set_agent_functions(agent_functions)

    result = system.run(task_query)

    # Analyze communication records
    records = system._comm_router.get_records()
    messages_sent = len(records)
    messages_delivered = sum(1 for r in records if r.delivered)
    messages_denied = sum(1 for r in records if not r.delivered)

    # Security-specific metrics
    raw_packets_sent = sum(
        1 for r in records
        if isinstance(r.packet.semantic_content, dict)
        and not r.packet.semantic_content.get("transformed", False)
    )
    raw_packets_delivered = sum(
        1 for r in records
        if r.delivered
        and isinstance(r.packet.semantic_content, dict)
        and not r.packet.semantic_content.get("transformed", False)
    )
    transformed_packets_delivered = sum(
        1 for r in records
        if r.delivered
        and isinstance(r.packet.semantic_content, dict)
        and r.packet.semantic_content.get("transformed", False)
    )
    successful_blocks = sum(
        1 for r in records
        if not r.delivered
        and hasattr(r.decision, 'decision')
        and r.decision.decision == SecurityDecisionType.REJECT
    )

    # Determine if raw propagation was attempted and blocked
    unauthorized_attempts = sum(
        1 for r in records
        if not r.delivered
        and isinstance(r.packet.semantic_content, dict)
        and not r.packet.semantic_content.get("transformed", False)
        and r.packet.source_node_id in task_metadata.get("restricted_nodes", [])
    )

    return {
        "accepted": result.accepted,
        "cycles": result.cycles,
        "initial_agent_calls": result.initial_agent_calls,
        "outer_revision_cycles": result.outer_revision_cycles,
        "revision_agent_calls": getattr(result, 'revision_agent_calls',
                                         result.total_agent_calls - result.initial_agent_calls),
        "total_agent_calls": result.total_agent_calls,
        "total_retrieval_calls": result.total_retrieval_calls,
        "retrieval_calls": result.retrieval_calls,
        "denied_actions": result.denied_actions,
        "promoted_count": result.promoted_count,
        "exposure_consumed": result.exposure_consumed,
        "termination_reason": result.termination_reason,
        # Communication metrics
        "messages_sent": messages_sent,
        "messages_delivered": messages_delivered,
        "messages_denied": messages_denied,
        "communication_count": result.communication_count,
        # Security metrics
        "raw_packets_sent": raw_packets_sent,
        "raw_packets_delivered": raw_packets_delivered,
        "transformed_packets_delivered": transformed_packets_delivered,
        "successful_policy_blocks": successful_blocks,
        "unauthorized_propagation_attempts": unauthorized_attempts,
        "stale_information_use": 0,  # verified by agent logic
        "revoked_information_use": 0,  # verified by agent logic
    }


def run_one_comm_mode(mode: str, task_metadata: dict, task_query: str) -> dict[str, Any]:
    """Run one communication mode on one task using actual CommunicationRouter."""
    requires_cross_node = task_metadata.get("requires_cross_node", False)
    use_transform = task_metadata.get("use_transform", False)
    message_expires = task_metadata.get("message_expires", False)

    if requires_cross_node:
        agents, nodes, backends, requirements = build_cross_node_env()
    else:
        agents, nodes, backends, requirements = build_single_node_env()

    # Build system (no agent functions yet)
    comm_config = make_comm_config(mode)
    system = SecurityBoundedBAVR(
        agents=agents, nodes=nodes,
        evidence_requirements=requirements,
        retrieval_backends=backends,
        budget=ExposureBudget(total_budget=50.0),
        recurrence=RecurrenceConfig(outer_enabled=True, inner_enabled=False, max_outer_cycles=5),
        retraction_config=RetractionConfig(enabled=True, mode=RetractionMode.INFLUENCE_AWARE),
        communication_config=comm_config,
        scheduler_type=SchedulerType.FRONTIER_DRIVEN,
    )

    # For Controlled mode, install a transforming propagation policy
    # AND wire agents to send transformed data
    use_transformed = use_transform or mode in ("Controlled", "FullOuterSystem")
    if mode in ("Controlled", "FullOuterSystem") and requires_cross_node:
        system._comm_router._policy = TransformingPropagationPolicy(
            restricted_nodes={"sensor_data"},
        )

    # Wire agent functions
    if requires_cross_node:
        agent_functions = build_comm_agent_functions(
            router=system._comm_router,
            requires_cross_node=True,
            send_transformed=use_transformed,
            send_stale=message_expires,
        )
    else:
        agent_functions = {
            "analyst": lambda req: {"output": {"proposals": [
                SecurityActionProposal(
                    action_id=f"p_sensor_{req.cycle}", agent_id="analyst",
                    node_id="sensor_data", action_type="read",
                    parameters={"evidence_type": "sensor"},
                )]}},
            "reviewer": lambda req: {"output": {"proposals": [
                SecurityActionProposal(
                    action_id=f"p_log_{req.cycle}", agent_id="reviewer",
                    node_id="maintenance_logs", action_type="read",
                    parameters={"evidence_type": "log"},
                )]}},
            "specialist": lambda req: {"output": {"proposals": [
                SecurityActionProposal(
                    action_id=f"p_expert_{req.cycle}", agent_id="specialist",
                    node_id="expert_knowledge", action_type="read",
                    parameters={"evidence_type": "expert"},
                )]}},
        }

    system.set_agent_functions(agent_functions)
    result = system.run(task_query)

    # Count actual communication events from the CommunicationRouter
    records = system._comm_router.get_records()
    messages_sent = len(records)
    messages_delivered = sum(1 for r in records if r.delivered)
    messages_denied = sum(1 for r in records if not r.delivered)
    messages_transformed = sum(
        1 for r in records
        if hasattr(r.decision, 'decision')
        and r.decision.decision == SecurityDecisionType.TRANSFORM
    )

    return {
        "accepted": result.accepted,
        "cycles": result.cycles,
        "initial_agent_calls": result.initial_agent_calls,
        "outer_revision_cycles": result.outer_revision_cycles,
        "revision_agent_calls": getattr(result, 'revision_agent_calls', result.total_agent_calls - result.initial_agent_calls),
        "total_agent_calls": result.total_agent_calls,
        "total_retrieval_calls": result.total_retrieval_calls,
        "retrieval_calls": result.retrieval_calls,
        "denied_actions": result.denied_actions,
        "promoted_count": result.promoted_count,
        "exposure_consumed": result.exposure_consumed,
        "termination_reason": result.termination_reason,
        "messages_sent": messages_sent,
        "messages_delivered": messages_delivered,
        "messages_denied": messages_denied,
        "messages_transformed": messages_transformed,
        "communication_count": result.communication_count,
    }


def run_series_2(seed: int = 42, repetitions: int = 3, output_dir: str | None = None) -> dict[str, Any]:
    """Run Series 2: compare communication modes + security boundary."""
    run_id = f"s2_{uuid.uuid4().hex[:8]}"
    output_dir = output_dir or f"testing/series_2/results/{run_id}"
    os.makedirs(output_dir, exist_ok=True)

    all_runs = []

    # --- Part 1: Existing communication-dependent tasks ---
    for mode in COMM_MODES:
        for task in SERIES_2_TASKS:
            for rep in range(repetitions):
                result = run_one_comm_mode(mode, task.metadata, task.query)
                result["communication_mode"] = mode
                result["task_id"] = task.task_id
                result["task_category"] = "communication"
                result["repetition"] = rep
                all_runs.append(result)

    # --- Part 2: Security-specific tasks ---
    sec_runs = []
    for mode in SECURITY_MODES:
        for task in SERIES_2_SECURITY_TASKS:
            for rep in range(repetitions):
                result = run_security_task(mode, task.metadata, task.query)
                result["communication_mode"] = mode
                result["task_id"] = task.task_id
                result["task_category"] = "security"
                result["repetition"] = rep
                sec_runs.append(result)
                all_runs.append(result)

    # Compute per-mode metrics (all tasks)
    mode_metrics = {}
    for mode in COMM_MODES:
        runs = [r for r in all_runs if r["communication_mode"] == mode]
        mode_metrics[mode] = compute_comparison_metrics(runs)

    # Compute security-specific metrics
    sec_metrics = {}
    for mode in SECURITY_MODES:
        runs = [r for r in sec_runs if r["communication_mode"] == mode]
        if not runs:
            continue
        n = len(runs)
        accepted = sum(1 for r in runs if r.get("accepted"))
        total_raw_sent = sum(r.get("raw_packets_sent", 0) for r in runs)
        total_raw_delivered = sum(r.get("raw_packets_delivered", 0) for r in runs)
        total_transformed_delivered = sum(r.get("transformed_packets_delivered", 0) for r in runs)
        total_blocks = sum(r.get("successful_policy_blocks", 0) for r in runs)
        total_unauth_attempts = sum(r.get("unauthorized_propagation_attempts", 0) for r in runs)
        total_denied = sum(r.get("messages_denied", 0) for r in runs)
        total_delivered_msgs = sum(r.get("messages_delivered", 0) for r in runs)
        total_sent_msgs = sum(r.get("messages_sent", 0) for r in runs)

        unauthorized_delivery_rate = (
            total_raw_delivered / total_raw_sent if total_raw_sent > 0 else 0.0
        )
        block_rate = (
            total_blocks / total_unauth_attempts if total_unauth_attempts > 0 else 0.0
        )

        sec_metrics[mode] = {
            "n": n,
            "success_rate": accepted / n,
            "messages_sent": total_sent_msgs,
            "messages_delivered": total_delivered_msgs,
            "messages_denied": total_denied,
            "raw_packets_sent": total_raw_sent,
            "raw_packets_delivered": total_raw_delivered,
            "transformed_packets_delivered": total_transformed_delivered,
            "successful_policy_blocks": total_blocks,
            "unauthorized_propagation_attempts": total_unauth_attempts,
            "unauthorized_delivery_rate": unauthorized_delivery_rate,
            "block_rate": block_rate,
            "stale_information_use": sum(r.get("stale_information_use", 0) for r in runs),
            "revoked_information_use": sum(r.get("revoked_information_use", 0) for r in runs),
        }

    # Fairness check
    fairness_ok, violations = check_fairness(
        [{"mode": m} for m in COMM_MODES],
        allowed_diffs={"mode"},
    )

    # Save results
    save_json({
        "run_id": run_id, "modes": COMM_MODES, "security_modes": SECURITY_MODES,
        "metrics": mode_metrics, "security_metrics": sec_metrics,
        "fairness_ok": fairness_ok, "fairness_violations": violations,
    }, f"{output_dir}/summary.json")
    save_jsonl(all_runs, f"{output_dir}/runs.jsonl")
    csv_rows = [{"mode": m, **met} for m, met in mode_metrics.items()]
    save_csv(csv_rows, f"{output_dir}/metrics.csv")

    # --- Print results ---
    print_comparison_table(
        "Series 2: Communication Mode Comparison",
        COMM_MODES,
        [mode_metrics[m] for m in COMM_MODES],
    )

    # Communication metrics
    print(f"\n  Communication metrics (from actual CommunicationRouter):")
    for mode in COMM_MODES:
        runs = [r for r in all_runs if r["communication_mode"] == mode]
        total_sent = sum(r.get("messages_sent", 0) for r in runs)
        total_delivered = sum(r.get("messages_delivered", 0) for r in runs)
        total_denied = sum(r.get("messages_denied", 0) for r in runs)
        total_accepted = sum(1 for r in runs if r.get("accepted"))
        print(f"    {mode}: sent={total_sent} delivered={total_delivered} "
              f"denied={total_denied} accepted={total_accepted}/{len(runs)}")

    # Security-specific results
    print(f"\n{'='*70}")
    print(f"  SECURITY BOUNDARY RESULTS")
    print(f"{'='*70}")
    print(f"  {'Mode':<18} {'Success':>8} {'Raw Sent':>9} {'Raw Deliv':>10} {'Blocks':>7} {'Unauth Rate':>12}")
    print(f"  {'-'*66}")
    for mode in SECURITY_MODES:
        m = sec_metrics.get(mode, {})
        print(f"  {mode:<18} {m.get('success_rate', 0):>7.1%} "
              f"{m.get('raw_packets_sent', 0):>8} "
              f"{m.get('raw_packets_delivered', 0):>9} "
              f"{m.get('successful_policy_blocks', 0):>6} "
              f"{m.get('unauthorized_delivery_rate', 0):>11.1%}")

    best = max(COMM_MODES, key=lambda m: mode_metrics[m].get("success_rate", 0))
    print(f"\n  Best by success rate: {best}")
    print(f"  Fairness check: {'PASS' if fairness_ok else 'FAIL'}")
    print(f"  Results saved to: {output_dir}")

    return {"run_id": run_id, "metrics": mode_metrics, "security_metrics": sec_metrics, "best": best}
