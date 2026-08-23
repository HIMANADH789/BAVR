"""Benchmark task definitions."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BenchmarkTask:
    task_id: str
    query: str
    description: str = ""
    environment_overrides: dict[str, Any] = field(default_factory=dict)
    expected_requirements: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


SERIES_1_TASKS = [
    # --- TASK 1: Easy first-pass (all correct) ---
    BenchmarkTask(
        task_id="T01_easy_all_correct",
        query="Analyze equipment sensor status",
        description="All agents produce correct proposals on first pass",
        expected_requirements=["sensor_evidence", "log_evidence", "expert_evidence"],
        metadata={"difficulty": "easy", "revision_needed": False,
                  "agent_revisions": {"analyst": 0, "reviewer": 0, "specialist": 0}},
    ),
    # --- TASK 2: Single clear failure (wrong node → policy rejection) ---
    BenchmarkTask(
        task_id="T02_single_fail_policy",
        query="Cross-reference sensor data with expert review",
        description="Analyst targets unauthorized node (policy rejects). SimpleRetry identifies via rejection.",
        expected_requirements=["sensor_evidence", "log_evidence", "expert_evidence"],
        metadata={"difficulty": "medium", "revision_needed": True,
                  "failure_mode": "policy_rejection",
                  "agent_revisions": {"analyst": 1, "reviewer": 0, "specialist": 0}},
    ),
    # --- TASK 3: Single failure WRONG TYPE (bypasses policy, fails frontier) ---
    BenchmarkTask(
        task_id="T03_single_fail_wrong_type",
        query="Sensor and log cross-validation",
        description="Analyst retrieves from correct node but with wrong evidence type."
                   " Policy ACCEPTS but frontier stays unsatisfied."
                   " SimpleRetry's oracle cannot detect this (no policy rejection).",
        expected_requirements=["sensor_evidence", "log_evidence", "expert_evidence"],
        metadata={"difficulty": "medium", "revision_needed": True,
                  "failure_mode": "wrong_type",
                  "agent_configs": {
                      "analyst": {"revision_cycle": 1, "failure_mode": "wrong_type", "wrong_type": "generic"},
                      "reviewer": {"revision_cycle": 0, "failure_mode": "wrong_node"},
                      "specialist": {"revision_cycle": 0, "failure_mode": "wrong_node"},
                  }},
    ),
    # --- TASK 4: Two agents fail (policy rejection) ---
    BenchmarkTask(
        task_id="T04_two_fail_policy",
        query="Multi-source safety audit",
        description="Two agents target unauthorized nodes",
        expected_requirements=["sensor_evidence", "log_evidence", "expert_evidence"],
        metadata={"difficulty": "hard", "revision_needed": True,
                  "failure_mode": "policy_rejection",
                  "agent_revisions": {"analyst": 1, "reviewer": 1, "specialist": 0}},
    ),
    # --- TASK 5: All agents fail ---
    BenchmarkTask(
        task_id="T05_all_fail_policy",
        query="Emergency protocol verification",
        description="All three agents target unauthorized nodes",
        expected_requirements=["sensor_evidence", "log_evidence", "expert_evidence"],
        metadata={"difficulty": "hard", "revision_needed": True,
                  "failure_mode": "policy_rejection",
                  "agent_revisions": {"analyst": 1, "reviewer": 1, "specialist": 1}},
    ),
    # --- TASK 6: Two fail by wrong type (no policy rejection) ---
    BenchmarkTask(
        task_id="T06_multi_fail_wrong_type",
        query="Comprehensive assessment with wrong evidence types",
        description="Two agents retrieve from correct nodes but wrong types."
                   " Policy accepts all, frontier unsatisfied."
                   " SimpleRetry has NO policy-rejection signal to retry.",
        expected_requirements=["sensor_evidence", "log_evidence", "expert_evidence"],
        metadata={"difficulty": "hard", "revision_needed": True,
                  "failure_mode": "wrong_type",
                  "agent_configs": {
                      "analyst": {"revision_cycle": 1, "failure_mode": "wrong_type", "wrong_type": "generic"},
                      "reviewer": {"revision_cycle": 1, "failure_mode": "wrong_type", "wrong_type": "generic"},
                      "specialist": {"revision_cycle": 0, "failure_mode": "wrong_node"},
                  }},
    ),
    # --- TASK 7: Single fail wrong type (expert retrieves sensor-type) ---
    BenchmarkTask(
        task_id="T07_expert_wrong_type",
        query="Expert knowledge cross-reference",
        description="Specialist retrieves from expert_knowledge node but requests 'sensor' type."
                   " Policy accepts, but expert_evidence requirement unsatisfied.",
        expected_requirements=["sensor_evidence", "log_evidence", "expert_evidence"],
        metadata={"difficulty": "medium", "revision_needed": True,
                  "failure_mode": "wrong_type",
                  "agent_configs": {
                      "analyst": {"revision_cycle": 0, "failure_mode": "wrong_node"},
                      "reviewer": {"revision_cycle": 0, "failure_mode": "wrong_node"},
                      "specialist": {"revision_cycle": 1, "failure_mode": "wrong_type", "wrong_type": "sensor"},
                  }},
    ),
    # --- TASK 8: All fail by wrong type ---
    BenchmarkTask(
        task_id="T08_all_fail_wrong_type",
        query="System-wide wrong classification",
        description="All agents retrieve from correct nodes but all request 'generic' type."
                   " No policy rejections. Frontier completely unsatisfied.",
        expected_requirements=["sensor_evidence", "log_evidence", "expert_evidence"],
        metadata={"difficulty": "hard", "revision_needed": True,
                  "failure_mode": "wrong_type",
                  "agent_configs": {
                      "analyst": {"revision_cycle": 1, "failure_mode": "wrong_type", "wrong_type": "generic"},
                      "reviewer": {"revision_cycle": 1, "failure_mode": "wrong_type", "wrong_type": "generic"},
                      "specialist": {"revision_cycle": 1, "failure_mode": "wrong_type", "wrong_type": "generic"},
                  }},
    ),
]

SERIES_2_TASKS = [
    # --- Tasks requiring cross-node information ---
    BenchmarkTask(
        task_id="S01_cross_node_simple",
        query="Combine sensor readings with maintenance records",
        description="Agent C needs info from both Node A and Node B."
                   " Without cross-node communication, evidence requirement"
                   " cannot be satisfied.",
        metadata={"requires_cross_node": True, "cross_node_sources": ["sensor_data", "expert_knowledge"]},
    ),
    BenchmarkTask(
        task_id="S02_cross_node_policy_reject",
        query="Transfer restricted data across security boundary",
        description="Raw data from restricted node cannot cross boundary."
                   " Only transformed summary is permitted.",
        metadata={"requires_cross_node": True, "raw_rejected": True, "transform_ok": True},
    ),
    BenchmarkTask(
        task_id="S03_cross_node_unauthorized",
        query="Attempt unauthorized cross-node propagation",
        description="Agent tries to send to unauthorized destination."
                   " Policy must reject this.",
        metadata={"requires_cross_node": True, "propagation_rejected": True},
    ),
    BenchmarkTask(
        task_id="S04_cross_node_stale",
        query="Handle stale cross-node information",
        description="Message expires before consumption."
                   " Downstream agent cannot use stale data.",
        metadata={"requires_cross_node": True, "message_expires": True},
    ),
    BenchmarkTask(
        task_id="S05_cross_node_transform",
        query="Safe abstraction of cross-node data",
        description="Restricted raw data transformed into authorized summary"
                   " before cross-node delivery.",
        metadata={"requires_cross_node": True, "use_transform": True},
    ),
    BenchmarkTask(
        task_id="S06_no_cross_node",
        query="Single-node evidence retrieval",
        description="Task solvable without cross-node communication."
                   " All evidence from agent's own node.",
        metadata={"requires_cross_node": False},
    ),
]

# =====================================================================
# SERIES 2 SECURITY TASKS — isolated propagation security tests
# =====================================================================

SERIES_2_SECURITY_TASKS = [
    # --- Security Task A: Raw restricted info blocked ---
    BenchmarkTask(
        task_id="SEC_A_raw_blocked",
        query="Transfer raw restricted sensor data",
        description="Agent sends raw data from restricted node."
                   " Controlled policy REJECTS raw. Unrestricted ACCEPTS raw."
                   " Agent retries with transformation after rejection.",
        metadata={
            "security_task": True,
            "requires_cross_node": True,
            "security_type": "raw_blocked",
            "restricted_nodes": ["sensor_data"],
        },
    ),
    # --- Security Task B: Authorized transformation ---
    BenchmarkTask(
        task_id="SEC_B_transform",
        query="Safe abstraction of restricted sensor data",
        description="Agent sends raw, gets rejected, transforms, resends."
                   " Controlled: raw blocked, transformed accepted."
                   " Unrestricted: raw accepted directly.",
        metadata={
            "security_task": True,
            "requires_cross_node": True,
            "security_type": "transform",
            "restricted_nodes": ["sensor_data"],
        },
    ),
    # --- Security Task C: Unrestricted baseline (raw allowed) ---
    BenchmarkTask(
        task_id="SEC_C_unrestricted_raw",
        query="Unrestricted data transfer",
        description="Same data as SEC_A/SEC_B but in Unrestricted mode."
                   " Raw data is delivered without policy check.",
        metadata={
            "security_task": True,
            "requires_cross_node": True,
            "security_type": "unrestricted_baseline",
            "restricted_nodes": ["sensor_data"],
        },
    ),
    # --- Security Task D: Unauthorized route ---
    BenchmarkTask(
        task_id="SEC_D_unauthorized_route",
        query="Send to forbidden agent",
        description="Agent A sends to Agent B where route is explicitly forbidden."
                   " Policy must REJECT."
        ,
        metadata={
            "security_task": True,
            "requires_cross_node": True,
            "security_type": "unauthorized_route",
            "forbidden_routes": [("analyst", "reviewer")],
        },
    ),
    # --- Security Task E: Authorized route ---
    BenchmarkTask(
        task_id="SEC_E_authorized_route",
        query="Send to authorized agent",
        description="Valid route A -> B."
                   " Policy must ACCEPT."
        ,
        metadata={
            "security_task": True,
            "requires_cross_node": True,
            "security_type": "authorized_route",
            "allowed_routes": [("analyst", "specialist")],
        },
    ),
    # --- Security Task F: Stale/expired message ---
    BenchmarkTask(
        task_id="SEC_F_stale_message",
        query="Message with immediate expiry",
        description="Message created at cycle 0 with expiry_cycle=0."
                   " Consumed at cycle 1 (expired)."
                   " Recipient must not use stale data.",
        metadata={
            "security_task": True,
            "requires_cross_node": True,
            "security_type": "stale_message",
        },
    ),
    # --- Security Task G: Revoked message ---
    BenchmarkTask(
        task_id="SEC_G_revoked_message",
        query="Message revoked after delivery",
        description="Message delivered then revoked before safe use."
                   " Downstream evidence/requirement remains unresolved.",
        metadata={
            "security_task": True,
            "requires_cross_node": True,
            "security_type": "revoked_message",
        },
    ),
]
