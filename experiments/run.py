"""Main experiment runner CLI.

Handles:
- Pilot and full experiment modes
- Real, mock, and stochastic_mock LLM modes
- Per-provider rate limiters
- Checkpointing and resumption
- Background detach with persistent logs
- All baselines B0–B7 with unified interface
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Ensure repo root is on sys.path for sibling-package imports
# ---------------------------------------------------------------------------
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
# Also add the bavr package root so 'from bavr import BAVR' works
_BAVR_PKG = str(Path(_REPO_ROOT) / "bavr")
if _BAVR_PKG not in sys.path:
    sys.path.insert(0, _BAVR_PKG)

# Load .env file if present (does not override existing env vars)
try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv(Path(_REPO_ROOT) / ".env")
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Provider-specific rate limiter factory
# ---------------------------------------------------------------------------
from bavr_agents.backends.rate_limit import ProviderRateLimiter, provider_rate_policy


def _make_limiter_factory():
    """Return a function that creates a per-provider limiter."""
    _limiters: dict[str, ProviderRateLimiter] = {}

    def factory(provider: str = "groq") -> ProviderRateLimiter:
        if provider not in _limiters:
            policy = provider_rate_policy(provider)
            _limiters[provider] = ProviderRateLimiter(policy=policy, provider=provider)
        return _limiters[provider]

    return factory


# ---------------------------------------------------------------------------
# NEXORA data loading
# ---------------------------------------------------------------------------
def load_data(scale: str = "small", seed: int = 42):
    from security_bounded_bavr.simulation.generator import GeneratorConfig, NexoraDataGenerator
    config = GeneratorConfig(seed=seed, scale=scale, number_of_records=30, number_of_documents=10, number_of_events=20)
    gen = NexoraDataGenerator(config)
    items, tasks = gen.generate()
    return items, tasks


# ---------------------------------------------------------------------------
# Build the 7 NEXORA domain LLM agents with per-provider backends
# ---------------------------------------------------------------------------
def build_nexora_agents(agent_ids: list[str], limiter_factory):
    from bavr_agents.backends.providers import backend_from_env
    from experiments.domain_agents import build_domain_agents

    mode = os.getenv("LLM_MODE", "mock").strip().lower()
    is_real = (mode == "real")

    backends = {}
    for aid in agent_ids:
        # Determine provider for this agent based on assignment mode
        assign_mode = os.getenv("AGENT_ASSIGNMENT_MODE", "homogeneous").strip().lower()
        env_id = aid.upper().replace("-", "_")
        assigned_provider = None
        assigned_model = None

        if assign_mode != "homogeneous":
            assigned_provider = os.getenv(f"AGENT_PROVIDER_{env_id}")
        if assign_mode == "heterogeneous":
            assigned_model = os.getenv(f"AGENT_MODEL_{env_id}")

        # Default provider if none specified (only matters for real mode)
        # Priority: LLM_PROVIDER env > openrouter > groq > gemini
        if is_real and not assigned_provider:
            llm_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
            if llm_provider in ("groq", "gemini", "google", "openrouter"):
                assigned_provider = llm_provider
            elif os.getenv("OPEN_ROUTER_API_KEY"):
                assigned_provider = "openrouter"
            elif os.getenv("GROQ_API_KEY"):
                assigned_provider = "groq"
            elif os.getenv("GOOGLE_API_KEY"):
                assigned_provider = "gemini"
            else:
                raise ValueError(f"No provider key available for agent {aid}")

        limiter = limiter_factory(assigned_provider or "groq")
        backends[aid] = backend_from_env(
            provider=assigned_provider,
            model=assigned_model,
            limiter=limiter,
        )

    return build_domain_agents(backends)


# ---------------------------------------------------------------------------
# Build shared environment for all baselines
# ---------------------------------------------------------------------------
def build_shared_env(items, tasks, agent_ids, limiter_factory):
    from security_bounded_bavr.simulation.retrieval import HybridRetriever, LexicalRetriever, DenseRetriever
    from security_bounded_bavr.security.budget import ExposureBudget
    from security_bounded_bavr.evidence.types import EvidenceRequirement
    from security_bounded_bavr.nodes.types import NodeConfig

    # Build domain agents
    agents = build_nexora_agents(agent_ids, limiter_factory)

    # Build retrievers keyed by node_id (baselines look up by proposal.node_id)
    # Each node gets a HybridRetriever wrapped in a RetrievalBackend adapter
    from security_bounded_bavr.nodes.node import RetrievalBackend as _RB

    class _RetrieverAdapter(_RB):
        """Adapts HybridRetriever to both RetrievalBackend.retrieve() and direct .search()."""
        def __init__(self, hybrid: HybridRetriever):
            self._hybrid = hybrid

        def retrieve(self, node_id, operation, query, filters=None):
            allowed = {node_id}
            results = self._hybrid.search(str(query), top_k=10, allowed_nodes=allowed)
            return [{
                "item_id": r.item_id,
                "node_id": r.node_id,
                "score": r.score,
                "source_type": r.source_type,
                "provenance": r.provenance,
                "text": getattr(r, "text", ""),
            } for r in results]

        def search(self, query, top_k=5, allowed_nodes=None):
            """Direct search interface for B1/B2 baselines."""
            return self._hybrid.search(query, top_k=top_k, allowed_nodes=allowed_nodes)

    node_ids = ["finance", "hr", "engineering", "sales", "legal", "security"]
    # Shared hybrid retriever instance for all nodes
    _shared_hybrid = HybridRetriever(items)
    retrievers = {nid: _RetrieverAdapter(_shared_hybrid) for nid in node_ids}
    # Also keep type-keyed retrievers for B1/B2
    retrievers["hybrid"] = _RetrieverAdapter(_shared_hybrid)
    retrievers["lexical"] = _RetrieverAdapter(HybridRetriever(items))
    retrievers["dense"] = _RetrieverAdapter(HybridRetriever(items))

    # Build nodes (one per domain)
    nodes = [NodeConfig(node_id=nid) for nid in node_ids]

    # Agent configs for SecurityBoundedBAVR
    from security_bounded_bavr.agents import SecurityAgentConfig
    agent_configs = []
    role_map = {
        "finance_agent": ("finance", "Finance Analyst"),
        "hr_agent": ("hr", "HR Specialist"),
        "engineering_agent": ("engineering", "Engineering Lead"),
        "sales_agent": ("sales", "Sales Director"),
        "legal_agent": ("legal", "Legal Counsel"),
        "security_agent": ("security", "Security Officer"),
        "synthesis_agent": ("synthesis", "Synthesis Coordinator"),
    }
    for aid in agent_ids:
        node_id, role = role_map.get(aid, (aid.replace("_agent", ""), "Analyst"))
        agent_configs.append(SecurityAgentConfig(agent_id=aid, node_id=node_id, role=role))

    # Evidence requirements
    requirements = [
        EvidenceRequirement(requirement_id="req_finance", source_constraints={"finance"}),
        EvidenceRequirement(requirement_id="req_hr", source_constraints={"hr"}),
        EvidenceRequirement(requirement_id="req_engineering", source_constraints={"engineering"}),
        EvidenceRequirement(requirement_id="req_sales", source_constraints={"sales"}),
        EvidenceRequirement(requirement_id="req_legal", source_constraints={"legal"}),
        EvidenceRequirement(requirement_id="req_security", source_constraints={"security"}),
    ]

    budget = ExposureBudget(total_budget=200.0)

    # Agent dict for B1/B2 style baselines
    agent_dict = {a.agent_id: a for a in agents}
    synthesis_agent = agent_dict.get("synthesis_agent")

    return {
        "agents": agents,
        "agent_configs": agent_configs,
        "agent_dict": agent_dict,
        "synthesis_agent": synthesis_agent,
        "nodes": nodes,
        "node_ids": node_ids,
        "retrievers": retrievers,
        "requirements": requirements,
        "budget": budget,
    }


# ---------------------------------------------------------------------------
# Build the BAVR engine (needed for B6)
# ---------------------------------------------------------------------------
def build_bavr_engine():
    from bavr import BAVR, ProtocolResult, Discrepancy
    from bavr.protocol import DeterministicProtocol, DifferentiableProtocolMixin
    from bavr.propagation import AttentionStatePropagator
    from bavr.discrepancy import MLPDiscrepancyEncoder
    from bavr.attribution import GradientResponsibilityAttributor
    from bavr.correction import BidirectionalCorrectionTransport, GatedStateCorrector, WeightedCorrectionInjector
    from bavr.control import MaxStepStoppingController
    import torch

    class _AcceptProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
        def evaluate(self, hidden):
            return ProtocolResult(True, Discrepancy(torch.zeros(1)))
        def differentiable_objective(self, hidden):
            return torch.zeros(())

    protocol = _AcceptProtocol()
    bavr_engine = BAVR(
        propagator=AttentionStatePropagator(8, num_heads=2),
        protocol=protocol,
        discrepancy_encoder=MLPDiscrepancyEncoder(1, 8, 8),
        attributor=GradientResponsibilityAttributor(protocol),
        injector=WeightedCorrectionInjector(8, 8),
        transporter=BidirectionalCorrectionTransport(8, num_steps=1),
        corrector=GatedStateCorrector(8, 8),
        stopping_controller=MaxStepStoppingController(max_steps=2),
    )

    def state_encoder(agent_results):
        return torch.zeros((len(agent_results), 8))

    return bavr_engine, state_encoder


# ---------------------------------------------------------------------------
# Build system_kwargs used by SecurityBoundedBAVR-based baselines (B5, B6, B7)
# ---------------------------------------------------------------------------
def build_security_bounded_kwargs(env, bavr_engine=None, state_encoder=None):
    from security_bounded_bavr.core.types import RecurrenceConfig, InnerExecutionMode

    recurrence = RecurrenceConfig(
        outer_enabled=True,
        inner_enabled=(bavr_engine is not None),
        max_outer_cycles=10,
        inner_execution_mode=InnerExecutionMode.PER_OUTER_CYCLE if bavr_engine else InnerExecutionMode.DISABLED,
    )

    # Build agent_functions from domain agents that return SecurityActionProposal instances
    from security_bounded_bavr.core.types import SecurityActionProposal as SAP
    import uuid as _uuid
    agent_functions = {}
    for aid, agent in env["agent_dict"].items():
        def make_fn(a, _aid=aid):
            def fn(req):
                result = a.act(req)
                state = result.state
                # state may be a dict from DomainLLMAgent.parse_result
                if isinstance(state, str):
                    import re as _re, json as _json
                    try:
                        match = _re.search(r"```(?:json)?\\s*(.*?)\\s*```", state, _re.DOTALL)
                        if match:
                            state = _json.loads(match.group(1))
                        else:
                            start = state.find("{")
                            end = state.rfind("}")
                            if start != -1 and end > -1 and end > start:
                                state = _json.loads(state[start:end+1])
                            else:
                                state = {}
                    except Exception:
                        state = {}
                if not isinstance(state, dict):
                    state = {}
                # Ensure parameters and metadata are always dicts
                params = state.get("parameters", {})
                if not isinstance(params, dict):
                    params = {}
                meta = state.get("metadata", {})
                if not isinstance(meta, dict):
                    meta = {}
                # Ensure query is always set in parameters (used by SecurityBoundedBAVR retrieval)
                if "query" not in params or not params["query"]:
                    params["query"] = str(getattr(req, 'task', '') or '')
                # Convert to SecurityActionProposal
                proposal = SAP(
                    action_id=state.get("action_id", f"act_{_uuid.uuid4().hex[:8]}"),
                    agent_id=state.get("agent_id", _aid),
                    node_id=state.get("node_id", _aid.replace("_agent", "")),
                    action_type=state.get("action_type", "retrieve"),
                    target=state.get("target", ""),
                    parameters=params,
                    purpose=state.get("purpose", state.get("reason", "")),
                    requested_scope=state.get("requested_scope", "read"),
                    metadata=meta,
                )
                return {"output": {"proposals": [proposal]}, "state": proposal}
            return fn
        agent_functions[aid] = make_fn(agent)

    kwargs = {
        "agents": env["agent_configs"],
        "nodes": env["nodes"],
        "evidence_requirements": env["requirements"],
        "retrieval_backends": env["retrievers"],
        "budget": env["budget"],
        "agent_functions": agent_functions,
        "recurrence": recurrence,
    }

    if bavr_engine is not None:
        kwargs["bavr_engine"] = bavr_engine
    if state_encoder is not None:
        kwargs["state_encoder"] = state_encoder

    return kwargs


# ---------------------------------------------------------------------------
# Build agent_functions for deterministic baselines (B0, B3, B4)
# ---------------------------------------------------------------------------
def build_deterministic_agent_functions(env):
    """Build agent_functions that produce SecurityActionProposal instances."""
    import uuid
    from security_bounded_bavr.core.types import SecurityActionProposal as SAP
    agent_functions = {}
    for aid, agent in env["agent_dict"].items():
        def make_fn(a, agent_id):
            def fn(req):
                result = a.act(req)
                state = result.state
                if isinstance(state, str):
                    import re, json
                    try:
                        match = re.search(r"```(?:json)?\s*(.*?)\s*```", state, re.DOTALL)
                        if match:
                            state = json.loads(match.group(1))
                        else:
                            start = state.find("{")
                            end = state.rfind("}")
                            if start != -1 and end != -1 and end > start:
                                state = json.loads(state[start:end+1])
                            else:
                                state = {}
                    except Exception:
                        state = {}
                if not isinstance(state, dict):
                    state = {}
                # Ensure parameters and metadata are always dicts
                params = state.get("parameters", {})
                if not isinstance(params, dict):
                    params = {}
                meta = state.get("metadata", {})
                if not isinstance(meta, dict):
                    meta = {}
                # Ensure query is always set in parameters
                if "query" not in params or not params["query"]:
                    params["query"] = str(getattr(req, 'task', '') or '')
                proposal = SAP(
                    action_id=state.get("action_id", f"act_{uuid.uuid4().hex[:8]}"),
                    agent_id=state.get("agent_id", agent_id),
                    node_id=state.get("node_id", agent_id.replace("_agent", "")),
                    action_type=state.get("action_type", "retrieve"),
                    target=state.get("target", ""),
                    parameters=params,
                    purpose=state.get("purpose", state.get("reason", "")),
                    requested_scope=state.get("requested_scope", "read"),
                    metadata=meta,
                )
                return {"output": {"proposals": [proposal]}, "state": proposal}
            return fn
        agent_functions[aid] = make_fn(agent, aid)
    return agent_functions


# ---------------------------------------------------------------------------
# Baseline system factories
# ---------------------------------------------------------------------------
def make_B0(env):
    """Single-pass RAG."""
    from tests.baselines.single_pass.system import SinglePass
    agent_functions = build_deterministic_agent_functions(env)
    return SinglePass(
        agents=env["agents"],
        nodes=env["nodes"],
        backends=env["retrievers"],
        requirements=env["requirements"],
        budget=env["budget"],
        agent_functions=agent_functions,
    )


def make_B1(env):
    """Hybrid RAG."""
    from tests.baselines.hybrid_rag.system import HybridRAGSystem
    return HybridRAGSystem({
        "synthesis_agent": env["synthesis_agent"],
        "agents": env["agent_dict"],
        "retrieval_backends": env["retrievers"],
    })


def make_B2(env):
    """Iterative RAG."""
    from tests.baselines.iterative_rag.system import IterativeRAGSystem
    return IterativeRAGSystem({
        "synthesis_agent": env["synthesis_agent"],
        "agents": env["agent_dict"],
        "retrieval_backends": env["retrievers"],
        "max_cycles": 5,
    })


def make_B3(env):
    """Simple Retry."""
    from tests.baselines.simple_retry.system import SimpleRetry
    agent_functions = build_deterministic_agent_functions(env)
    return SimpleRetry(
        agents=env["agents"],
        nodes=env["nodes"],
        backends=env["retrievers"],
        requirements=env["requirements"],
        budget=env["budget"],
        max_cycles=5,
        agent_functions=agent_functions,
    )


def make_B4(env):
    """All-Agent Revision."""
    from tests.baselines.all_agent_revision.system import AllAgentRevision
    agent_functions = build_deterministic_agent_functions(env)
    return AllAgentRevision(
        agents=env["agents"],
        nodes=env["nodes"],
        backends=env["retrievers"],
        requirements=env["requirements"],
        budget=env["budget"],
        max_cycles=5,
        agent_functions=agent_functions,
    )


def make_B5(env):
    """Outer Recurrence (no inner BAVR)."""
    from tests.baselines.outer_recurrence.system import OuterRecurrenceSystem
    kwargs = build_security_bounded_kwargs(env)
    return OuterRecurrenceSystem(kwargs)


def make_B6(env, bavr_engine, state_encoder):
    """Outer + Inner BAVR."""
    from tests.baselines.outer_plus_bavr.system import OuterPlusBAVRSystem
    kwargs = build_security_bounded_kwargs(env, bavr_engine, state_encoder)
    return OuterPlusBAVRSystem(kwargs)


def make_B7(env):
    """Oracle Revision."""
    from tests.baselines.oracle_revision.system import OracleRevisionSystem
    kwargs = build_security_bounded_kwargs(env)
    return OracleRevisionSystem(kwargs)


# ---------------------------------------------------------------------------
# System runner (wraps BaselineSystem into NEXORASystemRunner)
# ---------------------------------------------------------------------------
def run_system(system, task, system_name):
    from experiments.nexora_runner import NEXORASystemRunner
    runner = NEXORASystemRunner(system, system_name)
    return runner.run_task(task)


# ---------------------------------------------------------------------------
# Checkpoint / status helpers
# ---------------------------------------------------------------------------
def write_status(run_dir, status_dict):
    status_path = Path(run_dir) / "status.json"
    status_dict["last_update"] = datetime.now(timezone.utc).isoformat()
    with open(status_path, "w") as f:
        json.dump(status_dict, f, indent=2)


def write_checkpoint(run_dir, checkpoint_dict):
    cp_path = Path(run_dir) / "checkpoint.json"
    with open(cp_path, "w") as f:
        json.dump(checkpoint_dict, f, indent=2)


def write_event(run_dir, event_dict):
    events_path = Path(run_dir) / "events.jsonl"
    with open(events_path, "a") as f:
        f.write(json.dumps(event_dict) + "\n")


def write_metric(run_dir, metric_dict):
    metrics_path = Path(run_dir) / "metrics.jsonl"
    with open(metrics_path, "a") as f:
        f.write(json.dumps(metric_dict) + "\n")


def load_checkpoint(run_dir):
    cp_path = Path(run_dir) / "checkpoint.json"
    if cp_path.exists():
        with open(cp_path) as f:
            return json.load(f)
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="BAVR Experiment Runner")
    parser.add_argument("--experiment", choices=["pilot", "full"], required=True)
    parser.add_argument("--mode", choices=["real", "mock", "stochastic_mock"], default="mock")
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--tasks", type=int, default=None, help="Number of tasks to run")
    parser.add_argument("--duration-seconds", type=int, default=None, help="Max duration for pilot")
    parser.add_argument("--run-id", type=str, default=None, help="Resume an existing run")
    parser.add_argument("--scale", choices=["small", "medium", "large"], default="small")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Set LLM mode in environment
    os.environ["LLM_MODE"] = args.mode
    # Increase retries and backoff for real LLM runs to handle rate limits
    if args.mode == "real":
        os.environ.setdefault("LLM_MAX_RETRIES", "5")
        os.environ.setdefault("LLM_BACKOFF_SECONDS", "5.0")

    # -----------------------------------------------------------------------
    # Background detach
    # -----------------------------------------------------------------------
    if args.background:
        import subprocess
        # Reconstruct child command: always use -m experiments.run (not sys.argv)
        child_cmd = [sys.executable, "-m", "experiments.run"]
        for a in sys.argv[1:]:
            if a == "--background":
                continue
            child_cmd.append(a)
        run_id = args.run_id or f"run_{uuid.uuid4().hex[:8]}"
        run_dir = f"runs/{run_id}"
        os.makedirs(run_dir, exist_ok=True)
        stdout_log = os.path.join(run_dir, "stdout.log")
        stderr_log = os.path.join(run_dir, "stderr.log")
        print(f"Launching in background. Logs: {stdout_log}, {stderr_log}")
        with open(stdout_log, "w") as out_f, open(stderr_log, "w") as err_f:
            if os.name == "nt":
                subprocess.Popen(
                    child_cmd,
                    cwd=os.getcwd(),
                    stdout=out_f,
                    stderr=err_f,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS,
                )
            else:
                subprocess.Popen(
                    child_cmd,
                    cwd=os.getcwd(),
                    stdout=out_f,
                    stderr=err_f,
                    start_new_session=True,
                )
        sys.exit(0)

    # -----------------------------------------------------------------------
    # Setup
    # -----------------------------------------------------------------------
    run_id = args.run_id or f"run_{uuid.uuid4().hex[:8]}"
    run_dir = f"runs/{run_id}"
    os.makedirs(run_dir, exist_ok=True)

    print(f"[{datetime.now(timezone.utc).isoformat()}] Starting run {run_id} ({args.experiment} mode={args.mode})")

    # Save config
    config_path = Path(run_dir) / "config.json"
    with open(config_path, "w") as f:
        json.dump({
            "run_id": run_id,
            "experiment": args.experiment,
            "mode": args.mode,
            "scale": args.scale,
            "seed": args.seed,
            "tasks": args.tasks,
            "duration_seconds": args.duration_seconds,
        }, f, indent=2)

    # Load NEXORA data
    items, tasks = load_data(scale=args.scale, seed=args.seed)
    print(f"Loaded {len(items)} items, {len(tasks)} tasks")

    # Limit tasks
    if args.tasks:
        tasks = tasks[:args.tasks]
    elif args.experiment == "pilot":
        tasks = tasks[:3]

    print(f"Running {len(tasks)} tasks")

    # Build shared environment
    agent_ids = [
        "finance_agent", "hr_agent", "engineering_agent",
        "sales_agent", "legal_agent", "security_agent", "synthesis_agent",
    ]
    limiter_factory = _make_limiter_factory()
    env = build_shared_env(items, tasks, agent_ids, limiter_factory)
    print(f"Built environment: {len(env['agents'])} agents, {len(env['nodes'])} nodes")

    # Build BAVR engine for B6
    bavr_engine, state_encoder = build_bavr_engine()
    print("Built BAVR engine for B6")

    # -----------------------------------------------------------------------
    # Select baselines
    # -----------------------------------------------------------------------
    if args.experiment == "pilot":
        baselines = ["B0", "B5", "B6"]
    else:
        baselines = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7"]

    baseline_factories = {
        "B0": lambda: make_B0(env),
        "B1": lambda: make_B1(env),
        "B2": lambda: make_B2(env),
        "B3": lambda: make_B3(env),
        "B4": lambda: make_B4(env),
        "B5": lambda: make_B5(env),
        "B6": lambda: make_B6(env, bavr_engine, state_encoder),
        "B7": lambda: make_B7(env),
    }

    # -----------------------------------------------------------------------
    # Check for resume
    # -----------------------------------------------------------------------
    completed_pairs = set()
    existing_results = []
    results_path = Path(run_dir) / "results.jsonl"
    if results_path.exists():
        with open(results_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    completed_pairs.add((r["task_id"], r["system"]))
                    existing_results.append(r)
        print(f"Resuming: {len(completed_pairs)} task-baseline pairs already completed")

    # -----------------------------------------------------------------------
    # Run
    # -----------------------------------------------------------------------
    total_pairs = len(tasks) * len(baselines)
    completed_count = len(completed_pairs)
    start_time = time.time()
    all_results = list(existing_results)
    call_counter = {"total": 0, "success": 0, "error": 0}

    write_status(run_dir, {
        "run_id": run_id,
        "status": "RUNNING",
        "experiment": args.experiment,
        "mode": args.mode,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "tasks_total": len(tasks),
        "tasks_completed": 0,
        "current_experiment": args.experiment.upper(),
        "provider_calls": 0,
        "estimated_completion": "calculating...",
    })

    for task in tasks:
        for b_name in baselines:
            pair_key = (task.task_id, b_name)
            if pair_key in completed_pairs:
                continue

            elapsed = time.time() - start_time
            if args.duration_seconds and elapsed >= args.duration_seconds:
                print(f"Duration limit reached ({args.duration_seconds}s). Stopping.")
                write_status(run_dir, {
                    "run_id": run_id,
                    "status": "DURATION_LIMIT",
                    "experiment": args.experiment,
                    "mode": args.mode,
                    "tasks_total": len(tasks),
                    "tasks_completed": completed_count,
                    "current_task": task.task_id,
                    "current_baseline": b_name,
                    "provider_calls": call_counter["total"],
                })
                write_checkpoint(run_dir, {
                    "completed_pairs": [list(p) for p in completed_pairs],
                    "total_completed": completed_count,
                })
                return

            # Create fresh baseline system for each task
            system = baseline_factories[b_name]()

            print(f"  [{completed_count+1}/{total_pairs}] {task.task_id} × {b_name}", end="", flush=True)
            write_status(run_dir, {
                "run_id": run_id,
                "status": "RUNNING",
                "experiment": args.experiment,
                "mode": args.mode,
                "tasks_total": len(tasks),
                "tasks_completed": completed_count,
                "current_task": task.task_id,
                "current_baseline": b_name,
                "provider_calls": call_counter["total"],
            })

            try:
                result = run_system(system, task, b_name)
                result_dict = {
                    "task_id": result.task_id,
                    "system": result.system_name,
                    "accepted": result.accepted,
                    "answer": result.answer[:500] if result.answer else "",
                    "duration": round(result.duration_seconds, 3),
                    "agent_calls": result.agent_calls,
                    "retrieval_calls": result.retrieval_calls,
                    "security_violations": result.security_violations,
                    "cycles": result.cycles,
                    "error": result.error,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                call_counter["total"] += result.agent_calls
                call_counter["success"] += result.agent_calls
                print(f" [OK] {result.duration_seconds:.2f}s (calls={result.agent_calls}, accepted={result.accepted})")
            except Exception as e:
                result_dict = {
                    "task_id": task.task_id,
                    "system": b_name,
                    "accepted": False,
                    "answer": "",
                    "duration": 0,
                    "agent_calls": 0,
                    "retrieval_calls": 0,
                    "security_violations": 0,
                    "cycles": 0,
                    "error": str(e),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                call_counter["error"] += 1
                print(f" [ERR] {e}")

            all_results.append(result_dict)
            completed_pairs.add(pair_key)
            completed_count += 1

            # Brief delay between pairs to avoid rate-limit bursts
            time.sleep(2.0)

            # Write results immediately (per-task persistence)
            with open(results_path, "a") as f:
                f.write(json.dumps(result_dict) + "\n")

            write_event(run_dir, {
                "type": "task_completed",
                "task_id": task.task_id,
                "system": b_name,
                "accepted": result_dict["accepted"],
                "duration": result_dict["duration"],
                "timestamp": result_dict["timestamp"],
            })

            write_metric(run_dir, {
                "metric": "task_result",
                "task_id": task.task_id,
                "system": b_name,
                "duration": result_dict["duration"],
                "agent_calls": result_dict["agent_calls"],
                "accepted": result_dict["accepted"],
            })

            # Update checkpoint
            write_checkpoint(run_dir, {
                "completed_pairs": [list(p) for p in completed_pairs],
                "total_completed": completed_count,
            })

    # -----------------------------------------------------------------------
    # Finalize
    # -----------------------------------------------------------------------
    total_time = time.time() - start_time
    write_status(run_dir, {
        "run_id": run_id,
        "status": "COMPLETED",
        "experiment": args.experiment,
        "mode": args.mode,
        "tasks_total": len(tasks),
        "tasks_completed": completed_count,
        "current_experiment": "DONE",
        "provider_calls": call_counter["total"],
        "total_duration_seconds": round(total_time, 2),
        "estimated_completion": "COMPLETED",
    })

    # Write summary
    accepted_count = sum(1 for r in all_results if r.get("accepted"))
    avg_duration = sum(r.get("duration", 0) for r in all_results) / max(1, len(all_results))
    summary = {
        "run_id": run_id,
        "status": "COMPLETED",
        "total_pairs": len(all_results),
        "accepted": accepted_count,
        "avg_duration": round(avg_duration, 3),
        "total_duration": round(total_time, 2),
        "call_counter": call_counter,
        "baselines": baselines,
        "tasks": [t.task_id for t in tasks],
    }
    with open(Path(run_dir) / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Run {run_id} completed in {total_time:.1f}s")
    print(f"  Total pairs: {len(all_results)}")
    print(f"  Accepted: {accepted_count}/{len(all_results)}")
    print(f"  Avg duration: {avg_duration:.2f}s")
    print(f"  Results: {results_path}")
    print(f"  Summary: {Path(run_dir) / 'summary.json'}")
    print(f"  Status: {Path(run_dir) / 'status.json'}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
