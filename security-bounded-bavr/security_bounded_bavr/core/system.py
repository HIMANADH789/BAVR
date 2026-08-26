"""SecurityBoundedBAVR — the main entry point.

Configuration-driven, domain-independent security-bounded execution framework.
Supports two modes:
  - Outer-only (inner_enabled=False): agents + security + evidence + retraction
  - Outer + Inner (inner_enabled=True): adds BAVR inner recurrence
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from security_bounded_bavr.agents import SecurityAgentConfig, SecurityAgentRegistry
from security_bounded_bavr.communication import CommunicationRouter, DefaultPropagationPolicy
from security_bounded_bavr.config.schema import (
    EvidenceSBConfig,
    OrchestrationSBConfig,
    SecurityBoundedConfig,
)
from security_bounded_bavr.core.errors import ConfigurationError
from security_bounded_bavr.core.types import (
    AgentProposal,
    CommunicationConfig,
    ControlFusionMode,
    InformationPacket,
    InnerExecutionMode,
    RecurrenceConfig,
    RetractionConfig,
    RetractionMode,
    SecurityActionProposal,
    SecurityApplicationState,
    SecurityCycleRecord,
    SecurityDecision,
    SecurityDecisionType,
    SecurityRunResult,
    SchedulerType,
)
from security_bounded_bavr.orchestration.fusion import FusedControl
from security_bounded_bavr.evidence.frontier import EvidenceFrontier
from security_bounded_bavr.evidence.registry import EvidenceRegistry
from security_bounded_bavr.evidence.types import EvidenceRecord, EvidenceRequirement
from security_bounded_bavr.evidence.validator import EvidenceValidator
from security_bounded_bavr.influence import InfluenceGraph, InfluenceRecord
from security_bounded_bavr.memory import TemporaryEvidenceMemory
from security_bounded_bavr.nodes.registry import NodeRegistry
from security_bounded_bavr.nodes.types import NodeConfig
from security_bounded_bavr.orchestration import SecurityController
from security_bounded_bavr.orchestration.fusion import ControlFusionPolicy
from security_bounded_bavr.orchestration.schedulers import (
    AllAgentsSecurityScheduler,
    FrontierDrivenScheduler,
    SecurityFeedbackScheduler,
    SecurityRevisionScheduler,
)
from security_bounded_bavr.output import OutputCandidate, OutputVerifier
from security_bounded_bavr.retrieval.registry import RetrievalRegistry
from security_bounded_bavr.retrieval.request import RetrievalRequest
from security_bounded_bavr.retraction import RetractionEngine
from security_bounded_bavr.security.budget import ExposureBudget
from security_bounded_bavr.security.evaluator import SecurityEvaluator
from security_bounded_bavr.security.policy import DefaultSecurityPolicy, SecurityPolicy
from security_bounded_bavr.tracing import SecurityTraceRecorder, SecurityEventType


class SecurityBoundedBAVR:
    """Main security-bounded BAVR system.

    Supports two execution modes via RecurrenceConfig:
      - outer_enabled=True, inner_enabled=False  (default, outer-only)
      - outer_enabled=True, inner_enabled=True   (outer + inner BAVR)
    """

    def __init__(
        self,
        *,
        agents: Sequence[SecurityAgentConfig],
        nodes: Sequence[NodeConfig],
        policy: SecurityPolicy | None = None,
        evidence_requirements: Sequence[EvidenceRequirement] | None = None,
        retrieval_backends: dict[str, Any] | None = None,
        budget: ExposureBudget | None = None,
        evidence_config: EvidenceSBConfig | None = None,
        recurrence: RecurrenceConfig | None = None,
        retraction_config: RetractionConfig | None = None,
        communication_config: CommunicationConfig | None = None,
        output_verifier: OutputVerifier | None = None,
        support_checker: Callable | None = None,
        agent_functions: dict[str, Callable] | None = None,
        scheduler_type: SchedulerType = SchedulerType.FRONTIER_DRIVEN,
        control_fusion_mode: ControlFusionMode = ControlFusionMode.SECURITY_ONLY,
        # Inner BAVR integration (optional)
        bavr_engine: Any | None = None,
        state_encoder: Any | None = None,
        # Backward compatibility
        orchestration_config: Any | None = None,
    ) -> None:
        # 1. Build nodes
        self._node_registry = NodeRegistry()
        for nc in nodes:
            backend = (retrieval_backends or {}).get(nc.node_id)
            self._node_registry.register(nc, backend)

        # 2. Build agents
        self._agent_configs: dict[str, SecurityAgentConfig] = {}
        self._agent_registry = SecurityAgentRegistry()
        for ac in agents:
            self._agent_configs[ac.agent_id] = ac
            self._agent_registry.register_config(ac)
            fn = (agent_functions or {}).get(ac.agent_id)
            self._agent_registry.build_agent(ac, fn)

        # 3. Security layer
        self._policy = policy or DefaultSecurityPolicy(
            allowed_nodes=set(self._node_registry.list_ids()),
        )
        self._budget = budget or ExposureBudget()
        self._security_evaluator = SecurityEvaluator(self._policy, self._budget)

        # 4. Evidence layer
        self._evidence_registry = EvidenceRegistry()
        self._frontier = EvidenceFrontier(
            requirements=list(evidence_requirements or []),
            support_checker=support_checker,
        )
        ev_cfg = evidence_config or EvidenceSBConfig()
        self._evidence_validator = EvidenceValidator(
            required_fields=["provenance"] if ev_cfg.require_provenance else [],
        )
        self._temporary_memory = TemporaryEvidenceMemory(default_ttl=ev_cfg.default_ttl)

        # 5. Influence + retraction
        self._influence_graph = InfluenceGraph()
        self._retraction_config = retraction_config or RetractionConfig()
        self._retraction_engine = RetractionEngine(
            influence_graph=self._influence_graph,
            evidence_registry=self._evidence_registry,
            frontier=self._frontier,
        )

        # 6. Retrieval registry
        self._retrieval_registry = RetrievalRegistry()
        for nid, backend in (retrieval_backends or {}).items():
            self._retrieval_registry.register(nid, backend)

        # 7. Orchestration controller
        self._controller = SecurityController(
            policy=self._policy,
            evaluator=self._security_evaluator,
            evidence_registry=self._evidence_registry,
            evidence_frontier=self._frontier,
            evidence_validator=self._evidence_validator,
            temporary_memory=self._temporary_memory,
            exposure_budget=self._budget,
            influence_graph=self._influence_graph,
            retraction_engine=self._retraction_engine,
            retrieval_registry=self._retrieval_registry,
        )

        # 8. Output
        req_grounding = True
        if orchestration_config is not None:
            req_grounding = getattr(orchestration_config, 'require_grounding', True)
        self._output_verifier = output_verifier or OutputVerifier(
            require_grounding=req_grounding,
        )

        # 9. Recurrence config
        if recurrence is not None:
            self._recurrence = recurrence
        elif orchestration_config is not None:
            self._recurrence = RecurrenceConfig(
                max_outer_cycles=getattr(orchestration_config, 'max_cycles', 10),
            )
        else:
            self._recurrence = RecurrenceConfig()

        # 10. Scheduler
        self._scheduler = self._build_scheduler(scheduler_type)

        # 11. Control fusion
        self._control_fusion = ControlFusionPolicy(control_fusion_mode)

        # 12. Communication
        comm_cfg = communication_config or CommunicationConfig()
        self._comm_router = CommunicationRouter(
            DefaultPropagationPolicy(topology=comm_cfg)
        )

        # 13. Inner BAVR (optional)
        self._bavr_engine = bavr_engine
        self._state_encoder = state_encoder

        # 14. Tracing + state
        self._trace = SecurityTraceRecorder()
        self._inner_bavr_invocations = 0

    def _build_scheduler(self, scheduler_type: SchedulerType) -> SecurityRevisionScheduler:
        if scheduler_type == SchedulerType.ALL_AGENTS:
            return AllAgentsSecurityScheduler()
        elif scheduler_type == SchedulerType.FEEDBACK_DRIVEN:
            return SecurityFeedbackScheduler()
        else:
            return FrontierDrivenScheduler()

    @classmethod
    def from_config(cls, config: SecurityBoundedConfig) -> SecurityBoundedBAVR:
        return cls(
            agents=config.agents,
            nodes=config.nodes,
            evidence_requirements=config.evidence_requirements,
            budget=ExposureBudget(
                total_budget=config.budget.total_budget,
                per_node_budget=config.budget.per_node_budget,
            ),
            evidence_config=config.evidence,
            recurrence=config.recurrence,
            retraction_config=config.retraction,
            communication_config=config.communication,
            output_verifier=OutputVerifier(require_grounding=config.output.require_grounding),
            scheduler_type=config.scheduler,
            control_fusion_mode=config.control_fusion,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SecurityBoundedBAVR:
        return cls.from_config(SecurityBoundedConfig.from_dict(data))

    # ==================================================================
    # PUBLIC API
    # ==================================================================

    def run(self, query: Any, context: Any = None) -> SecurityRunResult:
        """Execute the full security-bounded lifecycle.

        Correct execution order:
          1. Initialize agents (initial pass)
          2. Execute authorized actions, validate evidence, update frontier
          3. CHECK finalization conditions (BEFORE any scheduler)
          4. If accepted → finalize and STOP
          5. If not accepted → schedule revision → next cycle
        """
        from bavr_agents.core.types import AgentExecutionRequest

        agent_ids = self._agent_registry.list_ids()
        result = SecurityRunResult()
        is_first_cycle = True
        _prev_selected: list[str] = []  # agents selected for revision in previous cycle

        for cycle in range(self._recurrence.max_outer_cycles + 1):
            # ----------------------------------------------------------
            # 1. ADVANCE LIFECYCLE
            # ----------------------------------------------------------
            self._temporary_memory.set_cycle(cycle)
            expired = self._evidence_registry.expire(cycle)
            result.expired_count += len(expired)
            self._trace.record(SecurityEventType.CYCLE_STARTED, cycle=cycle)

            # ----------------------------------------------------------
            # 2. COLLECT AGENT STATES
            # ----------------------------------------------------------
            # On first cycle: execute ALL agents (initial pass)
            # On revision cycles: execute ONLY agents selected by scheduler
            if is_first_cycle:
                active_agent_ids = list(agent_ids)
            else:
                active_agent_ids = list(_prev_selected) if _prev_selected else list(agent_ids)

            agent_results: dict[str, Any] = {}
            phase = "INITIALIZATION" if is_first_cycle else "REVISION"
            for aid in active_agent_ids:
                agent = self._agent_registry.get(aid)
                if agent is None:
                    continue
                req = AgentExecutionRequest(task=query, context=context, cycle=cycle)
                try:
                    agent_result = agent.act(req)
                    agent_results[aid] = agent_result
                    result.agent_invocations += 1
                    result.total_agent_calls += 1
                except Exception:
                    result.failure_count += 1
                    continue

            if is_first_cycle:
                result.initial_agent_calls = len(agent_results)

            # ----------------------------------------------------------
            # 3. PROCESS PENDING MESSAGES
            # ----------------------------------------------------------
            for aid in agent_ids:
                messages = self._comm_router.receive(aid)
                if messages:
                    result.communication_count += len(messages)
                    self._comm_router.clear_inbox(aid)

            # ----------------------------------------------------------
            # 4. AGENT PROPOSALS
            # ----------------------------------------------------------
            proposals: list[SecurityActionProposal] = []
            for aid in active_agent_ids:
                agent_result = agent_results.get(aid)
                if agent_result is None:
                    continue
                output = getattr(agent_result, 'output', None) or {}
                if isinstance(output, dict) and 'proposals' in output:
                    for p in output['proposals']:
                        if isinstance(p, SecurityActionProposal):
                            proposals.append(p)
                elif isinstance(output, dict) and 'action' in output:
                    action = output['action']
                    if isinstance(action, SecurityActionProposal):
                        proposals.append(action)

            # ----------------------------------------------------------
            # 5. SECURITY POLICY EVALUATION
            # ----------------------------------------------------------
            security_decisions: dict[str, SecurityDecision] = {}
            executed_proposals: list[SecurityActionProposal] = []

            for proposal in proposals:
                decision = self._security_evaluator.evaluate_action(proposal)
                security_decisions[proposal.agent_id] = decision

                if decision.decision == SecurityDecisionType.ACCEPT:
                    executed_proposals.append(proposal)
                    self._security_evaluator.approve_cost(
                        decision.exposure_cost,
                        node_id=proposal.node_id,
                    )
                    result.retrieval_calls += 1
                    result.total_retrieval_calls += 1
                elif decision.decision == SecurityDecisionType.REJECT:
                    result.denied_actions += 1
                    self._trace.record(
                        SecurityEventType.POLICY_DENIED,
                        cycle=cycle,
                        agent_id=proposal.agent_id,
                        data={"reason_codes": list(decision.reason_codes)},
                    )
                elif decision.decision == SecurityDecisionType.TRANSFORM:
                    result.transformed_actions += 1
                    if decision.transformed_action:
                        executed_proposals.append(decision.transformed_action)
                        self._security_evaluator.approve_cost(
                            decision.exposure_cost,
                            node_id=decision.transformed_action.node_id,
                        )

            # ----------------------------------------------------------
            # 6. EXECUTE AUTHORIZED RETRIEVAL
            # ----------------------------------------------------------
            all_evidence: list[EvidenceRecord] = []
            for proposal in executed_proposals:
                try:
                    records = self._controller.execute_retrieval(proposal)
                    all_evidence.extend(records)
                except Exception:
                    result.failure_count += 1

            # Record influence from evidence to agents
            for ev in all_evidence:
                self._influence_graph.record(InfluenceRecord(
                    influence_id=f"inf_{ev.evidence_id}",
                    source_evidence_id=ev.evidence_id,
                    source_agent_id=ev.source_id,
                    target_agent_id=ev.source_id,
                    cycle=cycle,
                ))

            # ----------------------------------------------------------
            # 7. EVIDENCE VALIDATION + PROMOTION
            # ----------------------------------------------------------
            promoted = self._controller.validate_and_promote(all_evidence)
            result.promoted_count += len(promoted)
            rejected_ev = [r for r in all_evidence if r not in promoted]
            result.rejected_count += len(rejected_ev)

            # ----------------------------------------------------------
            # 8. FRONTIER UPDATE
            # ----------------------------------------------------------
            frontier_before = self._frontier.snapshot()
            newly_satisfied = self._controller.update_frontier()
            frontier_after = self._frontier.snapshot()

            # ----------------------------------------------------------
            # 9. OPTIONAL INNER BAVR
            # ----------------------------------------------------------
            if (self._recurrence.inner_enabled
                    and self._bavr_engine is not None
                    and self._state_encoder is not None):
                inner_steps = self._run_inner_bavr(agent_results, cycle)
                result.inner_bavr_steps += inner_steps
                self._inner_bavr_invocations += 1

            # ----------------------------------------------------------
            # 10. CONTROL FUSION
            # ----------------------------------------------------------
            fused_controls = self._control_fusion.fuse(
                agent_ids=agent_ids,
                security_decisions=security_decisions,
            )

            # ----------------------------------------------------------
            # 11. CHECK DETERMINISTIC ACCEPTANCE (BEFORE scheduler)
            # ----------------------------------------------------------
            result.initial_evaluation_count += 1
            if self._frontier.is_satisfied:
                verified = self._evidence_registry.get_verified()
                candidate = OutputCandidate(
                    content={"query": query, "evidence_count": len(verified)},
                )
                verified_ids = {r.evidence_id for r in verified}
                verification = self._output_verifier.verify(candidate, verified_ids)
                result.finalization_evaluation_count += 1

                if verification.accepted:
                    self._trace.record(SecurityEventType.OUTPUT_VERIFIED, cycle=cycle)
                    self._trace.record(SecurityEventType.RUN_COMPLETED, cycle=cycle)
                    result.accepted = True
                    result.final_output = candidate.content
                    result.final_output_verified = True
                    result.termination_reason = "evidence_frontier_satisfied"
                    result.cycles = cycle + 1
                    result.evidence_count = len(self._evidence_registry)
                    result.exposure_consumed = (
                        self._budget.total_budget - self._budget.remaining_budget
                    )
                    result.inner_bavr_invocations = self._inner_bavr_invocations
                    # Record cycle record for this final cycle
                    cycle_record = SecurityCycleRecord(
                        security_cycle=cycle,
                        agent_cycle=cycle,
                        agent_ids_executed=list(agent_ids),
                        agent_ids_revised=[],
                        proposals=proposals,
                        security_decisions=security_decisions,
                        promoted_evidence=[r.evidence_id for r in promoted],
                        rejected_evidence=[r.evidence_id for r in rejected_ev],
                        frontier_before=frontier_before,
                        frontier_after=frontier_after,
                        messages_sent=self._comm_router.total_messages_sent,
                        acceptance=True,
                        termination_reason="evidence_frontier_satisfied",
                    )
                    result.cycle_history.append(cycle_record)
                    return result

            # ----------------------------------------------------------
            # 12. BUDGET CHECK
            # ----------------------------------------------------------
            if self._budget.is_exhausted:
                result.termination_reason = "budget_exhausted"
                result.cycles = cycle + 1
                result.evidence_count = len(self._evidence_registry)
                result.inner_bavr_invocations = self._inner_bavr_invocations
                return result

            # ----------------------------------------------------------
            # 13. MAX CYCLES CHECK (must be before revision scheduling)
            # ----------------------------------------------------------
            if cycle == self._recurrence.max_outer_cycles:
                result.termination_reason = "max_cycles"
                result.cycles = cycle + 1
                result.evidence_count = len(self._evidence_registry)
                result.inner_bavr_invocations = self._inner_bavr_invocations
                return result

            # ----------------------------------------------------------
            # 14. SELECT AGENTS FOR REVISION (only if not accepted)
            # ----------------------------------------------------------
            selected = self._scheduler.select_agents(
                agent_ids=active_agent_ids,
                frontier=self._frontier,
                evidence_registry=self._evidence_registry,
                influence_graph=self._influence_graph,
                agent_configs=self._agent_configs,
                security_decisions=security_decisions,
                cycle=cycle,
            )
            result.selective_agent_calls += len(selected)
            result.revision_events += 1
            result.outer_revision_cycles += 1
            result.selected_agent_ids_per_cycle.append(selected)

            # Store selected agents for next cycle's selective execution
            _prev_selected = list(selected)

            # Determine revision reason
            if newly_satisfied is not None and len(newly_satisfied) == 0 and self._frontier.unresolved_count() > 0:
                result.revision_reasons.append("FRONTIER_UNRESOLVED")
            elif result.denied_actions > 0:
                result.revision_reasons.append("SECURITY_REJECTION")
            else:
                result.revision_reasons.append("CONTINUE")

            is_first_cycle = False

            # ----------------------------------------------------------
            # 15. RECORD CYCLE
            # ----------------------------------------------------------
            cycle_record = SecurityCycleRecord(
                security_cycle=cycle,
                agent_cycle=cycle,
                agent_ids_executed=list(agent_ids),
                agent_ids_revised=selected,
                proposals=proposals,
                security_decisions=security_decisions,
                promoted_evidence=[r.evidence_id for r in promoted],
                rejected_evidence=[r.evidence_id for r in rejected_ev],
                frontier_before=frontier_before,
                frontier_after=frontier_after,
                messages_sent=self._comm_router.total_messages_sent,
            )
            result.cycle_history.append(cycle_record)

            self._trace.record(SecurityEventType.CYCLE_COMPLETED, cycle=cycle)

        result.termination_reason = "max_cycles"
        result.inner_bavr_invocations = self._inner_bavr_invocations
        return result

    def _run_inner_bavr(self, agent_results: dict, cycle: int) -> int:
        """Execute inner BAVR recurrence. Returns number of inner steps."""
        if self._bavr_engine is None or self._state_encoder is None:
            return 0
        try:
            hidden = self._state_encoder(agent_results)
            from bavr.core.types import BAVRState
            bavr_state = BAVRState(hidden=hidden, step=0)
            max_inner = self._recurrence.max_inner_steps or 5
            result = self._bavr_engine.run(bavr_state, max_steps=max_inner)
            return len(result.steps)
        except Exception:
            return 0

    def set_agent_functions(self, agent_functions: dict[str, Callable]) -> None:
        """Update agent functions after construction.

        Useful when agent functions need access to the system's communication
        router or other components that only exist after construction.
        """
        for ac in self._agent_configs.values():
            fn = agent_functions.get(ac.agent_id)
            if fn is not None:
                self._agent_registry.build_agent(ac, fn)

    def send_message(self, packet: InformationPacket) -> SecurityDecision:
        """Send a cross-node message through the propagation policy."""
        return self._comm_router.send(packet)

    def revoke(self, evidence_id: str) -> Any:
        """Revoke evidence and trigger retraction."""
        self._controller.revoke_evidence(evidence_id)
        if self._retraction_config.enabled:
            return self._controller.check_retraction(evidence_id)
        return None

    def reset(self) -> None:
        """Reset all state for a new run."""
        self._evidence_registry = EvidenceRegistry()
        self._temporary_memory.clear()
        self._influence_graph._records.clear()
        self._budget.remaining_budget = self._budget.total_budget
        self._budget.consumed_log.clear()
        self._frontier = EvidenceFrontier(
            requirements=self._frontier.requirements,
            support_checker=self._frontier._support_checker,
        )
        self._trace = SecurityTraceRecorder()
        self._inner_bavr_invocations = 0
        self._comm_router = CommunicationRouter(
            DefaultPropagationPolicy(topology=CommunicationConfig())
        )

    # Delegate convenience methods
    def evaluate_action(self, proposal: SecurityActionProposal) -> Any:
        return self._controller.evaluate_proposal(proposal)

    def retrieve(self, request: RetrievalRequest) -> Any:
        return self._retrieval_registry.execute(request)

    def verify_evidence(self, record: EvidenceRecord) -> tuple[bool, list[str]]:
        return self._evidence_validator.promote_if_valid(record)

    def retract(self, evidence_id: str) -> Any:
        return self.revoke(evidence_id)

    def verify_output(self, candidate: OutputCandidate) -> Any:
        verified_ids = {r.evidence_id for r in self._evidence_registry.get_verified()}
        return self._output_verifier.verify(candidate, verified_ids)
