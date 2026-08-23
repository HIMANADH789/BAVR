"""BAVROrchestrator — the custom BAVR-native agent orchestrator.

This class owns the OUTER semantic recurrence:

    Agent states at cycle t
            ↓
    BAVR evaluation
            ↓
    accepted?

    YES → finalize

    NO
            ↓
    decode feedback
            ↓
    select responsible agents
            ↓
    agents revise
            ↓
    new agent states
            ↓
          repeat

It MUST NOT implement the inner BAVR math.
It calls BAVR through the integration/adapter layer.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

from bavr_agents.agents.base import Agent
from bavr_agents.communication.router import CommunicationRouter
from bavr_agents.control.types import AgentControlInterpreter
from bavr_agents.control.policies import FailurePolicy
from bavr_agents.core.errors import AgentError, DeadlockError
from bavr_agents.core.history import CycleRecord
from bavr_agents.core.types import (
    AgentControl,
    AgentExecutionRequest,
    AgentResult,
    OrchestrationResult,
    OrchestrationState,
    RevisionDecision,
    TerminationReason,
)
from bavr_agents.integration.evaluator import BAVREvaluator
from bavr_agents.memory.working import WorkingMemory
from bavr_agents.orchestration.finalization import Finalizer, StateFinalizer
from bavr_agents.orchestration.initialization import (
    AllAgentsInitializationPolicy,
    InitializationPolicy,
)
from bavr_agents.orchestration.scheduler import (
    FeedbackDrivenScheduler,
    RevisionScheduler,
)
from bavr_agents.orchestration.stopping import MaxAgentCyclesStoppingPolicy, StoppingPolicy
from bavr_agents.tracing.recorder import TraceRecorder
from bavr_agents.tracing.events import EventType


class BAVROrchestrator:
    """Orchestrates multiple agents using BAVR evaluation.

    The orchestrator implements the OUTER agent recurrence.
    Inner BAVR recurrence is handled by bavr-core through the evaluator.

    Args:
        agents:               The agents to orchestrate.
        evaluator:            The BAVR evaluator (bridges to bavr).
        task:                 The task to solve.
        context:              Optional context.
        initialization_policy: Decides which agents run at cycle 0.
        scheduler:            Decides which agents revise.
        interpreter:          Converts feedback to per-agent controls.
        finalizer:            Produces final output after acceptance.
        stopping_policy:      Decides when to stop outer recurrence.
        communication_policy: Generates inter-agent messages.
        failure_policy:       How to handle agent failures.
        max_agent_cycles:     Maximum outer cycles (overrides stopping_policy).
    """

    def __init__(
        self,
        *,
        agents: Sequence[Agent],
        evaluator: BAVREvaluator,
        task: Any,
        context: Any = None,
        initialization_policy: InitializationPolicy | None = None,
        scheduler: RevisionScheduler | None = None,
        interpreter: AgentControlInterpreter | None = None,
        finalizer: Finalizer | None = None,
        stopping_policy: StoppingPolicy | None = None,
        communication_policy: Any = None,
        failure_policy: FailurePolicy = FailurePolicy.RETAIN_PREVIOUS,
        max_agent_cycles: int | None = None,
        trace_recorder: TraceRecorder | None = None,
    ) -> None:
        self._agents = list(agents)
        self._agent_map: dict[str, Agent] = {a.agent_id: a for a in agents}
        self._evaluator = evaluator
        self._task = task
        self._context = context
        self._initialization_policy = initialization_policy or AllAgentsInitializationPolicy()
        self._scheduler = scheduler or FeedbackDrivenScheduler()
        self._interpreter = interpreter or AgentControlInterpreter()
        self._finalizer = finalizer or StateFinalizer()
        self._communication_policy = communication_policy  # None means no policy
        self._failure_policy = failure_policy
        self._communication_router = CommunicationRouter()
        self._memory = WorkingMemory()
        self._trace = trace_recorder or TraceRecorder(enabled=False)

        if max_agent_cycles is not None:
            self._stopping_policy = MaxAgentCyclesStoppingPolicy(max_cycles=max_agent_cycles)
        else:
            self._stopping_policy = stopping_policy or MaxAgentCyclesStoppingPolicy(max_cycles=10)

    def orchestrate(self) -> OrchestrationResult:
        """Run the full outer agent recurrence.

        Returns:
            An OrchestrationResult with final state, output, and history.
        """
        history: list[Any] = []

        # -------------------------------------------------------
        # PHASE 1: INITIALIZATION
        # -------------------------------------------------------
        agent_results = self._initialize_agents()
        cycle = 0

        state = OrchestrationState(
            task=self._task,
            cycle=cycle,
            agent_results=dict(agent_results),
        )

        # -------------------------------------------------------
        # PHASE 2: OUTER BAVR AGENT RECURRENCE
        # -------------------------------------------------------
        while True:
            # STEP 1 — EVALUATE JOINT AGENT STATE
            evaluation = self._evaluate(agent_results)

            # STEP 2 — AUTHORITATIVE ACCEPTANCE
            if evaluation.accepted:
                final_state = OrchestrationState(
                    task=self._task,
                    cycle=cycle,
                    agent_results=dict(agent_results),
                    latest_evaluation=evaluation,
                    accepted=True,
                    termination_reason=TerminationReason.DETERMINISTIC_ACCEPTED,
                    history=history,
                )

                try:
                    final_output = self._finalizer.finalize(
                        self._task, final_state, evaluation
                    )
                except Exception as exc:
                    return OrchestrationResult(
                        accepted=False,
                        final_state=final_state,
                        termination_reason=TerminationReason.FINALIZATION_ERROR,
                        cycles_completed=cycle,
                        history=history,
                        metadata={"finalization_error": str(exc)},
                    )

                return OrchestrationResult(
                    accepted=True,
                    final_state=final_state,
                    final_output=final_output,
                    termination_reason=TerminationReason.DETERMINISTIC_ACCEPTED,
                    cycles_completed=cycle,
                    history=history,
                    final_evaluation=evaluation,
                )

            # STEP 3 — INTERPRET FEEDBACK
            controls = self._interpret(evaluation.feedback, agent_results, cycle)

            # STEP 4 — SELECT AGENTS FOR REVISION
            revision_decision = self._select_agents(
                agent_results, evaluation.feedback, controls
            )
            selected = set(revision_decision.selected_agent_ids)

            # STEP 5 — STOPPING CHECK (after interpretation, before revision)
            if self._stopping_policy.should_stop(
                accepted=False,
                cycle=cycle,
                revision_selected=len(selected) > 0,
                context=self._context,
            ):
                # Deadlock: no revision candidates
                if not selected:
                    final_state = OrchestrationState(
                        task=self._task,
                        cycle=cycle,
                        agent_results=dict(agent_results),
                        latest_evaluation=evaluation,
                        controls=controls,
                        revision_decision=revision_decision,
                        accepted=False,
                        termination_reason=TerminationReason.NO_REVISION_CANDIDATE,
                        history=history,
                    )
                    return OrchestrationResult(
                        accepted=False,
                        final_state=final_state,
                        termination_reason=TerminationReason.NO_REVISION_CANDIDATE,
                        cycles_completed=cycle,
                        history=history,
                    )
                # Budget exhausted
                final_state = OrchestrationState(
                    task=self._task,
                    cycle=cycle,
                    agent_results=dict(agent_results),
                    latest_evaluation=evaluation,
                    controls=controls,
                    revision_decision=revision_decision,
                    accepted=False,
                    termination_reason=TerminationReason.MAX_AGENT_CYCLES,
                    history=history,
                )
                return OrchestrationResult(
                    accepted=False,
                    final_state=final_state,
                    termination_reason=TerminationReason.MAX_AGENT_CYCLES,
                    cycles_completed=cycle,
                    history=history,
                )

            # STEP 6 — REVISE SELECTED AGENTS
            next_results, step_result = self._revise_agents(
                agent_results=agent_results,
                controls=controls,
                selected_ids=selected,
                cycle=cycle + 1,
            )

            # STEP 7 — EXPLICIT COMMUNICATION
            if self._communication_policy is not None:
                new_state = OrchestrationState(
                    task=self._task,
                    cycle=cycle + 1,
                    agent_results=dict(next_results),
                )
                messages = self._communication_policy.generate(
                    previous_state=OrchestrationState(
                        task=self._task,
                        cycle=cycle,
                        agent_results=dict(agent_results),
                    ),
                    new_state=new_state,
                    revision_decision=revision_decision,
                    controls=controls,
                )
                self._communication_router.route(messages)

            # Record step in history
            record = CycleRecord(
                cycle=cycle,
                agent_results=dict(agent_results),
                controls=controls,
                revision_decision=revision_decision,
                accepted=False,
                selected_agents=list(selected),
                executed_agents=list(selected),
            )
            history.append(record)

            # Trace event
            self._trace.emit(
                EventType.CYCLE_COMPLETED,
                cycle=cycle,
                data={
                    "selected_agents": list(selected),
                    "accepted": False,
                },
            )

            # STEP 8 — ADVANCE
            agent_results = next_results
            cycle += 1

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _initialize_agents(self) -> dict[str, AgentResult]:
        """Run initial agent execution (cycle 0)."""
        agent_ids = self._initialization_policy.select_initial_agents(
            self._agents, self._task, self._context
        )
        results: dict[str, AgentResult] = {}
        for agent_id in agent_ids:
            agent = self._agent_map[agent_id]
            request = AgentExecutionRequest(
                task=self._task,
                context=self._context,
                cycle=0,
                memory=self._memory,
            )
            self._trace.emit(EventType.AGENT_STARTED, cycle=0, agent_id=agent_id)
            try:
                results[agent_id] = agent.act(request)
                self._trace.emit(EventType.AGENT_COMPLETED, cycle=0, agent_id=agent_id)
            except Exception as exc:
                self._trace.emit(EventType.AGENT_FAILED, cycle=0, agent_id=agent_id, data={"error": str(exc)})
                if self._failure_policy == FailurePolicy.FAIL_FAST:
                    raise AgentError(
                        f"Agent {agent_id} failed during initialization: {exc}"
                    ) from exc
                # RETAIN_PREVIOUS: record error result
                results[agent_id] = AgentResult(
                    agent_id=agent_id,
                    output=None,
                    state=None,
                    cycle=0,
                    metadata={"error": str(exc)},
                )
        return results

    def _evaluate(self, agent_results: Mapping[str, AgentResult]) -> Any:
        """Evaluate the joint agent state through BAVR."""
        self._trace.emit(EventType.BAVR_EVALUATION_STARTED)
        try:
            result = self._evaluator.evaluate(agent_results, context=self._context)
            event = EventType.PROTOCOL_ACCEPTED if result.accepted else EventType.PROTOCOL_REJECTED
            self._trace.emit(event, data={"accepted": result.accepted})
            return result
        except Exception as exc:
            raise type("BAVREvaluationError", (Exception,), {})(
                f"BAVR evaluation failed: {exc}"
            ) from exc

    def _interpret(
        self,
        feedback: Any,
        agent_results: Mapping[str, AgentResult],
        cycle: int,
    ) -> Mapping[str, AgentControl]:
        """Interpret BAVR feedback into per-agent controls."""
        return self._interpreter.interpret(
            feedback, agent_results, cycle, self._context
        )

    def _select_agents(
        self,
        agent_results: Mapping[str, AgentResult],
        feedback: Any,
        controls: Mapping[str, AgentControl],
    ) -> RevisionDecision:
        """Select agents for revision."""
        return self._scheduler.select_agents(
            agent_results, feedback, controls, self._agents
        )

    def _revise_agents(
        self,
        agent_results: Mapping[str, AgentResult],
        controls: Mapping[str, AgentControl],
        selected_ids: set[str],
        cycle: int,
    ) -> tuple[dict[str, AgentResult], Any]:
        """Revise selected agents while preserving unselected results.

        Returns:
            (next_agent_results, step_result)
        """
        next_results: dict[str, AgentResult] = {}

        for agent_id, result in agent_results.items():
            if agent_id not in selected_ids:
                # Preserve previous result for unselected agents
                next_results[agent_id] = result
                continue

            # Selected agent: re-execute with control
            agent = self._agent_map[agent_id]
            control = controls.get(agent_id)

            # Get pending messages from communication
            messages = self._communication_router.get_messages(agent_id)
            self._communication_router.clear_inbox(agent_id)

            request = AgentExecutionRequest(
                task=self._task,
                context=self._context,
                messages=messages,
                control=control,
                cycle=cycle,
                memory=self._memory,
            )

            try:
                next_results[agent_id] = agent.act(request)
            except Exception as exc:
                if self._failure_policy == FailurePolicy.FAIL_FAST:
                    raise AgentError(
                        f"Agent {agent_id} failed during revision at cycle {cycle}: {exc}"
                    ) from exc
                # RETAIN_PREVIOUS: keep the old result
                next_results[agent_id] = agent_results[agent_id]

        return next_results, None
