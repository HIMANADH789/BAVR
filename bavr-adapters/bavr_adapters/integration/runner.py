"""BAVRAdapterRunner — integration layer connecting external systems to BAVR.

This is the critical integration component.  It connects:
    external system
      → BAVRAdapter
      → actual bavr.BAVR engine
      → BAVRAdapter

Supports two modes:

MODE A: Core-owned recurrence
    encode once → engine.run → decode final state

MODE B: Adapter-managed recurrence
    encode → engine.step → decode/control → external transition → re-encode → ...

The mode is determined by whether an ExternalTransition is provided.
"""

from __future__ import annotations

from typing import Any

import torch

from bavr.core.engine import BAVR
from bavr.core.types import BAVRState
from bavr_adapters.core.interfaces import ExternalTransition
from bavr_adapters.core.types import (
    AdapterContext,
    AdapterFeedback,
    AdapterStepResult,
    AdapterRunResult,
    AdapterSession,
)
from bavr_adapters.integration.adapter import BAVRAdapter


class BAVRAdapterRunner:
    """Connects an external system to a BAVR engine via an adapter.

    Args:
        engine:     The bavr-core BAVR engine.
        adapter:    The adapter providing encode/decode/control.
        transition: Optional external transition callback.
                    If provided, adapter-managed recurrence (MODE B) is used.
                    If None, core-owned recurrence (MODE A) is used.
    """

    def __init__(
        self,
        *,
        engine: BAVR,
        adapter: BAVRAdapter,
        transition: ExternalTransition | None = None,
    ) -> None:
        self.engine = engine
        self.adapter = adapter
        self.transition = transition

    # ------------------------------------------------------------------
    # Single step (adapter-managed recurrence)
    # ------------------------------------------------------------------

    def step(
        self,
        external_state: Any,
        context: AdapterContext | None = None,
    ) -> AdapterStepResult:
        """Execute one adapter-managed BAVR step.

        Flow:
            1. Encode external state → BAVRState
            2. engine.step(bavr_state) → StepResult
            3. Build AdapterFeedback from StepResult
            4. Decode BAVR state → external value
            5. Decode control
            6. Return AdapterStepResult

        Args:
            external_state: The external system's current state.
            context:        Optional context.

        Returns:
            An ``AdapterStepResult`` with decoded value, control, and internals.
        """
        # 1. Encode
        bavr_state = self.adapter.encode(external_state, context)

        # 2. Engine step
        raw_step = self.engine.step(bavr_state)

        # 3. Build feedback
        feedback = AdapterFeedback.from_step_result(raw_step)
        if raw_step.accepted:
            feedback.terminated_by_budget = False
        else:
            feedback.terminated_by_budget = False  # single step — not budget

        # 4. Decode state
        decoded = self.adapter.decode(raw_step.state, feedback, context)

        # 5. Decode control
        control = self.adapter.decode_control(feedback, context)

        return AdapterStepResult(
            external_value=decoded.value,
            control=control,
            feedback=feedback,
            bavr_state=raw_step.state,
            raw_step_result=raw_step,
        )

    # ------------------------------------------------------------------
    # Full run — core-owned recurrence (MODE A)
    # ------------------------------------------------------------------

    def run(
        self,
        initial_external_state: Any,
        context: AdapterContext | None = None,
        max_steps: int = 10,
    ) -> AdapterRunResult:
        """Run the full BAVR recurrence via the core engine.

        MODE A: Core-owned recurrence.

        Flow:
            1. Encode initial external state → BAVRState
            2. engine.run(bavr_state, max_steps) → RunResult
            3. Decode final state → external value
            4. Build feedback from the final step
            5. Decode control
            6. Return AdapterRunResult

        If an ExternalTransition was provided, this method delegates to
        ``run_with_transition`` (MODE B).

        Args:
            initial_external_state: The initial external state.
            context:                Optional context.
            max_steps:              Maximum outer recurrences.

        Returns:
            An ``AdapterRunResult``.
        """
        if self.transition is not None:
            return self.run_with_transition(
                initial_external_state,
                context=context,
                max_steps=max_steps,
            )

        # 1. Encode
        bavr_state = self.adapter.encode(initial_external_state, context)

        # 2. Core-owned recurrence
        raw_run = self.engine.run(bavr_state, max_steps=max_steps)

        # 3. Build feedback from the last step
        if raw_run.steps:
            last_step = raw_run.steps[-1]
            feedback = AdapterFeedback.from_step_result(last_step)
        else:
            # Edge case: no steps executed (shouldn't happen with max_steps >= 1)
            feedback = AdapterFeedback(
                accepted=raw_run.accepted,
                step=0,
                terminated_by_budget=raw_run.terminated_by_budget,
            )
        feedback.terminated_by_budget = raw_run.terminated_by_budget

        # 4. Decode final state
        decoded = self.adapter.decode(raw_run.final_state, feedback, context)

        # 5. Decode control
        control = self.adapter.decode_control(feedback, context)

        return AdapterRunResult(
            accepted=raw_run.accepted,
            terminated_by_budget=raw_run.terminated_by_budget,
            final_external_value=decoded.value,
            final_control=control,
            final_state=raw_run.final_state,
            raw_run_result=raw_run,
        )

    # ------------------------------------------------------------------
    # Full run — adapter-managed recurrence (MODE B)
    # ------------------------------------------------------------------

    def run_with_transition(
        self,
        initial_external_state: Any,
        context: AdapterContext | None = None,
        max_steps: int = 10,
    ) -> AdapterRunResult:
        """Run adapter-managed recurrence with an external transition.

        MODE B: Adapter-managed recurrence.

        Flow per step:
            1. Encode external state → BAVRState
            2. engine.step(bavr_state) → StepResult
            3. Build feedback, decode state, decode control
            4. If accepted or budget exhausted → stop
            5. External transition: x^{(k+1)} = transition(x^{(k)}, y^{(k)}, u^{(k)})
            6. Re-encode x^{(k+1)} → next BAVRState
            7. Repeat

        Args:
            initial_external_state: The initial external state.
            context:                Optional context.
            max_steps:              Maximum outer recurrences.

        Returns:
            An ``AdapterRunResult`` with all intermediate steps.
        """
        steps: list[AdapterStepResult] = []
        current_external = initial_external_state

        for k in range(max_steps):
            # 1. Encode
            bavr_state = self.adapter.encode(current_external, context)

            # 2. Engine step
            raw_step = self.engine.step(bavr_state)

            # 3. Build feedback
            feedback = AdapterFeedback.from_step_result(raw_step)
            if raw_step.accepted:
                feedback.terminated_by_budget = False
            elif k == max_steps - 1:
                feedback.terminated_by_budget = True
            else:
                feedback.terminated_by_budget = False

            # 4. Decode state + control
            decoded = self.adapter.decode(raw_step.state, feedback, context)
            control = self.adapter.decode_control(feedback, context)

            step_result = AdapterStepResult(
                external_value=decoded.value,
                control=control,
                feedback=feedback,
                bavr_state=raw_step.state,
                raw_step_result=raw_step,
            )
            steps.append(step_result)

            # 5. Check termination
            if raw_step.accepted:
                return AdapterRunResult(
                    accepted=True,
                    terminated_by_budget=False,
                    steps=steps,
                    final_external_value=decoded.value,
                    final_control=control,
                    final_state=raw_step.state,
                )

            if k == max_steps - 1:
                # Budget exhausted
                return AdapterRunResult(
                    accepted=False,
                    terminated_by_budget=True,
                    steps=steps,
                    final_external_value=decoded.value,
                    final_control=control,
                    final_state=raw_step.state,
                )

            # 6. External transition
            current_external = self.transition.transition(
                current_external,
                decoded.value,
                control,
                context,
            )

        # Should not reach here, but safety fallback
        return AdapterRunResult(
            accepted=False,
            terminated_by_budget=True,
            steps=steps,
            final_state=steps[-1].bavr_state if steps else None,
        )
