"""BAVR Engine — the central recurrent state-correction architecture.

The engine orchestrates exactly the BAVR recurrence:

    H^{(k)}
      → Propagation       → H_hat^{(k+1)}
      → Deterministic Eval → Δ^{(k)}
      → Check Acceptance   (accepted → stop)
      → Discrepancy Encode → z_Δ
      → Responsibility     → R^{(k)}
      → Correction Inject  → C^{(k,0)}
      → Correction Transport → C^{(k,L)}
      → State Correction   → H^{(k+1)}
      → next recurrence

The learned components MUST NOT override deterministic acceptance.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from bavr.core.types import (
    BAVRState,
    StepResult,
    RunResult,
)
from bavr.protocol.base import (
    StatePropagator,
    DeterministicProtocol,
    ResponsibilityAttributor,
    DiscrepancyEncoder,
    CorrectionInjector,
    CorrectionTransport,
    StateCorrector,
    StoppingController,
)


class BAVR(nn.Module):
    """The BAVR recurrent state-correction architecture.

    Args:
        propagator:          Continuous state propagation / message flow.
        protocol:            Deterministic protocol evaluation.
        discrepancy_encoder: Encodes Δ into continuous space.
        attributor:          Responsibility attribution.
        injector:            Correction seed injection.
        transporter:         Bidirectional correction transport.
        corrector:           Gated state correction.
        stopping_controller: Decides when to stop the outer recurrence.
    """

    def __init__(
        self,
        *,
        propagator: StatePropagator,
        protocol: DeterministicProtocol,
        discrepancy_encoder: DiscrepancyEncoder,
        attributor: ResponsibilityAttributor,
        injector: CorrectionInjector,
        transporter: CorrectionTransport,
        corrector: StateCorrector,
        stopping_controller: StoppingController,
    ) -> None:
        super().__init__()
        self.propagator = propagator
        self.protocol = protocol
        self.discrepancy_encoder = discrepancy_encoder
        self.attributor = attributor
        self.injector = injector
        self.transporter = transporter
        self.corrector = corrector
        self.stopping_controller = stopping_controller

    def forward(self, state: BAVRState) -> StepResult:
        """Alias for step() to satisfy nn.Module interface."""
        return self.step(state)

    # ------------------------------------------------------------------
    # Single step
    # ------------------------------------------------------------------

    def step(self, state: BAVRState) -> StepResult:
        """Execute one full BAVR recurrence step.

        Args:
            state: Current BAVR state H^{(k)}.

        Returns:
            A ``StepResult`` containing the new state and all intermediate results.
        """
        # 1. PROPAGATE
        propagation_result = self.propagator(state)

        # 2. DETERMINISTIC EVALUATION
        protocol_result = self.protocol.evaluate(
            propagation_result.provisional_hidden
        )

        # 3. CHECK ACCEPTANCE
        if protocol_result.accepted:
            return StepResult(
                state=BAVRState(
                    hidden=propagation_result.provisional_hidden,
                    step=state.step + 1,
                ),
                accepted=True,
                protocol_result=protocol_result,
                propagation_result=propagation_result,
            )

        # 4. ENCODE DISCREPANCY
        z_delta = self.discrepancy_encoder(protocol_result.discrepancy)

        # 5. ATTRIBUTE RESPONSIBILITY
        attribution = self.attributor.attribute(
            provisional_hidden=propagation_result.provisional_hidden,
            discrepancy=protocol_result.discrepancy,
            propagation_result=propagation_result,
        )

        # 6. INJECT CORRECTION
        correction_seed = self.injector.inject(attribution, z_delta)

        # 7. TRANSPORT CORRECTION
        transported_correction = self.transporter(
            correction_seed, propagation_result.influence_matrix
        )

        # 8. CORRECT STATE
        corrected_hidden = self.corrector(
            provisional_hidden=propagation_result.provisional_hidden,
            transported_correction=transported_correction,
            discrepancy_embedding=z_delta,
        )

        return StepResult(
            state=BAVRState(
                hidden=corrected_hidden,
                step=state.step + 1,
            ),
            accepted=False,
            protocol_result=protocol_result,
            propagation_result=propagation_result,
            discrepancy_embedding=z_delta,
            attribution=attribution,
            correction_seed=correction_seed,
            transported_correction=transported_correction,
        )

    # ------------------------------------------------------------------
    # Full run
    # ------------------------------------------------------------------

    def run(
        self,
        initial_state: BAVRState,
        max_steps: int = 10,
    ) -> RunResult:
        """Run the full BAVR recurrence from an initial state.

        Args:
            initial_state: H^{(0)}.
            max_steps:     Maximum number of outer recurrences K_max.

        Returns:
            A ``RunResult`` with the final state and all intermediate steps.
        """
        state = initial_state
        steps: list[StepResult] = []

        for k in range(max_steps):
            result = self.step(state)
            steps.append(result)

            if result.accepted:
                return RunResult(
                    final_state=result.state,
                    accepted=True,
                    terminated_by_budget=False,
                    steps=steps,
                )

            state = result.state

        # Budget exhausted — never falsely claim acceptance
        return RunResult(
            final_state=state,
            accepted=False,
            terminated_by_budget=True,
            steps=steps,
        )
