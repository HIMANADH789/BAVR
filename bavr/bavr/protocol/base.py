"""Abstract interfaces for the BAVR architectural components.

These define the contract that every concrete component must satisfy.
Application-specific instantiations may replace any module independently.
"""

from __future__ import annotations

import abc
import torch

from bavr.core.types import (
    BAVRState,
    Discrepancy,
    PropagationResult,
    ProtocolResult,
    AttributionResult,
)


# ---------------------------------------------------------------------------
# A. State Propagator
# ---------------------------------------------------------------------------

class StatePropagator(abc.ABC):
    """Produces candidate next states from the current state system."""

    @abc.abstractmethod
    def forward(self, state: BAVRState) -> PropagationResult:
        """Propagate current states into provisional candidates.

        Args:
            state: Current BAVR state H^{(k)}.

        Returns:
            A ``PropagationResult`` containing H_hat^{(k+1)} and A^{(k)}.
        """
        ...


# ---------------------------------------------------------------------------
# B. Deterministic Protocol
# ---------------------------------------------------------------------------

class DeterministicProtocol(abc.ABC):
    """Evaluates a candidate state against a deterministic protocol Π.

    The protocol is **not** a learned module of BAVR.  It is an external
    deterministic evaluator that decides acceptance or rejection.  The neural
    components of BAVR cannot override the protocol's decision.
    """

    @abc.abstractmethod
    def evaluate(
        self, provisional_hidden: torch.Tensor
    ) -> ProtocolResult:
        """Evaluate the provisional state against the protocol.

        Args:
            provisional_hidden: H_hat^{(k+1)}, shape [N, d].

        Returns:
            A ``ProtocolResult`` with acceptance flag and discrepancy.
        """
        ...


class DifferentiableProtocolMixin(abc.ABC):
    """Optional capability: a protocol that exposes a differentiable scalar objective.

    Protocols that are fully differentiable can expose this method so that
    gradient-based responsibility attribution can operate through them.

    Non-differentiable protocols (symbolic checkers, programmatic validators)
    must **not** implement this method.  The ``GradientResponsibilityAttributor``
    will raise ``NotImplementedError`` when the protocol lacks this capability.
    """

    @abc.abstractmethod
    def differentiable_objective(
        self, provisional_hidden: torch.Tensor
    ) -> torch.Tensor:
        """Return a scalar objective that is small when the protocol is satisfied.

        Minimising this objective pushes H_hat toward protocol compliance.

        Args:
            provisional_hidden: H_hat^{(k+1)}, shape [N, d].

        Returns:
            A scalar (0-D) tensor that is differentiable w.r.t. its input.
        """
        ...


# ---------------------------------------------------------------------------
# C. Responsibility Attributor
# ---------------------------------------------------------------------------

class ResponsibilityAttributor(abc.ABC):
    """Determines where in the state system a discrepancy originated."""

    @abc.abstractmethod
    def attribute(
        self,
        provisional_hidden: torch.Tensor,
        discrepancy: Discrepancy,
        propagation_result: PropagationResult,
    ) -> AttributionResult:
        """Attribute responsibility for the observed discrepancy.

        Args:
            provisional_hidden: H_hat^{(k+1)}.
            discrepancy:        The structured discrepancy Δ^{(k)}.
            propagation_result: Propagation result (includes A^{(k)}).

        Returns:
            An ``AttributionResult`` with node (and optionally edge) scores.
        """
        ...


# ---------------------------------------------------------------------------
# D. Discrepancy Encoder
# ---------------------------------------------------------------------------

class DiscrepancyEncoder(torch.nn.Module):
    """Embeds a deterministic discrepancy into a continuous correction signal.

    Maps Δ ∈ R^M  →  z_Δ ∈ R^{d_Δ}.
    """

    @abc.abstractmethod
    def forward(self, discrepancy: Discrepancy) -> torch.Tensor:
        """Encode the discrepancy.

        Args:
            discrepancy: The structured discrepancy.

        Returns:
            A tensor z_Δ of shape [d_delta].
        """
        ...


# ---------------------------------------------------------------------------
# E. Correction Injector
# ---------------------------------------------------------------------------

class CorrectionInjector(torch.nn.Module):
    """Converts discrepancy embedding + attribution into correction seeds."""

    @abc.abstractmethod
    def inject(
        self,
        attribution: AttributionResult,
        discrepancy_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the initial correction seeds C^{(k,0)}.

        Args:
            attribution:           Responsibility scores R^{(k)}.
            discrepancy_embedding: z_Δ.

        Returns:
            C^{(k,0)} ∈ R^{N × d}.
        """
        ...


# ---------------------------------------------------------------------------
# F. Correction Transport
# ---------------------------------------------------------------------------

class CorrectionTransport(torch.nn.Module):
    """Propagates correction signals through the information-flow graph."""

    @abc.abstractmethod
    def forward(
        self,
        correction_seed: torch.Tensor,
        influence_matrix: torch.Tensor,
    ) -> torch.Tensor:
        """Transport corrections over L internal steps.

        Args:
            correction_seed:  C^{(k,0)} ∈ R^{N × d}.
            influence_matrix: A^{(k)} ∈ R^{N × N}.

        Returns:
            C^{(k,L)} ∈ R^{N × d}.
        """
        ...


# ---------------------------------------------------------------------------
# G. State Corrector
# ---------------------------------------------------------------------------

class StateCorrector(torch.nn.Module):
    """Applies the transported correction to the provisional state."""

    @abc.abstractmethod
    def forward(
        self,
        provisional_hidden: torch.Tensor,
        transported_correction: torch.Tensor,
        discrepancy_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the corrected next state H^{(k+1)}.

        Args:
            provisional_hidden:     H_hat^{(k+1)}.
            transported_correction: C^{(k,L)}.
            discrepancy_embedding: z_Δ.

        Returns:
            H^{(k+1)} ∈ R^{N × d}.
        """
        ...


# ---------------------------------------------------------------------------
# H. Stopping Controller
# ---------------------------------------------------------------------------

class StoppingController(abc.ABC):
    """Decides whether the outer BAVR recurrence should continue or stop."""

    @abc.abstractmethod
    def should_stop(
        self,
        protocol_result: ProtocolResult,
        step: int,
    ) -> bool:
        """Return True when the recurrence should halt.

        The **primary** stopping condition is ``protocol_result.accepted``.
        The controller may also enforce a maximum budget.
        """
        ...
