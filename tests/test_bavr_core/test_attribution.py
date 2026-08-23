"""Tests for gradient responsibility attribution."""

import pytest
import torch

from bavr.core.types import BAVRState, Discrepancy, PropagationResult
from bavr.protocol import DeterministicProtocol, DifferentiableProtocolMixin
from bavr.attribution import GradientResponsibilityAttributor


# ---------------------------------------------------------------------------
# Toy differentiable protocol for attribution tests
# ---------------------------------------------------------------------------

class SimpleDiffProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
    """Sum-of-norms protocol with differentiable objective."""

    def __init__(self, threshold: float = 5.0) -> None:
        self.threshold = threshold

    def evaluate(self, provisional_hidden: torch.Tensor) -> "ProtocolResult":
        from bavr.core.types import ProtocolResult
        norms = provisional_hidden.norm(dim=-1)
        total = norms.sum()
        accepted = float(total) <= self.threshold
        delta = torch.tensor([max(0.0, float(total) - self.threshold)])
        return ProtocolResult(
            accepted=accepted,
            discrepancy=Discrepancy(values=delta),
        )

    def differentiable_objective(self, provisional_hidden: torch.Tensor) -> torch.Tensor:
        norms = provisional_hidden.norm(dim=-1)
        return torch.relu(norms.sum() - self.threshold)


class NonDiffProtocol(DeterministicProtocol):
    def evaluate(self, provisional_hidden: torch.Tensor) -> "ProtocolResult":
        from bavr.core.types import ProtocolResult
        delta = torch.tensor([1.0])
        return ProtocolResult(accepted=False, discrepancy=Discrepancy(values=delta))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGradientAttribution:
    @pytest.fixture
    def setup(self):
        torch.manual_seed(0)
        protocol = SimpleDiffProtocol(threshold=1.0)
        attributor = GradientResponsibilityAttributor(protocol)

        N, d = 4, 8
        h_hat = torch.randn(N, d) * 5.0  # large values → violation
        h_hat.requires_grad_(True)

        state = BAVRState(hidden=torch.randn(N, d), step=0)
        discrepancy = Discrepancy(values=torch.tensor([3.5]))
        influence = torch.ones(N, N) / N
        prop_result = PropagationResult(
            provisional_hidden=h_hat,
            influence_matrix=influence,
        )
        return attributor, h_hat, discrepancy, prop_result

    def test_node_scores_shape(self, setup) -> None:
        attributor, h_hat, disc, prop_result = setup
        result = attributor.attribute(h_hat, disc, prop_result)
        assert result.node_scores.shape == (4,)

    def test_non_negative(self, setup) -> None:
        attributor, h_hat, disc, prop_result = setup
        result = attributor.attribute(h_hat, disc, prop_result)
        assert (result.node_scores >= 0).all()

    def test_normalized(self, setup) -> None:
        attributor, h_hat, disc, prop_result = setup
        result = attributor.attribute(h_hat, disc, prop_result)
        total = result.node_scores.sum().item()
        assert abs(total - 1.0) < 1e-4, f"Scores sum to {total}, expected ≈ 1.0"

    def test_non_differentiable_raises(self) -> None:
        torch.manual_seed(0)
        protocol = NonDiffProtocol()
        attributor = GradientResponsibilityAttributor(protocol)

        N, d = 4, 8
        h_hat = torch.randn(N, d)
        disc = Discrepancy(values=torch.tensor([1.0]))
        prop_result = PropagationResult(
            provisional_hidden=h_hat,
            influence_matrix=torch.ones(N, N) / N,
        )

        with pytest.raises(RuntimeError, match="differentiable"):
            attributor.attribute(h_hat, disc, prop_result)
