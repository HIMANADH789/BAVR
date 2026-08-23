"""Tests for deterministic protocol interfaces and a toy protocol."""

import pytest
import torch

from bavr.core.types import Discrepancy


# ---------------------------------------------------------------------------
# Toy protocol for testing
# ---------------------------------------------------------------------------

from bavr.protocol import DeterministicProtocol, DifferentiableProtocolMixin


class ToyProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
    """Protocol: sum of norms must be ≤ threshold."""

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
            discrepancy=Discrepancy(values=delta, labels=["excess"]),
            metadata={"total_norm": float(total)},
        )

    def differentiable_objective(self, provisional_hidden: torch.Tensor) -> torch.Tensor:
        norms = provisional_hidden.norm(dim=-1)
        total = norms.sum()
        return torch.relu(total - self.threshold)


class NonDiffProtocol(DeterministicProtocol):
    """Non-differentiable protocol for testing."""

    def evaluate(self, provisional_hidden: torch.Tensor) -> "ProtocolResult":
        from bavr.core.types import ProtocolResult
        # Accept if first element > 0 (simple check)
        accepted = bool(provisional_hidden[0, 0] > 0)
        delta = torch.tensor([0.0 if accepted else 1.0])
        return ProtocolResult(
            accepted=accepted,
            discrepancy=Discrepancy(values=delta),
        )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestToyProtocol:
    def test_accepted(self) -> None:
        proto = ToyProtocol(threshold=100.0)
        H = torch.randn(4, 16) * 0.01  # small values → total norm ≪ 100
        result = proto.evaluate(H)
        assert result.accepted is True

    def test_rejected(self) -> None:
        proto = ToyProtocol(threshold=1.0)
        H = torch.randn(4, 16) * 10.0  # large values → total norm ≫ 1
        result = proto.evaluate(H)
        assert result.accepted is False

    def test_discrepancy_shape(self) -> None:
        proto = ToyProtocol()
        H = torch.randn(4, 16)
        result = proto.evaluate(H)
        assert result.discrepancy.values.ndim == 1
        assert result.discrepancy.values.numel() == 1

    def test_differentiable_objective(self) -> None:
        proto = ToyProtocol(threshold=5.0)
        H = torch.randn(4, 16, requires_grad=True)
        obj = proto.differentiable_objective(H)
        assert obj.ndim == 0  # scalar
        obj.backward()
        assert H.grad is not None


class TestNonDifferentiableProtocol:
    def test_no_differentiable_objective(self) -> None:
        proto = NonDiffProtocol()
        assert not isinstance(proto, DifferentiableProtocolMixin)
