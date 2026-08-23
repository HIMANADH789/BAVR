"""Tests for the discrepancy encoder and types."""

import pytest
import torch

from bavr.core.types import Discrepancy
from bavr.discrepancy import MLPDiscrepancyEncoder


class TestDiscrepancyType:
    def test_valid(self) -> None:
        d = Discrepancy(values=torch.tensor([0.5, 0.0, 1.2]))
        assert d.num_violations == 3

    def test_labels_mismatch(self) -> None:
        with pytest.raises(ValueError, match="labels length"):
            Discrepancy(values=torch.tensor([1.0]), labels=["a", "b"])

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            Discrepancy(values=torch.tensor([]))


class TestMLPDiscrepancyEncoder:
    def test_output_shape(self) -> None:
        torch.manual_seed(0)
        encoder = MLPDiscrepancyEncoder(discrepancy_dim=3, hidden_dim=16, d_delta=8)
        d = Discrepancy(values=torch.tensor([1.0, 0.5, 0.0]))
        z = encoder(d)
        assert z.shape == (8,)

    def test_output_finite(self) -> None:
        torch.manual_seed(0)
        encoder = MLPDiscrepancyEncoder(discrepancy_dim=5, hidden_dim=32, d_delta=16)
        d = Discrepancy(values=torch.randn(5).abs())
        z = encoder(d)
        assert torch.isfinite(z).all()

    def test_gradients_flow(self) -> None:
        torch.manual_seed(0)
        encoder = MLPDiscrepancyEncoder(discrepancy_dim=2, hidden_dim=8, d_delta=4)
        d = Discrepancy(values=torch.tensor([1.0, 0.5]))
        z = encoder(d)
        z.sum().backward()
        has_grad = any(p.grad is not None for p in encoder.parameters())
        assert has_grad
