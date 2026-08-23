"""Tests for the gated state corrector."""

import pytest
import torch

from bavr.correction import GatedStateCorrector


class TestGatedStateCorrector:
    @pytest.fixture
    def corrector(self) -> GatedStateCorrector:
        torch.manual_seed(0)
        return GatedStateCorrector(hidden_dim=16, d_delta=8)

    def test_output_shape(self, corrector: GatedStateCorrector) -> None:
        N, d = 4, 16
        h_hat = torch.randn(N, d)
        C_L = torch.randn(N, d)
        z_delta = torch.randn(8)
        h_next = corrector(h_hat, C_L, z_delta)
        assert h_next.shape == (N, d)

    def test_output_finite(self, corrector: GatedStateCorrector) -> None:
        N, d = 4, 16
        h_hat = torch.randn(N, d)
        C_L = torch.randn(N, d)
        z_delta = torch.randn(8)
        h_next = corrector(h_hat, C_L, z_delta)
        assert torch.isfinite(h_next).all()

    def test_gradients_flow(self, corrector: GatedStateCorrector) -> None:
        N, d = 4, 16
        h_hat = torch.randn(N, d, requires_grad=True)
        C_L = torch.randn(N, d)
        z_delta = torch.randn(8)
        h_next = corrector(h_hat, C_L, z_delta)
        h_next.sum().backward()
        has_grad = any(p.grad is not None for p in corrector.parameters())
        assert has_grad
        assert h_hat.grad is not None

    def test_correction_changes_state(self) -> None:
        """The corrector should produce different output when given non-zero corrections."""
        torch.manual_seed(42)
        corrector = GatedStateCorrector(hidden_dim=8, d_delta=4)

        N, d = 3, 8
        h_hat = torch.randn(N, d)
        z_delta = torch.randn(4)

        C_zero = torch.zeros(N, d)
        C_nonzero = torch.randn(N, d) * 2.0

        h_zero = corrector(h_hat, C_zero, z_delta)
        h_nonzero = corrector(h_hat, C_nonzero, z_delta)

        # With zero correction and zero gate init, output ≈ LayerNorm(h_hat)
        # With non-zero correction, output should differ
        assert not torch.allclose(h_zero, h_nonzero, atol=1e-6)
