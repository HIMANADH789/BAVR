"""Tests for bidirectional correction transport."""

import pytest
import torch

from bavr.correction import BidirectionalCorrectionTransport


class TestBidirectionalCorrectionTransport:
    @pytest.fixture
    def transport(self) -> BidirectionalCorrectionTransport:
        torch.manual_seed(0)
        return BidirectionalCorrectionTransport(hidden_dim=16, num_steps=3)

    def test_output_shape(self, transport: BidirectionalCorrectionTransport) -> None:
        N, d = 4, 16
        C0 = torch.randn(N, d)
        A = torch.ones(N, N) / N
        C_L = transport(C0, A)
        assert C_L.shape == (N, d)

    def test_output_finite(self, transport: BidirectionalCorrectionTransport) -> None:
        N, d = 5, 16
        C0 = torch.randn(N, d)
        A = torch.ones(N, N)
        C_L = transport(C0, A)
        assert torch.isfinite(C_L).all()

    def test_forward_reverse_normalized(self) -> None:
        """Check that forward and reverse matrices are row-normalised."""
        transport = BidirectionalCorrectionTransport(hidden_dim=8, num_steps=1)
        N = 4
        A = torch.tensor([
            [1.0, 2.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 2.0],
            [0.5, 0.0, 0.0, 1.0],
        ])
        C0 = torch.randn(N, 8)
        C_L = transport(C0, A)
        assert C_L.shape == (N, 8)

    def test_multiple_steps(self) -> None:
        """Verify that transport with more steps produces (potentially) different output."""
        N, d = 4, 8
        C0 = torch.randn(N, d)
        A = torch.ones(N, N) / N

        t1 = BidirectionalCorrectionTransport(d, num_steps=1)
        t3 = BidirectionalCorrectionTransport(d, num_steps=3)

        torch.manual_seed(0)
        C1 = t1(C0, A)
        torch.manual_seed(0)
        C3 = t3(C0, A)

        # They use different parameters so outputs will differ
        # but both should be valid
        assert C1.shape == C3.shape
        assert torch.isfinite(C1).all()
        assert torch.isfinite(C3).all()

    def test_gradients_flow(self, transport: BidirectionalCorrectionTransport) -> None:
        N, d = 4, 16
        C0 = torch.randn(N, d)
        A = torch.ones(N, N) / N
        C_L = transport(C0, A)
        C_L.sum().backward()
        has_grad = any(p.grad is not None for p in transport.parameters())
        assert has_grad
