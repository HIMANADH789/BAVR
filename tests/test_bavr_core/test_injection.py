"""Tests for the weighted correction injector."""

import pytest
import torch

from bavr.core.types import AttributionResult
from bavr.correction import WeightedCorrectionInjector


class TestWeightedCorrectionInjector:
    @pytest.fixture
    def injector(self) -> WeightedCorrectionInjector:
        torch.manual_seed(0)
        return WeightedCorrectionInjector(d_delta=8, hidden_dim=16)

    def test_output_shape(self, injector: WeightedCorrectionInjector) -> None:
        N = 5
        r = torch.ones(N) / N
        z_delta = torch.randn(8)
        C0 = injector.inject(AttributionResult(node_scores=r), z_delta)
        assert C0.shape == (N, 16)

    def test_output_finite(self, injector: WeightedCorrectionInjector) -> None:
        N = 3
        r = torch.tensor([0.5, 0.3, 0.2])
        z_delta = torch.randn(8)
        C0 = injector.inject(AttributionResult(node_scores=r), z_delta)
        assert torch.isfinite(C0).all()

    def test_higher_responsibility_larger_correction(self) -> None:
        torch.manual_seed(42)
        injector = WeightedCorrectionInjector(d_delta=8, hidden_dim=16)
        z_delta = torch.randn(8)

        # Attribution: unit 0 gets all responsibility
        r_concentrated = torch.tensor([1.0, 0.0, 0.0])
        C0_conc = injector.inject(AttributionResult(node_scores=r_concentrated), z_delta)

        # Attribution: equal responsibility
        r_equal = torch.tensor([1 / 3, 1 / 3, 1 / 3])
        C0_equal = injector.inject(AttributionResult(node_scores=r_equal), z_delta)

        # Unit 0 should have larger magnitude with concentrated attribution
        assert C0_conc[0].norm() > C0_equal[0].norm()

    def test_gradients_flow(self, injector: WeightedCorrectionInjector) -> None:
        N = 4
        r = torch.ones(N) / N
        z_delta = torch.randn(8)
        C0 = injector.inject(AttributionResult(node_scores=r), z_delta)
        C0.sum().backward()
        has_grad = any(p.grad is not None for p in injector.parameters())
        assert has_grad
