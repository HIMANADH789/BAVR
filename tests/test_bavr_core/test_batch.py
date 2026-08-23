"""Tests for batch support across all components."""

import pytest
import torch

from bavr.core.types import BAVRState, Discrepancy, PropagationResult, AttributionResult
from bavr.propagation.attention import AttentionStatePropagator
from bavr.discrepancy.encoder import MLPDiscrepancyEncoder
from bavr.correction.injection import WeightedCorrectionInjector
from bavr.correction.transport import BidirectionalCorrectionTransport
from bavr.correction.update import GatedStateCorrector


class TestBatchState:
    def test_unbatched_state(self):
        state = BAVRState(hidden=torch.randn(4, 16), step=0)
        assert state.is_batched is False
        assert state.num_units == 4
        assert state.hidden_dim == 16

    def test_batched_state(self):
        state = BAVRState(hidden=torch.randn(2, 4, 16), step=0)
        assert state.is_batched is True
        assert state.batch_size == 2
        assert state.num_units == 4
        assert state.hidden_dim == 16

    def test_active_mask_unbatched(self):
        mask = torch.tensor([True, True, False, True])
        state = BAVRState(hidden=torch.randn(4, 16), step=0, active_mask=mask)
        assert state.active_mask is not None

    def test_active_mask_batched(self):
        mask = torch.tensor([[True, True, False], [True, True, True]])
        state = BAVRState(hidden=torch.randn(2, 3, 16), step=0, active_mask=mask)
        assert state.active_mask.shape == (2, 3)

    def test_invalid_mask_shape(self):
        with pytest.raises(ValueError):
            BAVRState(hidden=torch.randn(4, 16), step=0, active_mask=torch.zeros(3))


class TestBatchPropagation:
    def test_unbatched(self):
        prop = AttentionStatePropagator(hidden_dim=16)
        state = BAVRState(hidden=torch.randn(4, 16))
        result = prop(state)
        assert result.provisional_hidden.shape == (4, 16)
        assert result.influence_matrix.shape == (4, 4)

    def test_batched(self):
        prop = AttentionStatePropagator(hidden_dim=16)
        state = BAVRState(hidden=torch.randn(2, 4, 16))
        result = prop(state)
        assert result.provisional_hidden.shape == (2, 4, 16)
        assert result.influence_matrix.shape == (2, 4, 4)

    def test_masked_unbatched(self):
        prop = AttentionStatePropagator(hidden_dim=16)
        mask = torch.tensor([True, True, False, True])
        state = BAVRState(hidden=torch.randn(4, 16), active_mask=mask)
        result = prop(state)
        # Inactive unit should be zeroed
        assert result.provisional_hidden[2].abs().sum() == 0.0

    def test_masked_batched(self):
        prop = AttentionStatePropagator(hidden_dim=16)
        mask = torch.tensor([[True, False], [True, True]])
        state = BAVRState(hidden=torch.randn(2, 2, 16), active_mask=mask)
        result = prop(state)
        # First batch, inactive unit should be zeroed
        assert result.provisional_hidden[0, 1].abs().sum() == 0.0
        # Second batch, all active
        assert result.provisional_hidden[1].abs().sum() > 0.0


class TestBatchDiscrepancy:
    def test_unbatched(self):
        disc = Discrepancy(values=torch.tensor([1.0, 2.0, 3.0]))
        assert disc.is_batched is False

    def test_batched(self):
        disc = Discrepancy(values=torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        assert disc.is_batched is True
        assert disc.num_violations == 2


class TestBatchEncoder:
    def test_unbatched(self):
        enc = MLPDiscrepancyEncoder(discrepancy_dim=3, d_delta=8)
        disc = Discrepancy(values=torch.tensor([1.0, 2.0, 3.0]))
        z = enc(disc)
        assert z.shape == (8,)

    def test_batched(self):
        enc = MLPDiscrepancyEncoder(discrepancy_dim=3, d_delta=8)
        disc = Discrepancy(values=torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
        z = enc(disc)
        assert z.shape == (2, 8)


class TestBatchInjection:
    def test_unbatched(self):
        inj = WeightedCorrectionInjector(d_delta=8, hidden_dim=16)
        attr = AttributionResult(node_scores=torch.tensor([0.6, 0.4]))
        z = torch.randn(8)
        C0 = inj.inject(attr, z)
        assert C0.shape == (2, 16)

    def test_batched(self):
        inj = WeightedCorrectionInjector(d_delta=8, hidden_dim=16)
        attr = AttributionResult(node_scores=torch.tensor([[0.6, 0.4], [0.3, 0.7]]))
        z = torch.randn(2, 8)
        C0 = inj.inject(attr, z)
        assert C0.shape == (2, 2, 16)


class TestBatchTransport:
    def test_unbatched(self):
        t = BidirectionalCorrectionTransport(hidden_dim=16)
        C = torch.randn(4, 16)
        A = torch.softmax(torch.randn(4, 4), dim=-1)
        out = t(C, A)
        assert out.shape == (4, 16)

    def test_batched(self):
        t = BidirectionalCorrectionTransport(hidden_dim=16)
        C = torch.randn(2, 4, 16)
        A = torch.softmax(torch.randn(2, 4, 4), dim=-1)
        out = t(C, A)
        assert out.shape == (2, 4, 16)


class TestBatchCorrector:
    def test_unbatched(self):
        c = GatedStateCorrector(hidden_dim=16, d_delta=8)
        h = torch.randn(4, 16)
        corr = torch.randn(4, 16)
        z = torch.randn(8)
        out = c(h, corr, z)
        assert out.shape == (4, 16)

    def test_batched(self):
        c = GatedStateCorrector(hidden_dim=16, d_delta=8)
        h = torch.randn(2, 4, 16)
        corr = torch.randn(2, 4, 16)
        z = torch.randn(2, 8)
        out = c(h, corr, z)
        assert out.shape == (2, 4, 16)
