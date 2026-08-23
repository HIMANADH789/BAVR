"""Tests for the attention-based state propagator."""

import pytest
import torch

from bavr.core.types import BAVRState
from bavr.propagation import AttentionStatePropagator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_state() -> BAVRState:
    torch.manual_seed(42)
    hidden = torch.randn(4, 16)
    return BAVRState(hidden=hidden, step=0)


@pytest.fixture
def propagator() -> AttentionStatePropagator:
    torch.manual_seed(42)
    return AttentionStatePropagator(hidden_dim=16, num_heads=4)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestAttentionPropagator:
    def test_output_shapes(self, propagator: AttentionStatePropagator, small_state: BAVRState) -> None:
        result = propagator(small_state)
        N, d = small_state.hidden.shape
        assert result.provisional_hidden.shape == (N, d)
        assert result.influence_matrix.shape == (N, N)

    def test_influence_matrix_rows_sum_to_one(
        self, propagator: AttentionStatePropagator, small_state: BAVRState
    ) -> None:
        result = propagator(small_state)
        row_sums = result.influence_matrix.sum(dim=-1)
        torch.testing.assert_close(row_sums, torch.ones_like(row_sums), atol=1e-5, rtol=1e-5)

    def test_influence_matrix_non_negative(
        self, propagator: AttentionStatePropagator, small_state: BAVRState
    ) -> None:
        result = propagator(small_state)
        assert (result.influence_matrix >= 0).all()

    def test_gradients_flow(self, propagator: AttentionStatePropagator, small_state: BAVRState) -> None:
        result = propagator(small_state)
        loss = result.provisional_hidden.sum()
        loss.backward()
        # Check that at least some parameter gradients are non-None
        has_grad = any(p.grad is not None for p in propagator.parameters())
        assert has_grad, "No gradients flowed through the propagator"

    def test_different_num_heads(self) -> None:
        torch.manual_seed(0)
        prop = AttentionStatePropagator(hidden_dim=32, num_heads=2)
        state = BAVRState(hidden=torch.randn(3, 32), step=0)
        result = prop(state)
        assert result.provisional_hidden.shape == (3, 32)
        assert result.influence_matrix.shape == (3, 3)

    def test_incompatible_hidden_dim_num_heads(self) -> None:
        with pytest.raises(ValueError, match="divisible"):
            AttentionStatePropagator(hidden_dim=15, num_heads=4)
