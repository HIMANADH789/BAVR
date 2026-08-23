"""Tests for state encoders — tensor and structured."""

import pytest
import torch

from bavr_adapters.encoding.tensor import TensorStateEncoder
from bavr_adapters.encoding.structured import (
    CallableUnitEncoder,
    StructuredStateEncoder,
)
from bavr_adapters.core.types import AdapterContext


# ---------------------------------------------------------------------------
# TensorStateEncoder
# ---------------------------------------------------------------------------

class TestTensorStateEncoder:
    @pytest.fixture
    def encoder(self) -> TensorStateEncoder:
        return TensorStateEncoder()

    def test_valid_2d(self, encoder: TensorStateEncoder) -> None:
        t = torch.randn(4, 16)
        state = encoder.encode(t)
        assert state.hidden.shape == (4, 16)
        assert state.step == 0

    def test_invalid_1d(self, encoder: TensorStateEncoder) -> None:
        with pytest.raises((ValueError, Exception)):
            encoder.encode(torch.randn(16))

    def test_batched_3d(self, encoder: TensorStateEncoder) -> None:
        # 3D is now accepted as batched input
        result = encoder.encode(torch.randn(2, 3, 4))
        assert result.hidden.shape == (2, 3, 4)

    def test_non_tensor(self, encoder: TensorStateEncoder) -> None:
        with pytest.raises(TypeError, match="torch.Tensor"):
            encoder.encode("not a tensor")

    def test_step_from_context(self) -> None:
        enc = TensorStateEncoder(default_step=0)
        ctx = AdapterContext(step=5)
        state = enc.encode(torch.randn(2, 8), context=ctx)
        assert state.step == 5

    def test_step_from_default(self) -> None:
        enc = TensorStateEncoder(default_step=3)
        state = enc.encode(torch.randn(2, 8))
        assert state.step == 3

    def test_round_trip_shape(self) -> None:
        enc = TensorStateEncoder()
        t = torch.randn(6, 12)
        state = enc.encode(t)
        assert state.num_units == 6
        assert state.hidden_dim == 12


# ---------------------------------------------------------------------------
# CallableUnitEncoder
# ---------------------------------------------------------------------------

class TestCallableUnitEncoder:
    def test_valid(self) -> None:
        def fn(unit, ctx):
            return torch.tensor([1.0, 2.0, 3.0])

        enc = CallableUnitEncoder(fn)
        result = enc.encode_unit("test")
        assert result.shape == (3,)

    def test_non_tensor_return(self) -> None:
        def fn(unit, ctx):
            return "not a tensor"

        enc = CallableUnitEncoder(fn)
        with pytest.raises(TypeError, match="torch.Tensor"):
            enc.encode_unit("test")

    def test_non_1d_return(self) -> None:
        def fn(unit, ctx):
            return torch.randn(3, 4)

        enc = CallableUnitEncoder(fn)
        with pytest.raises(ValueError, match="1-D"):
            enc.encode_unit("test")


# ---------------------------------------------------------------------------
# StructuredStateEncoder
# ---------------------------------------------------------------------------

class TestStructuredStateEncoder:
    def _make_encoder(self, d: int = 8):
        def unit_fn(unit, ctx):
            torch.manual_seed(hash(unit) % (2**31))
            return torch.randn(d)

        return StructuredStateEncoder(
            unit_encoder=CallableUnitEncoder(unit_fn)
        )

    def test_valid_sequence(self) -> None:
        enc = self._make_encoder(d=8)
        state = enc.encode(["a", "b", "c"])
        assert state.hidden.shape == (3, 8)

    def test_non_sequence(self) -> None:
        enc = self._make_encoder()
        with pytest.raises(TypeError, match="list or tuple"):
            enc.encode("not a list")

    def test_empty_sequence(self) -> None:
        enc = self._make_encoder()
        with pytest.raises(ValueError, match="at least one"):
            enc.encode([])

    def test_mismatched_dimensions(self) -> None:
        def bad_encoder(unit, ctx):
            if unit == "a":
                return torch.randn(8)
            return torch.randn(10)

        enc = StructuredStateEncoder(unit_encoder=CallableUnitEncoder(bad_encoder))
        with pytest.raises(ValueError, match="equal dimension"):
            enc.encode(["a", "b"])

    def test_gradients_not_detached(self) -> None:
        def diff_encoder(unit, ctx):
            return torch.randn(4, requires_grad=True)

        enc = StructuredStateEncoder(unit_encoder=CallableUnitEncoder(diff_encoder))
        state = enc.encode(["x"])
        # The hidden state should have grad_fn or require grad
        assert state.hidden.requires_grad or state.hidden.grad_fn is not None
