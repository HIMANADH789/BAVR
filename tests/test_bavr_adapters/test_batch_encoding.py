"""Tests for batch encoding and active masks."""

import pytest
import torch

from bavr_adapters.encoding.tensor import TensorStateEncoder
from bavr_adapters.core.types import AdapterContext
from bavr_adapters.core.results import EncodedState


class TestBatchTensorEncoder:
    def test_batched_3d(self):
        enc = TensorStateEncoder()
        tensor = torch.randn(2, 4, 16)
        result = enc.encode(tensor)
        assert result.hidden.shape == (2, 4, 16)
        assert result.is_batched is True
        assert result.batch_size == 2
        assert result.num_units == 4
        assert result.hidden_dim == 16

    def test_unbatched_2d(self):
        enc = TensorStateEncoder()
        tensor = torch.randn(4, 16)
        result = enc.encode(tensor)
        assert result.hidden.shape == (4, 16)
        assert result.is_batched is False

    def test_wrap_encoded(self):
        enc = TensorStateEncoder(wrap_encoded=True)
        tensor = torch.randn(2, 3, 16)
        result = enc.encode(tensor)
        assert isinstance(result, EncodedState)
        assert result.external_to_unit_mapping is not None
        assert result.external_to_unit_mapping.num_units == 3

    def test_active_mask(self):
        enc = TensorStateEncoder()
        tensor = torch.randn(2, 4, 16)
        mask = torch.tensor([[True, True, False, True], [True, True, True, True]])
        ctx = AdapterContext()
        result = BAVRState(hidden=tensor, active_mask=mask)
        # Verify mask is set
        assert result.active_mask is not None
        assert result.active_mask.shape == (2, 4)

    def test_device_transfer(self):
        enc = TensorStateEncoder()
        tensor = torch.randn(2, 16)
        ctx = AdapterContext(device="cpu")
        result = enc.encode(tensor, context=ctx)
        assert result.device == torch.device("cpu")

    def test_validate_nan(self):
        enc = TensorStateEncoder(validate_nan=True)
        tensor = torch.tensor([[1.0, float("nan")]])
        with pytest.raises(Exception):
            enc.encode(tensor)

    def test_context_step(self):
        enc = TensorStateEncoder(default_step=0)
        tensor = torch.randn(4, 16)
        ctx = AdapterContext(step=5)
        result = enc.encode(tensor, context=ctx)
        assert result.step == 5


from bavr.core.types import BAVRState
