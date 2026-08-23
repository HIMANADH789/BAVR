"""Tests for EncodedState."""

import torch
from bavr.core.types import BAVRState
from bavr_adapters.core.results import EncodedState
from bavr_adapters.core.mapping import StateMapping


class TestEncodedState:
    def test_basic(self):
        bs = BAVRState(hidden=torch.randn(4, 16), step=0)
        es = EncodedState(bavr_state=bs)
        assert es.num_units == 4
        assert es.hidden_dim == 16
        assert es.is_batched is False

    def test_with_mapping(self):
        bs = BAVRState(hidden=torch.randn(3, 16))
        m = StateMapping.from_ids(["a", "b", "c"])
        es = EncodedState(bavr_state=bs, external_to_unit_mapping=m)
        assert es.external_to_unit_mapping.num_units == 3

    def test_batched(self):
        bs = BAVRState(hidden=torch.randn(2, 4, 16))
        es = EncodedState(bavr_state=bs)
        assert es.is_batched is True
        assert es.batch_size == 2
