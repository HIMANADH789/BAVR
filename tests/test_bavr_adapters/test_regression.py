"""Regression tests — verify backward compatibility.

All original adapter functionality must still work.
"""

import torch
from bavr.core.types import BAVRState

from bavr_adapters.core.types import (
    AdapterContext, AdapterFeedback, DecodedOutput, AdapterSession,
    AdapterStepResult, AdapterRunResult,
)
from bavr_adapters.encoding.tensor import TensorStateEncoder
from bavr_adapters.decoding.base import TensorStateDecoder
from bavr_adapters.decoding.control import DefaultControlDecoder, BAVRControl
from bavr_adapters.integration.adapter import BAVRAdapter


class TestBackwardCompatTensor:
    def test_tensor_encode_decode_roundtrip(self):
        enc = TensorStateEncoder()
        dec = TensorStateDecoder()
        ctx = AdapterContext(step=0)

        tensor = torch.randn(4, 16)
        bavr_state = enc.encode(tensor, ctx)
        assert bavr_state.hidden.shape == (4, 16)

        feedback = AdapterFeedback(accepted=True, step=0)
        decoded = dec.decode(bavr_state, feedback)
        assert decoded.shape == (4, 16)
        assert torch.equal(decoded, tensor)


class TestBackwardCompatAdapter:
    def test_adapter_composition(self):
        adapter = BAVRAdapter(
            encoder=TensorStateEncoder(),
            state_decoder=TensorStateDecoder(),
            control_decoder=DefaultControlDecoder(),
        )

        tensor = torch.randn(4, 16)
        bavr_state = adapter.encode(tensor)
        assert bavr_state.hidden.shape == (4, 16)

        feedback = AdapterFeedback(accepted=False, step=1)
        decoded = adapter.decode(bavr_state, feedback)
        assert isinstance(decoded, DecodedOutput)

        control = adapter.decode_control(feedback)
        assert isinstance(control, BAVRControl)
        assert control.should_continue is True


class TestBackwardCompatSession:
    def test_session_creation(self):
        session = AdapterSession()
        assert session.current_step == 0
        assert session.history == []
