"""Tests for state and control decoders."""

import pytest
import torch

from bavr.core.types import BAVRState, Discrepancy, AttributionResult
from bavr_adapters.core.types import AdapterContext, AdapterFeedback
from bavr_adapters.decoding.base import TensorStateDecoder
from bavr_adapters.decoding.structured import StructuredStateDecoder
from bavr_adapters.decoding.control import BAVRControl, DefaultControlDecoder
from bavr_adapters.core.interfaces import UnitDecoder


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_feedback(
    accepted: bool = False,
    step: int = 0,
    terminated_by_budget: bool = False,
    with_attribution: bool = True,
) -> AdapterFeedback:
    disc = Discrepancy(values=torch.tensor([1.0]))
    attr = AttributionResult(node_scores=torch.tensor([1.0])) if with_attribution else None
    return AdapterFeedback(
        accepted=accepted,
        step=step,
        terminated_by_budget=terminated_by_budget,
        discrepancy=disc,
        attribution=attr,
    )


# ---------------------------------------------------------------------------
# TensorStateDecoder
# ---------------------------------------------------------------------------

class TestTensorStateDecoder:
    def test_returns_hidden(self) -> None:
        dec = TensorStateDecoder()
        H = torch.randn(3, 8)
        state = BAVRState(hidden=H, step=1)
        fb = _make_feedback()
        result = dec.decode(state, fb)
        assert result is H  # same object, no copy

    def test_clone_mode(self) -> None:
        dec = TensorStateDecoder(clone=True)
        H = torch.randn(3, 8)
        state = BAVRState(hidden=H)
        fb = _make_feedback()
        result = dec.decode(state, fb)
        assert result is not H
        assert torch.equal(result, H)


# ---------------------------------------------------------------------------
# StructuredStateDecoder
# ---------------------------------------------------------------------------

class _EchoUnitDecoder(UnitDecoder):
    def decode_unit(self, hidden, feedback, unit_index, context=None):
        return f"unit_{unit_index}_norm={hidden.norm().item():.3f}"


class TestStructuredStateDecoder:
    def test_correct_count(self) -> None:
        dec = StructuredStateDecoder(unit_decoder=_EchoUnitDecoder())
        state = BAVRState(hidden=torch.randn(4, 8))
        fb = _make_feedback()
        result = dec.decode(state, fb)
        assert len(result) == 4

    def test_unit_indices(self) -> None:
        dec = StructuredStateDecoder(unit_decoder=_EchoUnitDecoder())
        state = BAVRState(hidden=torch.randn(3, 8))
        fb = _make_feedback()
        result = dec.decode(state, fb)
        for i, val in enumerate(result):
            assert f"unit_{i}" in val

    def test_feedback_available(self) -> None:
        """Verify the decoder receives feedback."""
        received_feedback = []

        class RecordingDecoder(UnitDecoder):
            def decode_unit(self, hidden, feedback, unit_index, context=None):
                received_feedback.append(feedback)
                return unit_index

        dec = StructuredStateDecoder(unit_decoder=RecordingDecoder())
        state = BAVRState(hidden=torch.randn(2, 8))
        fb = _make_feedback()
        dec.decode(state, fb)
        assert len(received_feedback) == 2
        assert all(f is fb for f in received_feedback)


# ---------------------------------------------------------------------------
# DefaultControlDecoder
# ---------------------------------------------------------------------------

class TestDefaultControlDecoder:
    @pytest.fixture
    def decoder(self) -> DefaultControlDecoder:
        return DefaultControlDecoder()

    def test_accepted_no_continue(self, decoder: DefaultControlDecoder) -> None:
        fb = _make_feedback(accepted=True)
        ctrl = decoder.decode_control(fb)
        assert isinstance(ctrl, BAVRControl)
        assert ctrl.accepted is True
        assert ctrl.should_continue is False

    def test_rejected_continues(self, decoder: DefaultControlDecoder) -> None:
        fb = _make_feedback(accepted=False, terminated_by_budget=False)
        ctrl = decoder.decode_control(fb)
        assert ctrl.should_continue is True

    def test_budget_exhausted_no_continue(self, decoder: DefaultControlDecoder) -> None:
        fb = _make_feedback(accepted=False, terminated_by_budget=True)
        ctrl = decoder.decode_control(fb)
        assert ctrl.should_continue is False
        assert ctrl.terminated_by_budget is True

    def test_no_invented_correction(self, decoder: DefaultControlDecoder) -> None:
        """Accepted path should not have correction tensors."""
        fb = _make_feedback(accepted=True, with_attribution=False)
        ctrl = decoder.decode_control(fb)
        assert ctrl.correction_seed is None
        assert ctrl.transported_correction is None
        assert ctrl.node_responsibility is None

    def test_correction_present_when_rejected(self, decoder: DefaultControlDecoder) -> None:
        attr = AttributionResult(node_scores=torch.tensor([0.5, 0.5]))
        fb = _make_feedback(accepted=False, with_attribution=True)
        fb.correction_seed = torch.randn(2, 8)
        fb.transported_correction = torch.randn(2, 8)
        ctrl = decoder.decode_control(fb)
        assert ctrl.correction_seed is not None
        assert ctrl.transported_correction is not None
        assert ctrl.node_responsibility is not None

    def test_step_recorded(self, decoder: DefaultControlDecoder) -> None:
        fb = _make_feedback(step=7)
        ctrl = decoder.decode_control(fb)
        assert ctrl.recurrence_step == 7
