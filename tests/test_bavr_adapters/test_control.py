"""Tests for BAVRControl and DefaultControlDecoder."""

import pytest
import torch

from bavr.core.types import Discrepancy, AttributionResult
from bavr_adapters.core.types import AdapterFeedback
from bavr_adapters.decoding.control import BAVRControl, DefaultControlDecoder


class TestBAVRControl:
    def test_creation(self) -> None:
        ctrl = BAVRControl(
            accepted=True,
            should_continue=False,
            recurrence_step=3,
            terminated_by_budget=False,
        )
        assert ctrl.accepted is True
        assert ctrl.should_continue is False
        assert ctrl.recurrence_step == 3
        assert ctrl.node_responsibility is None

    def test_with_tensors(self) -> None:
        ctrl = BAVRControl(
            accepted=False,
            should_continue=True,
            recurrence_step=0,
            terminated_by_budget=False,
            node_responsibility=torch.tensor([0.5, 0.5]),
            correction_seed=torch.randn(2, 8),
        )
        assert ctrl.node_responsibility is not None
        assert ctrl.correction_seed is not None


class TestDefaultControlDecoder:
    def test_accepted(self) -> None:
        dec = DefaultControlDecoder()
        fb = AdapterFeedback(
            accepted=True,
            step=2,
            discrepancy=Discrepancy(values=torch.tensor([0.0])),
        )
        ctrl = dec.decode_control(fb)
        assert ctrl.accepted is True
        assert ctrl.should_continue is False

    def test_rejected_continues(self) -> None:
        dec = DefaultControlDecoder()
        fb = AdapterFeedback(
            accepted=False,
            step=0,
            discrepancy=Discrepancy(values=torch.tensor([1.0])),
        )
        ctrl = dec.decode_control(fb)
        assert ctrl.should_continue is True

    def test_budget_exhausted(self) -> None:
        dec = DefaultControlDecoder()
        fb = AdapterFeedback(
            accepted=False,
            step=9,
            terminated_by_budget=True,
            discrepancy=Discrepancy(values=torch.tensor([0.5])),
        )
        ctrl = dec.decode_control(fb)
        assert ctrl.should_continue is False
        assert ctrl.terminated_by_budget is True

    def test_no_fake_tensors_when_accepted(self) -> None:
        dec = DefaultControlDecoder()
        fb = AdapterFeedback(
            accepted=True,
            step=1,
            discrepancy=Discrepancy(values=torch.tensor([0.0])),
        )
        ctrl = dec.decode_control(fb)
        assert ctrl.node_responsibility is None
        assert ctrl.correction_seed is None
        assert ctrl.transported_correction is None

    def test_metadata_passed_through(self) -> None:
        dec = DefaultControlDecoder()
        fb = AdapterFeedback(
            accepted=True,
            step=0,
            metadata={"key": "value"},
            discrepancy=Discrepancy(values=torch.tensor([0.0])),
        )
        ctrl = dec.decode_control(fb)
        assert ctrl.metadata == {"key": "value"}
