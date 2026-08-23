"""Tests for the stopping controller."""

import pytest
import torch

from bavr.core.types import Discrepancy, ProtocolResult
from bavr.control import MaxStepStoppingController


class TestMaxStepStoppingController:
    def test_stops_on_acceptance(self) -> None:
        ctrl = MaxStepStoppingController(max_steps=10)
        pr = ProtocolResult(
            accepted=True,
            discrepancy=Discrepancy(values=torch.tensor([0.0])),
        )
        assert ctrl.should_stop(pr, step=0) is True

    def test_stops_on_budget(self) -> None:
        ctrl = MaxStepStoppingController(max_steps=5)
        pr = ProtocolResult(
            accepted=False,
            discrepancy=Discrepancy(values=torch.tensor([1.0])),
        )
        assert ctrl.should_stop(pr, step=4) is True  # step >= max_steps - 1

    def test_continues_when_not_accepted(self) -> None:
        ctrl = MaxStepStoppingController(max_steps=10)
        pr = ProtocolResult(
            accepted=False,
            discrepancy=Discrepancy(values=torch.tensor([1.0])),
        )
        assert ctrl.should_stop(pr, step=3) is False

    def test_invalid_max_steps(self) -> None:
        with pytest.raises(ValueError, match=">= 1"):
            MaxStepStoppingController(max_steps=0)
