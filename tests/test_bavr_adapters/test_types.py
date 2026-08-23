"""Tests for core adapter types."""

import pytest
import torch

from bavr.core.types import BAVRState, Discrepancy, AttributionResult
from bavr_adapters.core.types import (
    AdapterContext,
    AdapterFeedback,
    DecodedOutput,
    AdapterSession,
)


class TestAdapterContext:
    def test_default(self) -> None:
        ctx = AdapterContext()
        assert ctx.metadata == {}
        assert ctx.step is None

    def test_with_values(self) -> None:
        ctx = AdapterContext(metadata={"key": "val"}, step=5)
        assert ctx.metadata == {"key": "val"}
        assert ctx.step == 5


class TestAdapterFeedback:
    def test_accepted(self) -> None:
        disc = Discrepancy(values=torch.tensor([0.0]))
        fb = AdapterFeedback(
            accepted=True,
            step=1,
            terminated_by_budget=False,
            discrepancy=disc,
        )
        assert fb.accepted is True
        assert fb.correction_seed is None
        assert fb.transported_correction is None

    def test_rejected_with_attribution(self) -> None:
        disc = Discrepancy(values=torch.tensor([2.0, 1.0]))
        attr = AttributionResult(node_scores=torch.tensor([0.6, 0.4]))
        fb = AdapterFeedback(
            accepted=False,
            step=0,
            discrepancy=disc,
            attribution=attr,
            correction_seed=torch.randn(2, 8),
            transported_correction=torch.randn(2, 8),
        )
        assert fb.accepted is False
        assert fb.correction_seed is not None
        assert fb.transported_correction is not None

    def test_budget_exhausted(self) -> None:
        disc = Discrepancy(values=torch.tensor([0.5]))
        fb = AdapterFeedback(
            accepted=False,
            step=9,
            terminated_by_budget=True,
            discrepancy=disc,
        )
        assert fb.terminated_by_budget is True


class TestDecodedOutput:
    def test_creation(self) -> None:
        fb = AdapterFeedback(accepted=True, step=0)
        out = DecodedOutput(value="hello", feedback=fb)
        assert out.value == "hello"
        assert out.feedback.accepted is True


class TestAdapterSession:
    def test_default(self) -> None:
        session = AdapterSession()
        assert session.external_state is None
        assert session.bavr_state is None
        assert session.history == []
        assert session.current_step == 0
