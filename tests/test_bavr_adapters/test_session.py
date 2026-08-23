"""Tests for AdapterSession."""

import pytest
import torch

from bavr.core.types import BAVRState
from bavr_adapters.core.types import (
    AdapterContext,
    AdapterFeedback,
    AdapterSession,
    AdapterStepResult,
)


class TestAdapterSession:
    def test_default_state(self) -> None:
        session = AdapterSession()
        assert session.external_state is None
        assert session.bavr_state is None
        assert session.context is None
        assert session.history == []
        assert session.current_step == 0

    def test_with_values(self) -> None:
        ctx = AdapterContext(step=1)
        state = BAVRState(hidden=torch.randn(2, 8), step=0)
        fb = AdapterFeedback(accepted=False, step=0)
        step_result = AdapterStepResult(
            external_value="test",
            control=None,
            feedback=fb,
            bavr_state=state,
            raw_step_result=None,
        )
        session = AdapterSession(
            external_state="initial",
            bavr_state=state,
            context=ctx,
            history=[step_result],
            current_step=1,
        )
        assert session.external_state == "initial"
        assert session.bavr_state is state
        assert len(session.history) == 1
        assert session.current_step == 1
