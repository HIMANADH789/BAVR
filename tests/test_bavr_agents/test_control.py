"""Tests for control interpreter."""

import torch
from bavr_agents.control.types import AgentControlInterpreter
from bavr_agents.core.types import AgentResult


def test_interpreter_basic():
    interp = AgentControlInterpreter()

    # Simulate a rejected feedback
    class FakeFeedback:
        accepted = False
        attribution = type("A", (), {"node_scores": torch.tensor([0.6, 0.4])})()

    agent_results = {
        "a1": AgentResult(agent_id="a1", output="o1", state="s1"),
        "a2": AgentResult(agent_id="a2", output="o2", state="s2"),
    }

    controls = interp.interpret(FakeFeedback(), agent_results, cycle=0)

    assert "a1" in controls
    assert "a2" in controls
    assert controls["a1"].should_revise is True
    assert controls["a2"].should_revise is True
    assert abs(controls["a1"].responsibility - 0.6) < 1e-5
    assert abs(controls["a2"].responsibility - 0.4) < 1e-5


def test_interpreter_accepted():
    interp = AgentControlInterpreter()

    class FakeFeedback:
        accepted = True
        attribution = None

    agent_results = {
        "a1": AgentResult(agent_id="a1", output="o1", state="s1"),
    }

    controls = interp.interpret(FakeFeedback(), agent_results, cycle=0)
    assert controls["a1"].should_revise is False


def test_interpreter_no_attribution():
    interp = AgentControlInterpreter()

    class FakeFeedback:
        accepted = False
        attribution = None

    agent_results = {
        "a1": AgentResult(agent_id="a1", output="o1", state="s1"),
    }

    controls = interp.interpret(FakeFeedback(), agent_results, cycle=0)
    assert controls["a1"].should_revise is True
    assert controls["a1"].responsibility is None
