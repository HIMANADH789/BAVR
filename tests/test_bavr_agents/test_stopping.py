"""Tests for stopping policies."""

from bavr_agents.orchestration.stopping import MaxAgentCyclesStoppingPolicy


def test_stops_on_acceptance():
    policy = MaxAgentCyclesStoppingPolicy(max_cycles=10)
    assert policy.should_stop(accepted=True, cycle=0, revision_selected=True) is True


def test_stops_on_max_cycles():
    policy = MaxAgentCyclesStoppingPolicy(max_cycles=3)
    assert policy.should_stop(accepted=False, cycle=3, revision_selected=True) is True


def test_stops_on_no_revision():
    policy = MaxAgentCyclesStoppingPolicy(max_cycles=10)
    assert policy.should_stop(accepted=False, cycle=0, revision_selected=False) is True


def test_continues_when_revisions_available():
    policy = MaxAgentCyclesStoppingPolicy(max_cycles=10)
    assert policy.should_stop(accepted=False, cycle=0, revision_selected=True) is False
