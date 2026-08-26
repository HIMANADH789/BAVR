"""Focused Series 9 control-fusion tests."""
from security_bounded_bavr.core.types import ControlFusionMode, SecurityDecision, SecurityDecisionType
from security_bounded_bavr.orchestration.fusion import ControlFusionPolicy


def test_combined_fusion_unions_security_and_bavr_signals():
    controls = ControlFusionPolicy(ControlFusionMode.COMBINED).fuse(
        ["security", "bavr", "quiet"],
        {"security": SecurityDecision(SecurityDecisionType.REJECT)},
        responsibility_scores={"bavr": 0.8},
    )
    assert controls["security"].should_revise
    assert controls["bavr"].should_revise
    assert not controls["quiet"].should_revise
