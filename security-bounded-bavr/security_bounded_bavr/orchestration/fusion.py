"""Control fusion — merges security feedback and optional BAVR feedback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from security_bounded_bavr.core.types import ControlFusionMode, SecurityDecision


@dataclass
class FusedControl:
    agent_id: str
    should_revise: bool = False
    priority: float = 0.0
    security_feedback: SecurityDecision | None = None
    bavr_feedback: Any = None
    responsibility: float | None = None
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class ControlFusionPolicy:
    """Merges security and BAVR feedback into per-agent controls."""

    def __init__(self, mode: ControlFusionMode = ControlFusionMode.SECURITY_ONLY) -> None:
        self._mode = mode

    def fuse(
        self,
        agent_ids: list[str],
        security_decisions: dict[str, SecurityDecision],
        bavr_feedback: Any | None = None,
        responsibility_scores: dict[str, float] | None = None,
    ) -> dict[str, FusedControl]:
        controls: dict[str, FusedControl] = {}

        for aid in agent_ids:
            sec_dec = security_decisions.get(aid)
            bavr_fb = None
            resp = (responsibility_scores or {}).get(aid)

            if self._mode == ControlFusionMode.SECURITY_ONLY:
                should_revise = sec_dec is not None and sec_dec.decision.value == 3  # REJECT
                reason = "security_rejection" if should_revise else ""
            elif self._mode == ControlFusionMode.BAVR_ONLY:
                should_revise = resp is not None and resp > 0.1
                reason = "bavr_responsibility" if should_revise else ""
                bavr_fb = bavr_feedback
            else:  # COMBINED
                sec_revise = sec_dec is not None and sec_dec.decision.value == 3
                bavr_revise = resp is not None and resp > 0.1
                should_revise = sec_revise or bavr_revise
                reasons = []
                if sec_revise:
                    reasons.append("security_rejection")
                if bavr_revise:
                    reasons.append("bavr_responsibility")
                reason = "+".join(reasons)
                bavr_fb = bavr_feedback

            controls[aid] = FusedControl(
                agent_id=aid,
                should_revise=should_revise,
                priority=resp or (1.0 if should_revise else 0.0),
                security_feedback=sec_dec,
                bavr_feedback=bavr_fb,
                responsibility=resp,
                reason=reason,
            )

        return controls
