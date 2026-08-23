"""BAVR — Bidirectional Attention Verification and Rectification.

A recurrent state-correction architecture that combines:
    - Continuous State Propagation
    - Deterministic Discrepancy Evaluation
    - Responsibility Attribution
    - Bidirectional Correction Transport
    - Gated Recurrent State Correction

Core recurrence:

    H^{(k)}
      → Propagation       → H_hat^{(k+1)}
      → Deterministic Eval → Δ^{(k)}
      → Attribution        → R^{(k)}
      → Injection          → C^{(k,0)}
      → Transport          → C^{(k,L)}
      → Correction         → H^{(k+1)}
"""

from bavr.core.types import (
    BAVRState,
    Discrepancy,
    ProtocolResult,
    StepResult,
    RunResult,
    Trajectory,
)
from bavr.core.engine import BAVR
from bavr.core.state import initial_state

__all__ = [
    "BAVR",
    "BAVRState",
    "Discrepancy",
    "ProtocolResult",
    "StepResult",
    "RunResult",
    "Trajectory",
    "initial_state",
]

__version__ = "0.1.0"
