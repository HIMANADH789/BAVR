# BAVR — Bidirectional Attention Verification and Rectification

A recurrent state-correction architecture that combines continuous neural state propagation with deterministic protocol verification.

## Core Recurrence

```
H^{(k)}
  → Propagation        → Ĥ^{(k+1)}
  → Deterministic Eval  → Δ^{(k)}
  → Attribution         → R^{(k)}
  → Injection           → C^{(k,0)}
  → Transport (L steps) → C^{(k,L)}
  → Correction          → H^{(k+1)}
  → next recurrence
```

## Architecture

BAVR is a **recurrent state-correction architecture** with these core components:

| Component | Function |
|-----------|----------|
| **State Propagator** | Produces candidate next states via attention + GRU |
| **Deterministic Protocol** | Evaluates candidates against deterministic constraints |
| **Discrepancy Encoder** | Embeds constraint violations into continuous space |
| **Responsibility Attribution** | Determines which states caused violations |
| **Correction Injection** | Creates correction seeds weighted by responsibility |
| **Correction Transport** | Propagates corrections bidirectionally through the info graph |
| **State Corrector** | Applies gated corrections to produce the next state |

The deterministic protocol determines acceptance. The learned components cannot override this decision.

## Installation

```bash
cd bavr
pip install -e .
```

Requires Python >= 3.10 and PyTorch >= 2.0.

## Quick Start

```python
import torch
from bavr import BAVR, BAVRState
from bavr.core.state import initial_state
from bavr.propagation import AttentionStatePropagator
from bavr.discrepancy import MLPDiscrepancyEncoder
from bavr.attribution import GradientResponsibilityAttributor
from bavr.correction import (
    WeightedCorrectionInjector,
    BidirectionalCorrectionTransport,
    GatedStateCorrector,
)
from bavr.control import MaxStepStoppingController
from bavr.protocol import DeterministicProtocol, DifferentiableProtocolMixin

# Define a protocol
class ThresholdProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
    def __init__(self, threshold=5.0):
        self.threshold = threshold

    def evaluate(self, provisional_hidden):
        from bavr.core.types import ProtocolResult, Discrepancy
        norms = provisional_hidden.norm(dim=-1)
        total = norms.sum()
        return ProtocolResult(
            accepted=float(total.detach()) <= self.threshold,
            discrepancy=Discrepancy(values=torch.tensor([max(0.0, float(total.detach()) - self.threshold)])),
        )

    def differentiable_objective(self, provisional_hidden):
        return torch.relu(provisional_hidden.norm(dim=-1).sum() - self.threshold)

# Build BAVR
protocol = ThresholdProtocol(threshold=5.0)
d = 16

bavr = BAVR(
    propagator=AttentionStatePropagator(d, num_heads=4),
    protocol=protocol,
    discrepancy_encoder=MLPDiscrepancyEncoder(discrepancy_dim=1, hidden_dim=32, d_delta=16),
    attributor=GradientResponsibilityAttributor(protocol),
    injector=WeightedCorrectionInjector(d_delta=16, hidden_dim=d),
    transporter=BidirectionalCorrectionTransport(d, num_steps=3),
    corrector=GatedStateCorrector(d, d_delta=16),
    stopping_controller=MaxStepStoppingController(max_steps=10),
)

# Run
state = initial_state(N=4, hidden_dim=d)
result = bavr.run(state, max_steps=20)

print(f"Accepted: {result.accepted}")
print(f"Steps: {len(result.steps)}")
```

## Outer Recurrence vs Internal Transport

BAVR has two distinct loop scales:

- **Outer BAVR recurrence (k):** The main loop. Each iteration performs propagation → evaluation → correction. The number of outer recurrences is bounded by `max_steps`.

- **Internal correction transport (L):** Within a single rejected outer recurrence, the correction signal is propagated L times through the bidirectional transport mechanism. This is NOT a separate BAVR recurrence — it is an internal routing operation that distributes the correction field across the state graph.

## Deterministic Acceptance

The learned components of BAVR (propagator, encoder, corrector) **cannot** override the protocol's acceptance decision. When the protocol accepts, correction is bypassed entirely. When it rejects, the full correction pipeline executes.

## Differentiability

BAVR honestly handles the distinction between differentiable and non-differentiable protocols:

- **Propagation** and **correction** modules are differentiable PyTorch modules.
- **Protocol evaluation** may be non-differentiable (symbolic, programmatic).
- **Gradient-based attribution** requires the protocol to implement `DifferentiableProtocolMixin` and expose a `differentiable_objective()`.
- Non-differentiable protocols raise a clear error if gradient attribution is attempted.

Future attribution strategies for non-differentiable protocols can be added without modifying the core architecture.

## Running Tests

```bash
cd bavr
pip install -e ".[dev]"
pytest tests/ -v
```

## Running the Toy Example

```bash
cd bavr
python examples/toy_bavr.py
```
