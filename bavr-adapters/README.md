# bavr-adapters

Adapter layer between external systems and the [bavr-core](../bavr) recurrent state-correction architecture.

## Architecture

```
application
    ↓
bavr-adapters      ← you are here
    ↓
bavr-core
```

`bavr-adapters` does NOT contain:
- LLM providers (OpenAI, Anthropic, Gemini)
- Agents
- RAG implementations
- Security logic
- Retrieval logic
- Application-specific protocols
- Prompts or tool calling

It provides the **adaptation boundary** — the interface between arbitrary external systems and the generic BAVR core.

## Core Boundary

```
External State  x
    ↓ encode
BAVRState  H ∈ R^{N×d}
    ↓ BAVR core
Corrected State  H'  +  Feedback  (Δ, R, C)
    ↓ decode / control
External Output  y  +  Control  u
```

## Public API

```python
from bavr_adapters import (
    AdapterContext,
    AdapterFeedback,
    DecodedOutput,
    AdapterSession,
    BAVRControl,
    DefaultControlDecoder,
    BAVRAdapterRunner,
)

# Encoding
from bavr_adapters.encoding.tensor import TensorStateEncoder
from bavr_adapters.encoding.structured import CallableUnitEncoder, StructuredStateEncoder

# Decoding
from bavr_adapters.decoding.base import TensorStateDecoder
from bavr_adapters.decoding.structured import StructuredStateDecoder

# Composition
from bavr_adapters.integration.adapter import BAVRAdapter
```

## Key Components

| Component | Purpose |
|-----------|---------|
| **StateEncoder** | External state → BAVRState |
| **StateDecoder** | BAVRState + feedback → external representation |
| **ControlDecoder** | Feedback → structured control information |
| **UnitEncoder** | Single unit → 1-D tensor (for structured I/O) |
| **UnitDecoder** | Hidden vector → external unit representation |
| **ExternalTransition** | Optional callback between adapter-managed recurrences |
| **BAVRAdapter** | Composes encoder + decoder + control decoder |
| **BAVRAdapterRunner** | Connects adapter to actual BAVR engine |

## Runner Modes

**MODE A — Core-owned recurrence** (default):

```python
runner = BAVRAdapterRunner(engine=bavr_engine, adapter=adapter)
result = runner.run(initial_external_state, max_steps=10)
# → encode once → BAVR.run() → decode final state
```

**MODE B — Adapter-managed recurrence** (with transition):

```python
runner = BAVRAdapterRunner(
    engine=bavr_engine,
    adapter=adapter,
    transition=my_transition,  # ExternalTransition implementation
)
result = runner.run(initial_external_state, max_steps=10)
# → encode → BAVR.step → decode/control → transition → re-encode → ...
```

The `ExternalTransition` callback allows the external system to transform its state between BAVR recurrences. Examples: LLM re-reasoning, agent plan revision, workflow state updates.

## Installation

```bash
cd bavr-adapters
pip install -e .
```

Requires `bavr-core` (or `bavr`) to be installed.

## Tests

```bash
cd bavr && source venv/Scripts/activate
python -m pytest ../bavr-adapters/tests/ -v
```

## Future Integration Layers

This package is the foundation. Future packages would layer above it:

```
bavr-core
    ↑
bavr-adapters
    ↑
bavr-agents / bavr-llm / bavr-security / ...
    ↑
application
```

Each domain-specific adapter package would provide its own StateEncoder, StateDecoder, and ControlDecoder implementations that understand the domain's representation.
