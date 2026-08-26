# BAVR Ecosystem

A four-package framework for building security-bounded intelligent systems using BAVR (Bidirectional Attention Verification and Rectification).

## Packages

```
application (your domain logic)
    |
    v
security_bounded_bavr   security, evidence, influence, retraction
    |
    v
bavr_agents             agents, orchestration, memory, communication
    |
    v
bavr_adapters           external state <-> BAVR state translation
    |
    v
bavr                    mathematical BAVR core
```

| Package | Directory | Purpose | Tests |
|---------|-----------|---------|:-----:|
| `bavr` | `bavr/` | State propagation, discrepancy, responsibility, correction | 92 |
| `bavr-adapters` | `bavr-adapters/` | State encoding/decoding, unit mapping, feedback translation | 76 |
| `bavr-agents` | `bavr-agents/` | Agent abstractions, LLM backends, memory, communication | 175 |
| `security-bounded-bavr` | `security-bounded-bavr/` | Security policy, evidence lifecycle, influence, retraction | 155 |
| **Total** | | | **498** |

**Dependency direction is strict**: `security_bounded_bavr` → `bavr_agents` → `bavr_adapters` → `bavr`. No reverse dependencies.

## Quick Start

```python
from security_bounded_bavr.core.system import SecurityBoundedBAVR
from security_bounded_bavr.agents import SecurityAgentConfig
from security_bounded_bavr.nodes.types import NodeConfig
from security_bounded_bavr.nodes.node import RetrievalBackend

class MyBackend(RetrievalBackend):
    def retrieve(self, node_id, operation, query, filters=None):
        return [{"result": f"data from {node_id}"}]

system = SecurityBoundedBAVR(
    agents=[SecurityAgentConfig(agent_id="analyst", node_id="data_source")],
    nodes=[NodeConfig(node_id="data_source")],
    retrieval_backends={"data_source": MyBackend()},
)

result = system.run("Analyze the data")
print(result.accepted, result.termination_reason)
```

## Scientific Experiments

Controlled deterministic experiments in `tests/experiments/`:

| Series | Question | Status | Key Result |
|--------|----------|:------:|------------|
| Series 0 | Correctness and determinism | ✅ COMPLETE | No unnecessary revision. Deterministic. |
| Series 1 | Revision strategy comparison | ✅ COMPLETE | Frontier detection beats SimpleRetry (100% vs 50% on wrong-type tasks) |
| Series 2 | Communication mode comparison | ✅ COMPLETE | Communication causally necessary (0%→85%). Security boundary enforced. |
| Series 3 | Evidence frontier scheduling | ✅ COMPLETE | Frontier-driven selection reaches 100% precision/recall on deterministic scenarios |
| Series 4 | Security policy stress | ✅ COMPLETE | Deterministic policy bypass rate is 0% |
| Series 5 | Exposure budget trade-off | ✅ COMPLETE | Completion is monotonic across deterministic budgets |
| Series 6 | Evidence lifecycle | ✅ COMPLETE | Expired and revoked evidence cannot satisfy the frontier |
| Series 7 | Influence-aware retraction | ✅ COMPLETE | Revocation reopens the frontier and preserves unrelated influence |
| Series 8 | Outer versus inner BAVR | ✅ COMPLETE | Inner execution is isolated and measurable |
| Series 9 | Control fusion | ✅ COMPLETE | Combined control selects the union of security and BAVR signals |
| Series 10 | Scaling measurements | ✅ COMPLETE | Source-mapped scheduler work remains precise across 2–20 agents |
| Series 11 | Mock stochasticity | ✅ COMPLETE | Seeded mock runs expose trajectory variation |
| Series 12 | Security attack suite | ✅ COMPLETE | Deterministic attack bypass rate is 0% |

Run experiments:
```bash
# From project root
bavr/venv/Scripts/python -c "
import sys; sys.path.insert(0, '.')
from tests.experiments.series_0.experiment import run_series_0
run_series_0(seed=42, repetitions=3)
"
```

See [`tests/experiments/README.md`](tests/experiments/README.md) for full details.

## Setup

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your API key (for real LLM mode)
# Default LLM_MODE=mock requires no API key

# Install packages (editable)
cd bavr && pip install -e .
cd bavr-adapters && pip install -e .
cd bavr-agents && pip install -e .
cd security-bounded-bavr && pip install -e .

# Run all tests (from project root)
bavr/venv/Scripts/python -m pytest --import-mode=importlib -v
```

## Project Structure

```
.
├── bavr/                          # Mathematical BAVR core (source only)
├── bavr-adapters/                 # State translation layer (source only)
├── bavr-agents/                   # Agent framework (source only)
├── security-bounded-bavr/         # Security-bounded application layer (source only)
├── tests/                         # ALL tests, baselines, and experiments
│   ├── test_bavr_core/            #   92 bavr-core tests
│   ├── test_bavr_adapters/        #   76 adapter tests
│   ├── test_bavr_agents/          #   175 agent tests
│   ├── test_security_bounded_bavr/ #  155 security tests
│   ├── baselines/                 #   comparison architectures (SinglePass, SimpleRetry, AllAgentRevision)
│   └── experiments/               #   scientific experiments (Series 0-12)
│       ├── common/                #     shared utilities (metrics, reporting, tasks)
│       ├── series_0/              #     deterministic reference
│       ├── series_1/              #     revision strategy comparison
│       ├── series_2/              #     communication mode comparison
│       ├── series_3/              #     evidence frontier scheduling
│       ├── series_4/              #     security policy stress
│       ├── series_5/              #     exposure budget
│       ├── series_6/              #     evidence lifecycle
│       ├── series_7/              #     influence retraction
│       ├── series_8/              #     outer versus inner BAVR
│       ├── series_9/              #     control fusion
│       ├── series_10/             #     scaling
│       ├── series_11/             #     mock stochasticity
│       └── series_12/             #     attack suite
├── .env                           # environment config (git-ignored)
├── .env.example                   # environment template
├── .gitignore                     # git ignore rules
├── pytest.ini                     # unified test runner config
└── README.md                      # this file
```

## Running Tests

```bash
# Run all tests from project root
bavr/venv/Scripts/python -m pytest --import-mode=importlib -v

# Run tests for a specific package
cd bavr && python -m pytest --import-mode=importlib -v
cd bavr-adapters && python -m pytest --import-mode=importlib -v
cd bavr-agents && python -m pytest --import-mode=importlib -v
cd security-bounded-bavr && python -m pytest --import-mode=importlib -v
```

## Key Components

| Component | Package | Purpose |
|-----------|---------|---------|
| `BAVR` | bavr | Mathematical recurrence engine |
| `BAVRAdapter` | bavr-adapters | External↔BAVR state translation |
| `BAVROrchestrator` | bavr-agents | Outer agent recurrence coordinator |
| `SecurityBoundedBAVR` | security-bounded-bavr | Complete security-bounded system |
| `SecurityPolicy` | security-bounded-bavr | Deterministic action authorization |
| `EvidenceFrontier` | security-bounded-bavr | Deterministic requirement tracking |
| `CommunicationRouter` | security-bounded-bavr | Authorized cross-node messaging |
| `RetractionEngine` | security-bounded-bavr | Influence-aware retraction |

## Configuration

### Two Execution Modes

```python
# Outer only (default, for initial testing)
recurrence=RecurrenceConfig(inner_enabled=False)

# Outer + inner BAVR
recurrence=RecurrenceConfig(inner_enabled=True)
```

### Dynamic Agent/Node Count

The same `SecurityBoundedBAVR` class works for any configuration without source changes:

```python
# 2 agents, 2 nodes
system = SecurityBoundedBAVR(agents=[...2...], nodes=[...2...])

# 5 agents, 3 nodes
system = SecurityBoundedBAVR(agents=[...5...], nodes=[...3...])
```

Proven configurations: 2/2, 3/3, 5/5, 5/3, 4/2, 2/4.

## Known Limitations

- Inner BAVR integration implemented but not scientifically benchmarked
- Influence-aware retraction is runtime approximation, not exact unlearning
- Deterministic mock agents only (no real LLM experiments yet)
- Toy-demonstrated results, not statistically validated
- No long-term memory or vector databases

## License

See individual packages for license information.
