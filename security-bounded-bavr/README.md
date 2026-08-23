# Security-Bounded BAVR

A configuration-driven, domain-independent framework for building security-bounded intelligent systems using the BAVR (Bidirectional Attention Verification and Rectification) architecture.

## What This Is

This repository implements the **application layer** of the BAVR ecosystem. It adds security policy enforcement, evidence lifecycle management, influence tracking, and authorization-aware retraction on top of generic agent orchestration and mathematical state correction.

The framework is **not** domain-specific. It exposes a single configurable class that can be instantiated for any application by supplying distributed data nodes, specialized agents, security policies, evidence requirements, and retrieval backends.

## The Four-Package Architecture

```
application (your domain logic)
    |
    v
security_bounded_bavr   <-- THIS PACKAGE: security, evidence, influence, retraction
    |
    v
bavr_agents             <-- agents, orchestration, memory, communication
    |
    v
bavr_adapters           <-- external state <-> BAVR state translation
    |
    v
bavr                    <-- mathematical BAVR core (recurrence, discrepancy, correction)
```

**The reverse dependency direction is forbidden.** Each package is independently usable.

| Package | Owns | Does NOT Own |
|---------|------|-------------|
| `bavr` | State propagation, discrepancy, responsibility, correction, protocol | Agents, security, application logic |
| `bavr-adapters` | State encoding/decoding, unit mapping, feedback translation | BAVR math, agent logic, security |
| `bavr-agents` | Agent abstractions, LLM backends, memory, communication, outer orchestration | BAVR math, security policy, evidence |
| `security-bounded-bavr` | Security policy, evidence, influence, retraction, output verification | BAVR math, generic agent framework |

## How One Request Flows

```
query
  |
  v
[1] Initialize agents, nodes, evidence frontier, budget
  |
  v
[2] Outer recurrence cycle t
  |
  +---> Agents produce proposals
  +---> Route cross-node messages through propagation policy
  +---> Evaluate actions through security policy (ACCEPT / TRANSFORM / REJECT)
  +---> Execute authorized retrievals
  +---> Validate and promote evidence
  +---> Update evidence frontier
  +---> Check deterministic acceptance
  |       IF accepted: verify output, return result
  |       IF rejected: select agents for revision
  +---> Execute revised agents, next cycle
  |
  v
[3] Termination: ACCEPTED or MAX_CYCLES
```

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

## Test Suite

**498 tests** across all four packages:

| Package | Tests | Status |
|---------|:-----:|:------:|
| bavr-core | 92 | ✅ |
| bavr-adapters | 76 | ✅ |
| bavr-agents | 175 | ✅ |
| security-bounded-bavr | 155 | ✅ |
| **Total** | **498** | ✅ |

```bash
cd bavr && python -m pytest tests/ -v                          # bavr-core
cd bavr && python -m pytest ../bavr-adapters/tests/ -v          # bavr-adapters
cd bavr && python -m pytest ../bavr-agents/tests/ -v            # bavr-agents
cd bavr && python -m pytest ../security-bounded-bavr/tests/ -v  # security-bounded-bavr
```

## Scientific Experiments (Series 0–2)

Controlled deterministic experiments validating the security-bounded architecture.

See [`testing/README.md`](testing/README.md) for full details.

### Series 0: Deterministic Reference — COMPLETE

**Question**: Is the outer workflow correct and free of unnecessary initial revision?

| Case | Accepted | Init Calls | Rev Cycles | Total Calls | Deterministic |
|------|:--------:|:----------:|:----------:|:-----------:|:-------------:|
| 0A (initial valid) | 100% | 3 | **0** | 3 | True |
| 0B (initial rejected) | 100% | 3 | **1** | 4 | True |

**Conclusion**: ✅ No unnecessary revision. Correct revision when needed.

### Series 1: Revision Strategy Comparison — COMPLETE

**Question**: Does BAVR frontier detection provide value beyond policy-rejection-based retry?

| Strategy | Success | Init | Rev Calls | Total | Key Behavior |
|----------|:-------:|:----:|:---------:|:-----:|-------------|
| SinglePass | 12.5% | 3 | 0 | 3 | No revision |
| SimpleRetry | 50.0% | 3 | 1 | 4 | Only retries on REJECT signal |
| AllAgentRevision | 100% | 3 | 3 | 6 | Reruns everyone |
| **SecBAVR** | **100%** | **3** | **2** | **5** | Frontier-driven selection |

**Conclusion**: ✅ SecBAVR succeeds where SimpleRetry fails (wrong-type tasks: 50%→100%) with fewer calls than AllAgentRevision (5 vs 6).

### Series 2: Communication Mode Comparison — COMPLETE

**Question**: Does security-controlled communication provide useful information flow while preventing unauthorized propagation?

| Mode | Success | Sent | Delivered | Denied |
|------|:-------:|:----:|:---------:|:------:|
| NoCommunication | **0.0%** | 15 | 0 | **15** |
| Unrestricted | 84.6% | 36 | 33 | 3 |
| Controlled | 84.6% | 54 | 45 | 9 |
| FullOuterSystem | 83.3% | 15 | 15 | 0 |

**Security boundary**: Unrestricted delivers 18/21 raw packets. Controlled delivers only 12/21 with 9 policy blocks. Both achieve 85.7% success — Controlled through transformation.

**Conclusion**: ✅ Communication causally necessary. Security boundary enforced. Transformation preserves utility.

## Baselines

Reusable comparison architectures in `baselines/`:

| Baseline | Algorithm | Revision Behavior |
|----------|-----------|-------------------|
| SinglePass | One pass, no revision | Never revises |
| SimpleRetry | Retry ONLY failed agents | Identifies REJECT decisions, retries those agents |
| AllAgentRevision | Rerun ALL agents every cycle | Every agent re-executes |

See [`baselines/README.md`](baselines/README.md).

## Configuration

### Two Execution Modes

**Outer Only** (default):
```python
recurrence=RecurrenceConfig(inner_enabled=False)
```

**Outer + Inner BAVR**:
```python
recurrence=RecurrenceConfig(inner_enabled=True)
```

### Dynamic Configuration

The same class works for any agent/node count without source changes:

| Config | Agents | Nodes | Proven |
|--------|:------:|:-----:|:------:|
| 2/2 | 2 | 2 | ✅ |
| 3/3 | 3 | 3 | ✅ |
| 5/5 | 5 | 5 | ✅ |
| 5/3 | 5 | 3 | ✅ |
| 4/2 | 4 | 2 | ✅ |
| 2/4 | 2 | 4 | ✅ |

## Key Components

| Component | Purpose | Deterministic? |
|-----------|---------|:--------------:|
| SecurityPolicy | Evaluates action proposals | ✅ |
| EvidenceFrontier | Tracks requirement satisfaction | ✅ |
| EvidenceValidator | Promotes/rejects candidate evidence | ✅ |
| ExposureBudget | Tracks resource consumption | ✅ |
| OutputVerifier | Verifies output grounding | ✅ |
| CommunicationRouter | Routes authorized messages | ✅ |
| RetractionEngine | Influence-aware retraction | ✅ |
| InfluenceGraph | Tracks evidence→agent dependencies | ✅ |

## Known Limitations

- Inner BAVR integration implemented but not scientifically benchmarked
- Influence-aware retraction is runtime approximation, not exact unlearning
- No long-term memory or vector databases
- Deterministic mock agents only (no real LLM experiments yet)
- Toy-demonstrated results, not statistically validated

## File Structure

```
security-bounded-bavr/
├── security_bounded_bavr/    # Main package
│   ├── core/                 # SecurityBoundedBAVR, types, errors
│   ├── agents/               # Agent config and registry
│   ├── nodes/                # Node config, registry, retrieval backend
│   ├── retrieval/            # Retrieval request/result/registry
│   ├── security/             # Policy, evaluator, budget
│   ├── evidence/             # Record, frontier, validator, registry
│   ├── memory/               # Temporary evidence memory
│   ├── influence/            # Influence record and graph
│   ├── retraction/           # Retraction engine
│   ├── output/               # Output verifier
│   ├── communication/        # Communication router and policy
│   ├── orchestration/        # Controller, schedulers, fusion
│   ├── config/               # Configuration schema
│   └── tracing/              # Event tracing
├── baselines/                # Comparison architectures
│   ├── single_pass/          # No revision baseline
│   ├── simple_retry/         # Targeted retry baseline
│   └── all_agent_revision/   # Rerun-all baseline
├── testing/                  # Scientific experiments
│   ├── series_0/             # Deterministic reference
│   ├── series_1/             # Revision strategy comparison
│   └── series_2/             # Communication mode comparison
├── tests/                    # 155 unit/integration tests
├── .env.example              # Environment template
├── .gitignore                # Git ignore rules
├── pyproject.toml            # Package configuration
└── README.md                 # This file
```
