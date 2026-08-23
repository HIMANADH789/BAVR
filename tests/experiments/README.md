# Scientific Experiments

Controlled deterministic experiments for validating the SecurityBoundedBAVR architecture.

## Running Experiments

```bash
# From project root
bavr/venv/Scripts/python -m pytest --import-mode=importlib tests/test_bavr_core tests/test_bavr_adapters tests/test_bavr_agents tests/test_security_bounded_bavr -v

# Run specific experiment
cd tests/experiments
bavr/venv/Scripts/python series_0/run.py --mode mock --seed 42 --repetitions 3
bavr/venv/Scripts/python series_1/run.py --mode mock --seed 42 --repetitions 3
bavr/venv/Scripts/python series_2/run.py --mode mock --seed 42 --repetitions 3
```

## Series 0: Deterministic Reference

**Objective**: Verify correctness, determinism, and absence of unnecessary initial revision.

| Case | Description | Result |
|------|-------------|--------|
| 0A | Initial state valid → immediate acceptance | ✅ 0 revision cycles |
| 0B | Initial state rejected → revision → acceptance | ✅ 1 revision cycle |

**Conclusion**: SUPPORTED — No unnecessary revision on valid initial state.

## Series 1: Revision Strategy Comparison

**Objective**: Does frontier-driven selective revision provide value beyond simple retry?

| Strategy | Success | Init | Rev Calls | Total | Key Behavior |
|----------|:-------:|:----:|:---------:|:-----:|-------------|
| SinglePass | 12.5% | 3 | 0 | 3 | No revision |
| SimpleRetry | 50.0% | 3 | 1 | 4 | Retries only REJECTED agents |
| AllAgentRevision | 100% | 3 | 3 | 6 | Reruns all agents |
| **SecBAVR** | **100%** | **3** | **2** | **5** | Frontier-driven selection |

**Key finding**: SimpleRetry fails on wrong-type tasks (50%) because agents retrieve from correct nodes with wrong evidence type — no policy rejection occurs. SecBAVR detects via frontier unsatisfaction.

**Conclusion**: SUPPORTED — SecBAVR succeeds where SimpleRetry fails, with fewer calls than AllAgentRevision.

## Series 2: Communication Mode Comparison

**Objective**: Is security-controlled cross-node communication useful and enforceable?

| Mode | Success | Messages Sent | Delivered | Denied |
|------|:-------:|:------------:|:---------:|:------:|
| NoCommunication | **0.0%** | 15 | 0 | **15** |
| Unrestricted | 83.3% | 15 | 15 | 0 |
| Controlled | 83.3% | 15 | 15 | 0 |
| FullOuterSystem | 83.3% | 15 | 15 | 0 |

**Message counts from actual `CommunicationRouter.get_records()`**

**Conclusion**: SUPPORTED — Communication causally necessary (NoCommunication = 0%).

## Project Structure

```
tests/experiments/
├── README.md           # This file
├── common/             # Shared utilities
│   ├── environment.py  # Deterministic test environments
│   ├── metrics.py      # Unified metric calculations
│   ├── reporting.py    # Terminal output formatting
│   ├── serialization.py # JSON/CSV/JSONL saving
│   ├── tasks.py        # Benchmark task definitions
│   └── validation.py   # Fairness checking
├── series_0/           # Deterministic reference
│   ├── experiment.py   # Series 0 logic
│   ├── run.py          # CLI entry point
│   ├── results/        # Saved results
│   └── README.md       # Series 0 documentation
├── series_1/           # Revision strategy comparison
│   ├── experiment.py   # Series 1 logic
│   ├── run.py          # CLI entry point
│   ├── results/        # Saved results
│   └── README.md       # Series 1 documentation
└── series_2/           # Communication mode comparison
    ├── experiment.py   # Series 2 logic
    ├── run.py          # CLI entry point
    ├── results/        # Saved results
    └── README.md       # Series 2 documentation
```

## Limitations

- Deterministic mock agents only (no real LLM stochasticity)
- Small task suite (8 tasks per series)
- No statistical validation
- No large-scale evaluation
- Toy-demonstrated results, not proof of general superiority
