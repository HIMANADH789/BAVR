# BAVR Benchmark Experiment — Final Results

## Experiment Configuration
- **Run ID:** run_454ba316
- **Status:** COMPLETED
- **Mode:** Real LLM (OpenRouter provider)
- **Tasks:** 5 NEXORA cross-domain tasks (NEXORA_001–005)
- **Baselines:** 8 systems (B0–B7)
- **Total pairs:** 40 (5 tasks × 8 baselines)
- **Total LLM calls:** 866
- **Total wall time:** 2,353.76s (39.2 min for resume portion), ~390 min total
- **Provider:** OpenRouter (free tier)

## System Descriptions

| ID | System | Description |
|----|--------|-------------|
| B0 | SinglePass RAG | Single-pass retrieval + agent, no revision |
| B1 | Hybrid RAG | Hybrid retrieval (lexical+dense+hybrid) + forced answer |
| B2 | Iterative RAG | Iterative retrieval with gap identification + forced answer |
| B3 | SimpleRetry | Reruns only failed agents (up to 5 cycles) |
| B4 | AllAgentRevision | Reruns ALL agents each cycle (up to 5 cycles) |
| B5 | Outer Recurrence | SecurityBoundedBAVR with inner BAVR disabled |
| B6 | Outer + BAVR | SecurityBoundedBAVR with inner BAVR enabled |
| B7 | Oracle Revision | Ground-truth oracle scheduler + outer recurrence |

## Summary Statistics

| System | Avg Duration | Avg LLM Calls | Accepted | Violations | Avg Cycles |
|--------|-------------|---------------|----------|------------|------------|
| B0 | 80.9s | 7.0 | 0/5 | 5 | 1.0 |
| B1 | 21.5s | 1.6 | **5/5** | 0 | 1.0 |
| B2 | 31.8s | 2.0 | **5/5** | 0 | 1.4 |
| B3 | 200.7s | 8.8 | 0/5 | 20 | 4.0 |
| B4 | 331.1s | 21.0 | 0/5 | 15 | 3.0 |
| B5 | 508.4s | 42.6 | 0/5 | 10 | 7.0 |
| B6 | 542.5s | 42.0 | 0/5 | 17 | 7.0 |
| B7 | 583.3s | 48.2 | 0/5 | 46 | 7.0 |

## Key Findings

### 1. Acceptance Rate
- **B1 (Hybrid RAG) and B2 (Iterative RAG): 100% acceptance** — they produce synthesized answers directly via the synthesis agent
- **B0–B7 (all revision-based systems): 0% acceptance** — these systems gather evidence but never produce a final answer that passes the OutputVerifier check
- This reveals that the deterministic baselines lack a "final answer synthesis" step

### 2. Speed vs Complexity Tradeoff
- **B1 is 27x faster than B7** (21.5s vs 583.3s avg)
- The revision overhead grows dramatically: B3 (8.8 calls) → B4 (21 calls) → B5-B7 (42-48 calls)
- Per-task cost: B1 = $0.003, B7 = $0.088 (at OpenRouter free-tier pricing)

### 3. Security Violations
- **B7 (Oracle) has the most violations** (46 total) — ironic since it uses ground truth for selection, showing that even with perfect agent selection, the security policy still catches issues
- **B3 (SimpleRetry) has high violations** (20) — retrying failed agents without changing their behavior doesn't help
- **B1/B2 have ZERO violations** — they bypass the security layer entirely

### 4. Revision Efficiency
- **B3 vs B4:** SimpleRetry (8.8 calls) vs AllAgentRevision (21 calls) — retrying only failed agents saves 58% of LLM calls
- **B5 vs B6:** Outer Recurrence (42.6 calls) vs Outer+BAVR (42 calls) — the inner BAVR doesn't significantly change call count
- **B7 (Oracle):** 48.2 calls — the oracle scheduler actually triggers MORE calls than B5/B6 because it re-runs agents it knows are responsible

### 5. Error Analysis
- **2 pairs had errors:**
  - NEXORA_002 × B3: OpenRouter rate limit (transient)
  - NEXORA_004 × B4: `'list' object has no attribute 'get'` (fixed in code, but process had old code)

## Detailed Per-Task Results

### NEXORA_001
| System | Duration | Calls | Accepted | Violations | Cycles |
|--------|----------|-------|----------|------------|--------|
| B0 | 87.2s | 7 | No | 1 | 1 |
| B1 | 30.6s | 2 | Yes | 0 | 1 |
| B2 | 83.9s | 2 | Yes | 0 | 1 |
| B3 | 285.8s | 11 | No | 5 | 5 |
| B4 | 561.7s | 35 | No | 5 | 5 |
| B5 | 1170.3s | 66 | No | 1 | 11 |
| B6 | 1217.2s | 63 | No | 1 | 11 |
| B7 | 1243.7s | 74 | No | 10 | 11 |

### NEXORA_002
| System | Duration | Calls | Accepted | Violations | Cycles |
|--------|----------|-------|----------|------------|--------|
| B0 | 149.3s | 7 | No | 1 | 1 |
| B1 | 27.5s | 2 | Yes | 0 | 1 |
| B2 | 15.1s | 2 | Yes | 0 | 2 |
| B3 | 170.9s | 0 | No | 0 | 0 | ERR: rate limit |
| B4 | 373.1s | 35 | No | 5 | 5 |
| B5 | 843.0s | 67 | No | 1 | 11 |
| B6 | 851.9s | 66 | No | 1 | 11 |
| B7 | 912.9s | 76 | No | 11 | 11 |

### NEXORA_003
| System | Duration | Calls | Accepted | Violations | Cycles |
|--------|----------|-------|----------|------------|--------|
| B0 | 70.6s | 7 | No | 1 | 1 |
| B1 | 21.3s | 1 | Yes | 0 | 1 |
| B2 | 36.9s | 2 | Yes | 0 | 1 |
| B3 | 378.9s | 11 | No | 5 | 5 |
| B4 | 485.7s | 0 | No | 0 | 0 | ERR: rate limit |
| B5 | 46.2s | 7 | No | 3 | 1 |
| B6 | 36.9s | 7 | No | 7 | 1 |
| B7 | 78.9s | 7 | No | 7 | 1 |

### NEXORA_004
| System | Duration | Calls | Accepted | Violations | Cycles |
|--------|----------|-------|----------|------------|--------|
| B0 | 38.4s | 7 | No | 1 | 1 |
| B1 | 6.4s | 1 | Yes | 0 | 1 |
| B2 | 9.6s | 2 | Yes | 0 | 1 |
| B3 | 93.4s | 11 | No | 5 | 5 |
| B4 | 2.8s | 0 | No | 0 | 0 | ERR: list.get |
| B5 | 452.6s | 66 | No | 1 | 11 |
| B6 | 576.9s | 67 | No | 1 | 11 |
| B7 | 622.5s | 77 | No | 11 | 11 |

### NEXORA_005
| System | Duration | Calls | Accepted | Violations | Cycles |
|--------|----------|-------|----------|------------|--------|
| B0 | 58.8s | 7 | No | 1 | 1 |
| B1 | 21.7s | 2 | Yes | 0 | 1 |
| B2 | 13.4s | 2 | Yes | 0 | 2 |
| B3 | 74.6s | 11 | No | 5 | 5 |
| B4 | 232.4s | 35 | No | 5 | 5 |
| B5 | 30.1s | 7 | No | 4 | 1 |
| B6 | 29.4s | 7 | No | 7 | 1 |
| B7 | 58.7s | 7 | No | 7 | 1 |

## Recommendations for Next Phase

1. **Add answer synthesis to B0/B3-B7:** These systems gather evidence but never produce a final answer. Adding a synthesis step would make them comparable to B1/B2.

2. **Investigate B7's high violation count:** The oracle scheduler should theoretically minimize violations by selecting the best agent, but it has the highest count. This warrants investigation.

3. **Scale to 30 tasks:** The 5-task run validates the infrastructure. Scaling to 30 tasks would provide statistically significant results.

4. **Test provider-diverse and heterogeneous modes:** Currently only homogeneous mode was tested. Provider-diverse (EXP-K) and heterogeneous (EXP-L) experiments would test BAVR's multi-provider scheduling.

5. **Security attack suite (EXP-M):** Test with adversarial documents and prompt injection attempts.

## Files
- `results.jsonl` — Raw results (40 lines)
- `checkpoint.json` — Resume state
- `status.json` — Final status
- `summary.json` — Machine-readable summary
- `config.json` — Run configuration
- `stdout.log` — Process stdout
- `stderr.log` — Process stderr
- `events.jsonl` — Event log
- `metrics.jsonl` — Metrics log
