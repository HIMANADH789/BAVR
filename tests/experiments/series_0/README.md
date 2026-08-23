# Series 0: Deterministic Reference

## Objective
Verify correctness, determinism, and absence of unnecessary initial revision.

## Configuration
- **Agents**: 3 (analyst, reviewer, specialist)
- **Nodes**: 3 (sensor_data, maintenance_logs, expert_knowledge)
- **Inner BAVR**: disabled
- **Mode**: mock/deterministic

## Case 0A: Initial Acceptance

All agents produce valid proposals on first pass. System should accept immediately.

| Metric | Value |
|--------|-------|
| Accepted | 100% |
| Initial agent calls | 3 |
| Revision agent calls | 0 |
| Total agent calls | 3 |
| Outer revision cycles | 0 |
| Total retrievals | 3 |
| Inner BAVR steps | 0 |
| Deterministic match | True |

**Invariant verified**: `outer_revision_cycles == 0` when initial state is valid.

## Case 0B: Initial Rejection → Revision

Analyst targets unauthorized node (policy rejects). System revises and succeeds.

| Metric | Value |
|--------|-------|
| Accepted | 100% |
| Initial agent calls | 3 |
| Revision agent calls | 1 |
| Total agent calls | 4 |
| Outer revision cycles | 1 |
| Denied actions | 1 |
| Deterministic match | True |

**Invariant verified**: `outer_revision_cycles >= 1` when revision is required.

## Conclusion

**SUPPORTED**: The system avoids unnecessary initial recurrence (Case 0A: 0 revision cycles) and correctly revises when the initial state is insufficient (Case 0B: 1 revision cycle). Both cases are deterministic across repetitions.

## Commands
```bash
python -m testing.series_0.run --mode mock --seed 42 --repetitions 3
```

## Limitations
- Deterministic mock agents, not real LLMs
- Simple evidence requirements
- No cross-node communication tested
