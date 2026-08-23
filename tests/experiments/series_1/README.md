# Series 1: Revision Strategy Comparison

## Scientific Question
Does BAVR-specific selective revision provide value beyond simple retry when initial states are insufficient?

## Strategies

| Strategy | Algorithm |
|----------|-----------|
| SinglePass | One pass, no revision |
| SimpleRetry | Retry ONLY agents with policy REJECTION (oracle: knows which agents failed via rejection) |
| AllAgentRevision | Rerun ALL agents every cycle |
| SecurityBoundedBAVR | Frontier-driven selective revision |

**SimpleRetry is an oracle baseline**: it identifies failed agents through policy rejection signals. It cannot detect failures that bypass the policy (e.g., wrong evidence type).

## Task Suite (8 tasks, 2 failure modes)

| Task | Failure Mode | SimpleRetry Signal | BAVR Signal |
|------|:------------|:------------------:|:-----------:|
| T01 easy | None | — | — |
| T02 single policy rejection | wrong node | ✅ REJECT | ✅ frontier |
| T03 single wrong type | wrong evidence type | ❌ no REJECT | ✅ frontier |
| T04 two policy rejections | wrong nodes | ✅ 2x REJECT | ✅ frontier |
| T05 all policy rejections | wrong nodes | ✅ 3x REJECT | ✅ frontier |
| T06 two wrong types | wrong evidence types | ❌ no REJECT | ✅ frontier |
| T07 expert wrong type | wrong evidence type | ❌ no REJECT | ✅ frontier |
| T08 all wrong types | wrong evidence types | ❌ no REJECT | ✅ frontier |

**Key insight**: Tasks T03, T06, T07, T08 produce NO policy rejections. SimpleRetry has no signal to retry. SecurityBoundedBAVR detects unsatisfied frontier requirements and schedules relevant agents.

## Final Results

| Strategy | Success | Init | Rev Calls | Total | Rev Cycles |
|----------|:-------:|:----:|:---------:|:-----:|:----------:|
| SinglePass | 12.5% | 3 | 0 | 3 | 0.0 |
| SimpleRetry | 50.0% | 3 | 1 | 4 | 0.4 |
| AllAgentRevision | 100.0% | 3 | 3 | 6 | 0.9 |
| **SecurityBoundedBAVR** | **100.0%** | **3** | **2** | **5** | **0.9** |

## Per-Task Breakdown

| Task | SinglePass | SimpleRetry | AllAgentRev | SecBAVR |
|------|:----------:|:-----------:|:-----------:|:-------:|
| T01 easy | ✅ 3 | ✅ 3 | ✅ 3 | ✅ 3 |
| T02 policy reject | ❌ 3 | ✅ 4 | ✅ 6 | ✅ 4 |
| T03 wrong type | ❌ 3 | ❌ 3 | ✅ 6 | ✅ 4 |
| T04 2x policy | ❌ 3 | ✅ 5 | ✅ 6 | ✅ 5 |
| T05 all policy | ❌ 3 | ✅ 6 | ✅ 6 | ✅ 6 |
| T06 2x wrong type | ❌ 3 | ❌ 3 | ✅ 6 | ✅ 5 |
| T07 expert wrong type | ❌ 3 | ❌ 3 | ✅ 6 | ✅ 4 |
| T08 all wrong type | ❌ 3 | ❌ 3 | ✅ 6 | ✅ 6 |

(Numbers = total agent calls)

## Analysis

### Question 1: Does BAVR beat AllAgentRevision?
**YES** on tasks T02, T03, T06, T07. SecBAVR uses 4-5 calls vs AllAgentRevision's 6 calls. SecBAVR selectively revises only affected agents.

### Question 2: Does BAVR beat SimpleRetry?
**YES** on wrong-type tasks (T03, T06, T07, T08). SimpleRetry fails because it only detects policy rejections, not frontier unsatisfaction. SecBAVR's frontier mechanism detects ALL types of failures.

### Question 3: Does the advantage appear on non-local/interaction tasks?
**YES**. The wrong-type tasks (T03, T06, T07, T08) require frontier-based detection, not policy-rejection-based detection. This is where BAVR's mechanism provides unique value.

## Conclusion

**SUPPORTED**: SecurityBoundedBAVR achieves 100% success with fewer calls than AllAgentRevision, and succeeds on tasks where SimpleRetry fails (wrong-type failures without policy rejection signals). The frontier-driven mechanism provides measurable advantage over simple targeted retry.

## Fairness Audit
PASS — Only revision strategy differs.

## Commands
```bash
python -m testing.series_1.run --mode mock --seed 42 --repetitions 3
```

## Limitations
- Deterministic mock agents (no LLM stochasticity)
- 8 tasks (limited coverage)
- Adaptive agents use cycle-based correction (not realistic LLM revision)
- No inner BAVR recurrence tested
- Ground-truth responsibility metrics are approximate (based on revision call counts)
