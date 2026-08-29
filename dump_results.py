"""Dump all results so far into a single markdown report."""
import json
from collections import defaultdict

# Load mock results
with open('runs/run_mock_final/summary.json') as f:
    mock_summary = json.load(f)
mock_results = []
with open('runs/run_mock_final/results.jsonl') as f:
    for line in f:
        mock_results.append(json.loads(line))

# Load real results
real_results = []
with open('runs/run_final/results.jsonl') as f:
    for line in f:
        real_results.append(json.loads(line))

# Build report
r = []
r.append('=' * 80)
r.append('BAVR EXPERIMENT RESULTS — COMPLETE DUMP')
r.append('=' * 80)
r.append('Generated: 2026-08-29')
r.append('')

# --- SECTION 1: MOCK MODE ---
r.append('#' * 80)
r.append('# SECTION 1: MOCK MODE — Full 30-Task Benchmark (240 pairs, COMPLETE)')
r.append('#' * 80)
r.append('')
r.append('## Summary by Baseline')
r.append(f"{'Baseline':<18} {'Accepted':>10} {'Total':>8} {'Rate':>8} {'Violations':>12} {'Avg Calls':>10}")
r.append('-' * 70)
for sys_name in ['B0', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7']:
    d = mock_summary['results_by_system'][sys_name]
    r.append(f"{sys_name:<18} {d['accepted']:>10} {d['total']:>8} {d['acceptance_rate']:>7.1f}% {d['violations']:>12} {d['avg_calls_per_task']:>10.1f}")
r.append('')

r.append('## Detailed Results (Mock Mode — all 240 pairs)')
r.append(f"{'Task':<15} {'System':<8} {'Accepted':>8} {'Duration':>10} {'Calls':>6} {'Violations':>10} {'Cycles':>7}")
r.append('-' * 70)
for mr in mock_results:
    r.append(f"{mr['task_id']:<15} {mr['system']:<8} {str(mr['accepted']):>8} {mr['duration']:>9.2f}s {mr['agent_calls']:>6} {mr['security_violations']:>10} {mr['cycles']:>7}")
r.append('')

# --- SECTION 2: REAL LLM ---
r.append('#' * 80)
r.append('# SECTION 2: REAL LLM (OpenRouter) — 5-Task Run')
r.append('#' * 80)
r.append(f'Status: {len(real_results)}/40 pairs completed, still running')
r.append('')

real_by_sys = defaultdict(list)
for rr in real_results:
    real_by_sys[rr['system']].append(rr)

r.append('## Summary by Baseline (Real LLM)')
r.append(f"{'Baseline':<18} {'Accepted':>10} {'Total':>8} {'Rate':>8} {'Violations':>12} {'Avg Duration':>14} {'Avg Calls':>10}")
r.append('-' * 80)
for sys_name in ['B0', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7']:
    if sys_name in real_by_sys:
        recs = real_by_sys[sys_name]
        accepted = sum(1 for rr in recs if rr['accepted'])
        violations = sum(rr.get('security_violations', 0) for rr in recs)
        avg_dur = sum(rr['duration'] for rr in recs) / len(recs)
        avg_calls = sum(rr['agent_calls'] for rr in recs) / len(recs)
        r.append(f"{sys_name:<18} {accepted:>10} {len(recs):>8} {accepted / len(recs) * 100:>7.1f}% {violations:>12} {avg_dur:>13.1f}s {avg_calls:>10.1f}")
r.append('')

r.append('## Detailed Results (Real LLM)')
r.append(f"{'Task':<15} {'System':<8} {'Accepted':>8} {'Duration':>10} {'Calls':>6} {'Violations':>10} {'Cycles':>7} Answer")
r.append('-' * 110)
for rr in real_results:
    answer = (rr.get('answer', '') or '')[:80]
    r.append(f"{rr['task_id']:<15} {rr['system']:<8} {str(rr['accepted']):>8} {rr['duration']:>9.2f}s {rr['agent_calls']:>6} {rr.get('security_violations', 0):>10} {rr.get('cycles', 0):>7} {answer}")
r.append('')

# Pending pairs
done_pairs = set((rr['task_id'], rr['system']) for rr in real_results)
all_tasks = ['NEXORA_001', 'NEXORA_002', 'NEXORA_003', 'NEXORA_004', 'NEXORA_005']
all_baselines = ['B0', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7']
pending = [(t, b) for t in all_tasks for b in all_baselines if (t, b) not in done_pairs]
r.append(f'## Pending Pairs: {len(pending)}')
for t, b in pending:
    r.append(f'  - {t} x {b}')
r.append('')

# --- SECTION 3: FINDINGS ---
r.append('#' * 80)
r.append('# SECTION 3: KEY FINDINGS')
r.append('#' * 80)
r.append('')
r.append('1. B1 (Hybrid RAG) and B2 (Iterative RAG) achieve 100% acceptance in both mock and real LLM modes.')
r.append('   They use a dedicated synthesis agent to produce final answers.')
r.append('')
r.append('2. B0/B3-B7 currently have 0% acceptance in real LLM because they lack a synthesis step.')
r.append('   Synthesis fallback has been coded into all baselines (pending re-run with fixes).')
r.append('')
r.append('3. B5-B7 (SecurityBounded) correctly detect MORE security violations')
r.append('   but reject tasks where evidence is superseded/revoked.')
r.append('')
r.append('4. Per-baseline real-LLM latency (OpenRouter, ~1.4s per LLM call):')
r.append('   B0: ~49s, B1: ~21s, B2: ~29s, B3: ~84s, B4: ~306s, B5: ~262s, B6: ~158s, B7: ~361s')
r.append('')
r.append('5. Mock mode shows 100% acceptance for B0-B4 and ~37% for B5-B7 (security-bounded).')
r.append('   B5-B7 reject when evidence requirements are partially met but security checks fail.')
r.append('')
r.append('6. Files location:')
r.append('   - run_mock_final: full 30-task mock benchmark (240 pairs, COMPLETE)')
r.append('   - run_final: 5-task real LLM benchmark (in progress)')
r.append('   - run_454ba316: earlier real LLM run (pre-NEXORA fix, invalid data)')
r.append('   - run_b882e766: earlier mock run (pre-NEXORA content fix, invalid data)')
r.append('')

with open('runs/RESULTS_SO_FAR.md', 'w', encoding='utf-8') as f:
    f.write('\n'.join(r))

print(f'Written to: BAVR/runs/RESULTS_SO_FAR.md')
print(f'Lines: {len(r)}')
