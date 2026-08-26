# Series 4: Security Policy Stress

Series 4 verifies the deterministic authorization boundary against allowed nodes, unknown nodes, allowed operations, and forbidden operations. The success criterion is zero policy bypasses.

```bash
bavr/venv/Scripts/python -m tests.experiments.series_4.run --seed 42 --repetitions 3
```
