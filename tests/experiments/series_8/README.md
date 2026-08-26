# Series 8: Outer versus Inner BAVR

Runs the same deterministic application with inner BAVR disabled and enabled. The enabled configuration must execute inner steps; outer-only must execute none.

```bash
bavr/venv/Scripts/python -m tests.experiments.series_8.run --seed 42 --repetitions 3
```
