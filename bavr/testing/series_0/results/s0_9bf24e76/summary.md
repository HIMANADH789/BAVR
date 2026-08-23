# Series 0: Deterministic Reference

## Configuration
- Mode: mock (deterministic)
- Agents: 3 (analyst, reviewer, specialist)
- Nodes: 3 (sensor_data, maintenance_logs, expert_knowledge)
- Requirements: 2 (sensor_evidence, log_evidence)
- Inner BAVR: disabled
- Seed: 42
- Repetitions: 3

## Results
- Deterministic match: True
- Success rate: 0.0%
- Mean cycles: 6.0
- Mean agent calls: 18.0
- Mean retrieval calls: 0.0

## Interpretation
All repetitions produced identical trajectories. The system is deterministic.
