# Baselines

Comparison architectures for the BAVR revision strategy experiments (Series 1).

## Baselines

### SinglePass (Baseline A)

**Algorithm**: Execute all agents once, no revision.

```
Initial: all N agents execute → proposals → evidence → evaluation
         → if satisfied: ACCEPT
         → if not: FAILURE (no revision)
```

- **When it succeeds**: Initial state already satisfies all conditions
- **When it fails**: Any initial insufficiency causes permanent failure
- **Agent calls**: N (initial only)

### SimpleRetry (Baseline B)

**Algorithm**: After rejection, retry ONLY the agent(s) that received REJECT security decisions.

```
Initial: all N agents execute → proposals → security evaluation
         → identify agents with REJECT decisions
         → retry ONLY those agents
         → re-evaluate
```

- **Key distinction**: Only retries agents whose proposals were policy-rejected
- **Cannot detect**: Frontier unsatisfaction without policy rejection (e.g., wrong evidence type)
- **Agent calls**: N + number of rejected agents

### AllAgentRevision (Baseline C)

**Algorithm**: After rejection, rerun ALL agents regardless of which failed.

```
Initial: all N agents execute → proposals → evidence → evaluation
         → if not satisfied: rerun ALL N agents
         → re-evaluate
```

- **Guaranteed**: Will eventually succeed if any single revision can fix the issue
- **Wasteful**: Re-executes agents that already succeeded
- **Agent calls**: N × (1 + revision rounds)

## Metrics Schema

All baselines expose:

| Metric | Definition |
|--------|-----------|
| `accepted` | Whether the system reached acceptance |
| `initial_agent_calls` | Agents invoked during initialization |
| `revision_agent_calls` | Agents invoked during revision |
| `total_agent_calls` | initial + revision calls |
| `outer_revision_cycles` | Number of revision rounds |
| `total_retrieval_calls` | Backend retrieval invocations |
| `communication_count` | Messages sent via CommunicationRouter |

## Usage

```python
from tests.baselines.single_pass.system import SinglePass
from tests.baselines.simple_retry.system import SimpleRetry
from tests.baselines.all_agent_revision.system import AllAgentRevision

# All baselines share the same interface
system = SimpleRetry(...)
result = system.run(query, context)
print(result.accepted, result.total_agent_calls)
```
