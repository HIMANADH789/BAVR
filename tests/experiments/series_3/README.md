# Series 3: Evidence Frontier Scheduling

## Scientific question

Does an explicit evidence frontier select only agents capable of resolving the currently unresolved requirements, while avoiding revision after the frontier is satisfied?

## Scenarios

- `partial`: some requirements are already satisfied.
- `wrong_type`: evidence exists at the right node but has the wrong type.
- `redundant`: duplicate evidence does not change the unresolved frontier.
- `satisfied`: all requirements are satisfied and revision selection must be empty.

## Strategies

| Strategy | Behavior |
|----------|----------|
| AllAgents | Select every agent. |
| SecurityFeedback | Select agents with policy rejection signals. |
| FrontierDriven | Select agents mapped to unresolved requirement sources. |

The capability oracle is the set of configured agents whose nodes can satisfy an unresolved requirement. Series 3 records exact selected agent IDs, so precision and recall are measured from selections rather than aggregate call counts.

## Run

```bash
bavr/venv/Scripts/python -m tests.experiments.series_3.run --mode mock --seed 42 --repetitions 3
```

Results are written to `testing/series_3/results/<run_id>/` when no output directory is supplied.
