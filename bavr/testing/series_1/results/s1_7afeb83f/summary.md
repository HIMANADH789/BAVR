# Series 1: Revision Strategy Comparison

| Strategy | Success | Init Calls | Rev Calls | Total Calls | Rev Cycles | Retrievals |
|----------|:-------:|:----------:|:---------:|:-----------:|:----------:|:----------:|
| SinglePass | 33.3% | 3 | 0 | 3 | 0.0 | 2 |
| SimpleRetry | 100.0% | 3 | 1 | 4 | 0.7 | 3 |
| AllAgentRevision | 100.0% | 3 | 2 | 5 | 0.7 | 4 |
| SecurityBoundedBAVR | 100.0% | 3 | 1 | 4 | 0.7 | 3 |