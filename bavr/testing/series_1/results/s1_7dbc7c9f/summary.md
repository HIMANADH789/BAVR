# Series 1: Revision Strategy Comparison

| Strategy | Success | Init Calls | Rev Calls | Total Calls | Rev Cycles | Retrievals |
|----------|:-------:|:----------:|:---------:|:-----------:|:----------:|:----------:|
| SinglePass | 12.5% | 3 | 0 | 3 | 0.0 | 2 |
| SimpleRetry | 50.0% | 3 | 1 | 4 | 0.4 | 3 |
| AllAgentRevision | 100.0% | 3 | 3 | 6 | 0.9 | 5 |
| SecurityBoundedBAVR | 100.0% | 3 | 2 | 5 | 0.9 | 4 |