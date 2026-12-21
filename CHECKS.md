# Checks

Every fault found becomes a check, so it can't come back.

| Date | Fault | Check |
|---|---|---|
| 2026-12-21 | The look-ahead check missed a strategy that averaged in future prices | `test_leaks_are_caught_whatever_the_prices` |
| 2026-12-21 | With the network off, `refresh` printed pages of noise and "possibly delisted" | `test_refresh_with_no_network`, `test_no_network_keeps_everything` |
