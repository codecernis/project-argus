# Checks

Every fault found becomes a check, so it can't come back.

| Date | Fault | Check |
|---|---|---|
| 2026-12-21 | The look-ahead check missed a strategy that averaged in future prices | `test_leaks_are_caught_whatever_the_prices` |
| 2026-12-21 | With the network off, `refresh` printed pages of noise and "possibly delisted" | `test_refresh_with_no_network`, `test_no_network_keeps_everything` |
| 2026-12-21 | Stopping a run could leave its workers running; the first test for it passed without testing anything | `test_stopping_a_run_leaves_nothing_behind` watches the real workers |
| 2026-12-21 | Offline on the first run, the app spoke of "last good prices" that didn't exist | `whatItSays` |
| 2026-12-21 | Offline, the app re-ran every test each time it was clicked | Tried at most every 10 minutes, and skipped when prices haven't changed. No automatic test |
| 2026-12-21 | Breakout and the forest were near-identical greens | Colours in `Theme.swift`; seven can't all pass a colour-blindness check in every pairing, so each line also has its own dash |
