# Proof

All three steps. Checked on 2026-12-21 on Kyle's Mac.

| Done means | Evidence |
|---|---|
| Same prices, same results | `argus run` twice on real prices: result files identical apart from the run time (step 1, two strategies); `test_same_prices_same_bytes`; the forest is seeded, `test_same_seed_same_answer` |
| No strategy sees the future | `argus check`: all seven pass on SPY, SLV and Bitcoin, and the planted leak is caught. Tests catch a quieter leak on 8 price histories |
| Holding matches last open / first open | `test_holding_matches_the_opens`, and the prototype's separate sum on all 11 real assets |
| Each bad download is refused | One test per kind in `tests/test_prices.py`; the last good copy is still used |
| A strategy is one new file | `argus new`, then a refresh in the app: it appeared as No. 008, and `git status` showed only that file |
| Refresh and run under 2 minutes | 4 s and 31 s |
| The app's sums match the engine's | `Argus --check`: 77 results, largest difference 0.000006 |
| No network | The app opens on the last results and says so. On a first run with no network, it says there are no saved prices yet |
| Quitting mid-run | No engine process left, `test_stopping_a_run_leaves_nothing_behind` and in the app |
| Other failures | Engine missing, damaged results file, broken strategy file: each tried in the app, each gives one plain sentence |
| Screens looked at | 1280x860, 1000x760 and 1000x1300: catalogue, compare with 4, 2, 1 and 0 strategies, replay, one year |

## Not shown

- Clicks, hovering and the menus by hand. The screens were set up in code.
- Whether Yahoo's prices are right. No second source yet, and choosing one needs Kyle.
- Whether the trading costs are realistic. They're guesses.
- [ ] Kyle: a week of opening it.
- [ ] Kyle: choose a second price source for a one-off comparison.
