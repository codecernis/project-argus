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

Found by three separate agents on 2026-12-21, after everything above. Tests are in `tests/test_audit.py` unless named.

| Fault | Check |
|---|---|
| The look-ahead check kept each future day's shape, so peeking at whether tomorrow closes up passed | `test_the_shape_of_tomorrow_is_a_leak_too` |
| A split that arrived before Yahoo rescaled old prices was accepted, then blocked the real prices for good | `test_a_split_before_yahoo_rescales_is_refused_then_the_real_one_is_taken` |
| The app crashed if results became unreadable while open | Old results stay up. `damagedResultsAreRefused`, and tried in the app |
| A crashed refresh said nothing | Tried in the app with an engine that crashes |
| Quitting mid-test left old results until the next day | `unfinishedTestsAreRunAgain`, and tried in the app |
| One bad strategy file (a number without quotes, or one that exits) stopped everything | `test_facts_that_are_not_text_and_files_that_exit` |
| `run --strategy` kept old results of another strategy that had been edited | `test_an_edited_strategy_is_never_kept` |
| `run --asset` claimed new dates for assets it hadn't tested | `test_the_index_only_claims_what_was_tested` |
| Dividends were never checked | `test_impossible_dividends`, `test_a_dividend_that_vanished` |
| Two refreshes at once could crash; a damaged status file broke every later one | `test_two_refreshes_at_once`, `test_a_damaged_status_file_is_not_the_end` |
| Under two years of prices crashed Compare | `test_too_little_history_is_said_not_written` |
| Small corrections to old prices were accepted without a word | `test_huge_changes_are_refused_and_small_ones_are_mentioned` |
| Opening Argus just after midnight in Kuala Lumpur used up the day's refresh before New York closed | `refreshOnceADay` |
| The key numbers in the left panel were cut off, with no sign of more below | Numbers now come before the chart, and the edge fades. Looked at on screen |

Found when the bug hunter tried to break those fixes:

| Fault | Check |
|---|---|
| One wrong latest price blocked the asset once it was corrected (caused by a fix above) | `test_a_wrong_latest_price_can_be_corrected` |
| A dividend moved by a day was refused for good; one ten times too big was accepted | `test_a_dividend_may_move_a_few_days_but_not_change_size`, `test_a_split_must_rescale_dividends_too` |
| The look-ahead check tested one day a quarter, so peeks that rarely matter slipped past | It now tests every day. `test_a_peek_that_rarely_matters_is_still_caught` |
| Accepting a history that's too short left Argus re-testing for ever | `test_history_cut_short_takes_its_old_results_away` |
