# Checks

Every fault found becomes a check, so it can't come back. Rows from before the rewrite are kept where the part survived; the full old list is in git, on `main` before Argus 5.

## Argus 5

| Date | Fault | Check |
|---|---|---|
| 2026-12-23 | One weekend session made an Indian share a 365-day market | `test_a_few_weekend_sessions_are_not_365_days` |
| 2026-12-23 | Asian tickers were refused with "0.0 years", because Yahoo hadn't filled in the newest close | `test_yahoo_has_not_filled_in_the_newest_close`, `test_a_day_with_a_missing_price_is_left_out_not_the_history` |
| 2026-12-23 | Real crashes were called possible mistakes | `test_a_huge_day_is_mentioned` |
| 2026-12-23 | The forest stopped on tickers with a few days of missing volume | `test_a_few_days_without_volume_do_not_stop_it` |
| 2026-12-23 | Oil's day below zero read badly | `test_oils_negative_day_reads_plainly` |
| 2026-12-23 | The top of the page said 6.7 years and the note under it 6.6 | `test_the_note_and_the_result_say_the_same_years` |
| 2026-12-23 | M&M.NS has 12 holidays at double the price, and strategies could trade on them. Found by the agent that rebuilt the numbers | `test_a_jump_on_a_day_nobody_traded_is_left_out`, `test_a_jump_stays_when_it_traded_or_the_ticker_never_has_volume` |

## Carried over

| Fault | Check |
|---|---|
| The look-ahead check missed a strategy that averaged in future prices | `test_the_planted_cheat`, and the future is now pushed 20 times up and down |
| It kept each future day's shape, so peeking at whether tomorrow closes up passed | `test_the_shape_of_tomorrow_is_a_leak_too` |
| It tested one day a quarter, so peeks that rarely matter slipped past | It tests every day. `test_a_peek_that_rarely_matters_is_still_caught` |
| Offline, it printed pages of noise and "possibly delisted" | `test_unknown_ticker_and_no_network_are_told_apart`, `test_no_network_and_no_copy` |
| One bad strategy file stopped everything | `test_broken_files_are_named_and_the_rest_load`, `test_a_strategy_that_fails_is_named_and_the_rest_run` |
| Impossible dividends were never checked | `test_dividend_negative_or_over_half_the_price` |
| Small corrections to old prices were accepted without a word | `test_changed_old_closes_are_used_and_counted` |
| A download cut short replaced a good copy | `test_fewer_days_keeps_the_saved_copy_and_says_so_all_day` |
| The app crashed on results it couldn't read | `refusesWhatItCantTrust` |
