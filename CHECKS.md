# Checks

Every fault found becomes a check, so it can't come back. Rows from before the rewrite are kept where the part survived; the full old list is in git, on `main` before Argus 5.

## Argus 5.9

Found on 2026-12-26 and 27 by reviewers who tried to break each part. The worst ones are here. Smaller ones have tests too.

### The data

| Fault | Check |
|---|---|
| The test that compares today's answers with the old ones didn't notice when every saved exchange rate was doubled | `tests/golden.py` now reads the saved rates too, and fails |
| A test could write to the real data file | `test_the_tests_leave_the_real_file_alone` |
| An older download saved late became the newest | `test_an_older_download_is_refused` |
| A short answer for an exchange rate left a hole in the history strategies are tested on | `test_a_short_answer_leaves_no_hole_in_the_history`, `test_any_order_of_compares_and_tests` |
| Removing a ticker could delete an old file that changed after the move | `test_what_was_written_since_is_left` |
| One changed byte in the file gave wrong prices without a word | `test_no_changed_byte_gives_a_wrong_figure`, `test_a_changed_figure_is_never_read_saved_over_or_passed_on` |
| Sliders on a result from 5.8 used newer prices than it was tested on | `tests/test_attempt.py`, `tests/test_move.py`, and all 18 answers match 5.8's |
| Half an emoji in a company name made a good file look damaged, and stopped the move | `test_half_an_emoji_in_a_name_stops_nothing` |

### Backups

| Fault | Check |
|---|---|
| The message about a damaged file didn't say which backup to use, and its command failed when pasted | Pasted from another folder, with a space in the path. `tests/test_store.py` checks the words |
| A daily run that was cut off made no backup | `tests/test_daily.py` |
| A clock that was once ahead let the best backup be deleted | `test_a_clock_that_was_ahead_hides_no_loss` |
| A save during a restore could be lost, though Argus said it was saved | `test_a_save_that_waits_for_a_restore_goes_into_the_restored_file`, `test_a_save_to_a_file_someone_swapped_is_refused` |
| After a restore, a download's number could be used again, so an old result showed other prices | `test_a_number_is_never_given_twice`, `test_a_version_is_never_another_download_after_a_restore` |
| One damaged backup blocked every other backup and restore | `test_one_damaged_backup_stops_nothing` |
| Restoring a copy named `argus.bak` waited a minute for itself | `test_a_file_beside_it_with_another_ending_can_be_restored` |

### Collecting and agents

| Fault | Check |
|---|---|
| Asking for two tickers also collected everything else that was waiting | `tests/test_collect.py` |
| Three tickers that always fail stopped the rest from being collected | `test_three_that_always_fail_do_not_stop_the_rest` |
| Half of a company reply was saved as if it were whole | `test_a_reply_cut_short_is_not_kept` |
| One garbled error from Yahoo stopped all collecting for good | `test_half_an_emoji_in_an_error_stops_nothing`, `test_one_that_crashes_the_collector_goes_last` |
| An agent waited for ever on a collector that had died | `test_a_collector_that_stops_is_said` |
| An agent was told Yahoo couldn't be reached when it could | `test_an_old_failure_is_not_the_network` |
| The same version could give an agent different company figures later | `test_one_reply_always_gives_the_same_figures` |
| Hidden tickers could be read as a currency pair | `test_the_pairs_follow_the_basket`, `test_reserved_tickers_are_refused_everywhere` |

### On a Mac

Found on 2026-12-29, the first time it ran on one.

| Fault | Check |
|---|---|
| Four backup tests failed, because macOS gives its temporary folder through a link | The tests' shared folder is now the real one. `scripts/test` on a Mac |
| A test's answer depended on whether this Mac's daily run was on | `test_a_refused_backup_is_not_also_said_to_be_missing` now pretends it isn't on a Mac |
| 5.9 still called itself 5.8.0 | Read from the built app. No automatic test |
| In a comparison, the label under the pointer landed on the names under the chart, and the two texts ran together. It was in 5.8 too. The label was as wide as a strategy's name needs, so it was pushed off a narrow chart | `aComparisonsLabelStaysOnItsChart`, and pictures at five widths, `mix-label-*` |
| The first fix cut HOGS.L short | The same test now measures the real text |

## Argus 5.8

Found on 2026-12-26 by three role-played reviewers a stage, by a separate check of the sums, by looking at pictures and by driving the window. The reviews are in [docs/reviews/2026-12-compare](docs/reviews/2026-12-compare/README.md).

### Stage 1: two to four tickers

| Fault | Check |
|---|---|
| Maybank's warning that its opens only repeat the last close was missing from the comparison, where it flattered every strategy | Looked at, in `compare-3-1280-panel`. No automatic test |
| Clicking a ticker that was still waiting for its test led to a blank page | Driven. No automatic test |
| "Beat" and "made more than just holding" were said of losses | `theSentenceWithTiesAndNone`, and the dot's note says "even if both lost" |
| The warning about luck was hidden behind the **?** | Looked at |
| Bold on "Worst drop" could disagree with the ringgit figure under it | `theBoldDropNeverArguesWithTheLineUnderIt` |
| Trading costs weren't mentioned in sight | Looked at |
| Nothing on the page said what 1155.KL is | Names under the tickers. Looked at |
| Why the strategies start later was under the grid, where the figures already looked wrong | Looked at, in `compare-4-1280-panel` |
| A failed answer took away the currency and range that may have caused it | Looked at, in `compare-trouble` |
| Stop scrolled out of sight | It's above what scrolls. Looked at |
| The strategies panel turned a three-ticker table into blocks | `thePanelNeverTakesTheColumnsAway` |
| Warnings gave the ticker twice, and the same date twice | `notesAreBrief` |
| Back said "Back to search" when it goes to the comparison | Read in the code |
| VoiceOver wasn't told of search rows, tests, answers or tickers left out | In the code. Not heard |
| Escape during a test left the page. The first fix then stopped the test when he meant to close the panel | It closes the panel first, then stops the test, then leaves. Driven for the test |
| "Growth, in USD" said "same" for every ticker when all were in USD | `noSecondGrowthWhenAllAreInThatCurrency` |
| A gap in one ticker's prices hid another's fall in ringgit | `test_a_gap_hides_no_fall_and_is_said` |
| Yahoo's wrong euro and yuan days, 9% out for one day, got past the 10% rule | `test_a_smaller_mistake_goes_only_if_the_next_day_is_back` |
| A rate mistake of two sizes kept its second day | `test_a_mistake_of_two_sizes_is_left_out_whole` |
| "Starts" could blame the wrong ticker for a gap | `test_a_gap_at_the_start_blames_the_right_one` |
| "Ends" blamed a ticker, or nothing, when old rates ended the chart | `test_rates_over_a_week_old_end_the_chart` |
| Old rates were reported as tickers sharing too few days | `test_old_rates_are_not_the_tickers_fault` |
| A ticker with no currency was reported as a failed download | `test_a_ticker_with_no_currency_is_named` |

### Stage 2: five to eight tickers

| Fault | Check |
|---|---|
| The top of the ranking read as the best one to buy | It says so in sight. `theRanking`, looked at |
| "Suited its past" was said even when holding won on every ticker | `theRanking` |
| "Stood out" covers other years than the figures beside it, and hid that it's for the bumps taken | "All years" in its heading, and the **?**. Looked at |
| "Stood out" stayed "2 of 9" when ranked by one strategy | `test_wins_tries_and_luck_are_counted`, `theRanking` |
| The ranking and the opening page counted "stood out" by different rules | One function, `report.stands_out`. `test_wins_tries_and_luck_are_counted` |
| One young ticker cut everyone's years, and nothing said how much that matters | `test_yearly_growth_above_just_holding_by_hand` |
| A young ticker led the list with its warning elsewhere | It's on the row. `theRanking` |
| A gap in one ticker's prices was blamed on another's first or last day | `test_a_gap_is_named_not_another_tickers_first_or_last_day` |
| A strategy that had lost everything dropped out of the middle | `test_a_strategy_that_had_lost_everything_counts_as_losing_it` |
| Too few shared days offered a currency and a range, which can't help | It names the ticker to take out. `test_under_a_year_is_refused` |
| Going from eight to six could leave a line in a colour only meant for names | In the code. Not seen |
| Six tickers in a 900 wide window became a long strip | `thePanelNeverTakesTheColumnsAway` |
| "Rank by" carried over to the next comparison | In the code. No automatic test |
| Rows slid with Reduce Motion on | In the code. Not seen |
| VoiceOver wasn't told what a change of view took away, or of a new order | In the code. Not heard |
| With one strategy picked, the line at the top still spoke of all of them | `theRanking` |
| Results that end early were blamed on the youngest ticker | `test_under_a_year_is_refused` |

### Stage 3: watchlists

| Fault | Check |
|---|---|
| Return in the Save card wrote over the list, and a ticker that had only failed to load was lost from it | Return only saves a new name. Update says what it takes out. `whatUpdatingWouldChangeIsSaid`, driven |
| A ticker that was left out had no way back but reopening the list | "Try again" beside the reason. Driven |
| Old prices had to be tested again one page at a time | "Test these again" on the comparison. Driven for one |
| A close from days before the others passed for today's price in ringgit | `aCloseFromBeforeTheOthersIsDated` |
| "Delete Everything I…?" fitted two lists | More of the name, and its tickers. Looked at, in `watch-delete` |
| The third tile in a narrow window was a sliver | Looked at, in `watch-home-418` |
| An old refusal was still there when the card opened again | In the code. Not driven |
| Escape didn't cancel a rename once the field had lost the keyboard, and a question stayed open after leaving | In the code. Not driven |
| The keyboard and VoiceOver lost their place after a rename, a delete or a save | In the code. Not heard |
| The pictures showed sentences the engine doesn't say | They now use its real ones. `watch-damaged`, `watch-refused`, `watch-taken` |
| Buttons 20 points wide with opposite effects | 28 now |
| Taking out a ticker while it was tested again said it had failed | In the code. Not driven |
| A rename or delete on the last tile in view opened past the edge | It scrolls into view. Driven |
| After a delete, the keyboard was nowhere | It moves to the next tile. Driven |

### Stage 4: mixes

| Fault | Check |
|---|---|
| The pictures' made-up mixes said "reset" over figures left alone | They're drawn from the engine's own answers, by `scripts/compare-shots` |
| A panel over the page had grey slider knobs, and closed behind the page's cards | Driven |
| Arrow keys lost the split: three up and three down on 40/30/20/10 gave 40/35/15/10 | `threeStepsUpAndThreeDownEndWhereTheyBegan`. Driven with the keys |
| Taking a ticker out and putting it back lost its weights | `aSplitComesBackWithItsTickers`. Driven |
| With four tickers, the mix's line was behind the panel, and its figures below the fold | It stands beside the page, and the figures stay above the sliders. Pictures at 900 |
| The panel went blank while a new ticker was tested | "The mix waits until KO is tested." Driven |
| "Today's weights" read as Argus's own suggestion | `theWordsForAnAnswer`: "By 24 Dec 2026 your split had drifted to" |
| VoiceOver didn't say that the other sliders had moved | `theWordsForAnAnswer`. Not heard |
| Choosing a strategy with hindsight had no warning | `aStrategySaysHowOftenItStoodOut`, `test_how_often_the_strategy_stood_out`. Driven |
| A late start blamed "learning" on a mix that's just held, and didn't say a fall could be missing | `test_a_young_ticker_moves_the_start_and_is_named` |
| "They can differ a little" was up to 8 points. The first fix then blamed the last day's move, which was the wrong reason | It says one uses opening prices and the other closing, and by several points |
| The luck sentence went away while each new answer came, so what's under it would jump in a drag | It stays while the strategy does. Driven, caught between two answers |
| "Stood out from luck on 0 of 4" was hard to read, and didn't say it covers every tested year | `aStrategySaysHowOftenItStoodOut` |
| A gap in one ticker hid another's fall in "Each just held" | `test_a_gap_in_one_cannot_hide_anothers_fall` |
| A ticker with none of the money could stop the mix | `test_one_with_none_of_the_money_cannot_stop_the_rest` |
| A mix that lost everything answered with NaN | `test_a_mix_that_lost_everything_has_no_shares_left` |
| "Try a longer range" where none could help | `test_too_few_days` |
| A reset that cost something "took 0.00%" | `whatsBehindTheQuestionMark` |

## Argus 5.7

Found on 2026-12-26 by a review agent, by looking at pictures and by driving the window.

| Fault | Check |
|---|---|
| A quiet year at its low said "Near its high" | `stockPills` |
| One odd year bent "P/E below its past" | `stockPills`. It's now against every known year |
| "Loses money" could sit beside a P/E | It says "Lost money last year". `stockPills` |
| Average of five "never beats its own best member". On TSLA it did | Reworded to "rarely" |
| If the engine died mid-drag, the last answer stayed as "Yours" | Driven, by freezing and killing it. No automatic test |
| A slider could silence the monthly plan's question | `test_a_line_in_and_a_line_out` |
| That test passed with no answers at all | It now waits for both kinds |
| Turn of month's reason was wages being invested, which its own source rules out | Reworded |
| Three strategies were nearly the same green | Measured, and looked at |
| Clicking a line depended on where the pointer last hovered | Driven |
| Tags had small ticks at their sides | Looked at. No automatic test |

## Argus 5.6

Found on 2026-12-26 by looking at pictures and by driving the window.

| Fault | Check |
|---|---|
| "That isn't a 8% chance" | `aOrAn` |
| The names under the chart had small ticks at their sides | Looked at. No automatic test |
| The list appeared at once instead of sliding | Driven |
| Opening the panel in a narrow window sent the cards across each other | Driven. No automatic test |
| Long names were cut off in the panel's list | Looked at, at 566 and 418 wide |
| Just holding said +26% beside a chart saying +28% | Explained behind the **?**. It's open to open against close to close |
| "Hide strategies" showed when there were none | The picture set draws `none`. Looked at |
| The right column of cards ended far above the left | Looked at |
| The cards showed the last setting beside a result that came from all of them | `aSettingThatChangedSaysSo` |
| Choosing the chosen strategy again cleared it from the list, and did nothing visible while lines were hidden | `choosingNeverHidesWhatYouAskedFor`, and driven |
| "Open Strategies" named a button that had shrunk to a symbol | It keeps its name, and the text shows the symbol. Looked at |
| Cautions vanished on Full chart | The picture set draws `strategies-full`. Looked at on 1155.KL |
| "The ranking says little" pointed at a list no longer beside it | `smootherIsNotRicher` |
| Buy the dip's sources were called tests, and one isn't | Reworded. Looked at |
| "RSI 30" and "20% swings" weren't explained | `aSettingThatChangedSaysSo` |
| Tab could reach the page behind the list, and the list had no Close button | The page is switched off behind it. Close driven, Tab not |
| The list came back after a stopped retest | Fixed in the code. Not driven |
| At 418 wide, which macOS can squeeze the window to, both tabs were cut off on the left | The picture set now draws that width. Looked at |

## Argus 5.5

Found on 2026-12-25 by looking at pictures of every screen and by driving the window.

| Fault | Check |
|---|---|
| Figures in a card stood further apart than the cards did, so the page looked tight | `roomierOutsideThanIn` |
| At 851 wide, the buttons over the chart pushed it a point past its column | The picture set draws `small-one` at that size. Looked at |
| The price label covered the line on the short chart, and nearly the whole chart on Strategies | `theLabelKeepsOffTheLines`, and the picture set now draws the label |
| At 566 wide the strategies covered the chart and lost their names. macOS can make the window narrower than its smallest size | `aNarrowWindowGetsOneColumn`, and the picture set now draws that width |
| The page was cut off sharply under the header when scrolled | It fades. Driven |

## Argus 5.4

Found on 2026-12-25 by two agents, by looking at pictures of every screen, and by driving the window.

| Fault | Check |
|---|---|
| At 851 wide, choosing a strategy pushed the sidebar off the right edge | Driven, and the picture set now draws `small-one` at that size |
| A big loss was the longest bright bar, so it looked like the best result | Losses are hollow. Looked at |
| The mark for just holding had no key | Named above the list. Looked at |
| A tile's line was stretched to fill its box, so the euro's 10% fall looked like Bitcoin's 44% | `aQuietYearLooksQuiet` |
| Every fall was stretched to fill its box, so 16% looked like 59% | They share a scale down to zero. Looked at. No automatic test |
| Tiles showed an old price as if it were today's | They give its date once it's a week old. `aTileReadsAnyFormat` checks only that the date is read |
| VoiceOver could no longer get the past P/E figures, or a tile's price | `picturesAreReadAloud`. The tile was read in the code |
| Two cautions had gone behind the **?**: that the worst fall can happen again, and that prices jump on results | `cautionsStayInSight` |
| "15–20%" was drawn at 20% | Drawn at 17.5%. No automatic test |
| A currency's **?** opened an empty box | It has none when there's nothing to add. No automatic test |
| The sliding pill covered the name beside it on its way past | Driven |
| Debt went unmentioned when Yahoo had no spare cash figure | `debtIsSaidWhenSpareCashIsnt` |
| With Reduce Motion on, sections and pills still slid | Fixed in the code. Not seen on screen |
| Soybeans, priced in US cents, read "USX 1,279.25", and its tile cut that short | `inUSCents`. A tile gives up the yearly change before it cuts a price, looked at with a made-up one in won |

## Argus 5.3

Found on 2026-12-25 by six agents and by driving the window.

| Fault | Check |
|---|---|
| A price Yahoo got wrong was shown as Shell's worst fall ever | `test_a_jump_that_may_be_a_mistake_is_named_only_where_it_counts`. It's said beside the number, not removed, because Apple's -52% day looks the same and may well be real |
| "Highest close" and the averages used prices lowered for dividends, so they matched nothing a broker shows | `test_levels_are_real_closes_and_moves_count_dividends` |
| Yahoo's quick figure for free cash was far off, and the yearly statement is up to two years old. Google: -$1 billion, $73 billion, and $20 billion over its last four quarters | `test_spare_cash_is_the_last_four_quarters_when_they_follow_on`, `test_spare_cash_is_the_yearly_statement_when_there_is_one` |
| "Years to repay" was nonsense for utilities, property trusts, finance firms and Toyota | `debtThatRepayingSaysLittleAbout` |
| A false one-day spike wasn't named as a possible mistake | `test_a_false_spike_is_named_too` |
| "Latest results" could be a quarter behind when Yahoo had the newest but not its sales | `test_newest_results_without_sales_are_not_passed_over` |
| Profitable companies that spend heavily were told to "start making money" | `aLoss` |
| "Two years in three land within this of its average" wasn't true: 30% of the time for Bitcoin | Reworded. No automatic test |
| "No better. It made more" contradicted itself, and the ranking means little when everything loses | `smootherIsNotRicher` |
| The chart dropped peaks and falls when it thinned long histories | `thinningKeepsEndsPeaksAndFalls` |
| "The high on 27 Dec 2021" was only where the date range began | `theRideFollowsTheRange` |
| Yearly figures hid a change since: Rivian's sales were up 8%, but 38% in its newest results | `test_the_latest_results_against_a_year_before` |
| Currency prices were cut to two decimals, and pence could pass for pounds | `smallCurrencyPrices`, `inPence` |
| Choosing a strategy while they were hidden showed nothing. Escape left the page instead of closing the strategy | Driven |
| After going back, the search box didn't take typing | Driven |

## Argus 5.1

Found on 2026-12-23, by driving the real window and by three agents: speed, ease of use, and bugs. "Driven" means repeated in the real window with real key presses, because the app's own screens have no automatic tests.

| Fault | Check |
|---|---|
| A test sat on "Starting" for a minute: the idle search held up every other pipe | `aQuietPipeDoesNotHoldUpAnother` |
| Two pairs of line colours looked the same to colour-blind eyes. I'd only checked neighbours | All five checked against each other with the palette script. No automatic test |
| "Beats holding" was said of strategies that made less money | `wording`. It now says "better for the risk", and "it made less than holding" when that's so |
| "gold" and Return tested a company called Gold.com | `test_gold_means_the_metal_before_the_company_called_GOLD` |
| Gold futures were called "Gold Feb 27" | `test_a_future_is_not_called_after_a_month` |
| Return on an empty box, or before new results arrived, tested something you couldn't see | Driven |
| Opening a ticker during a remove stuck on "Testing" for good | Driven |
| A removed ticker turned up again looking tested | Driven |
| Offline, tested tickers couldn't be found by typing | Driven |
| An old error stayed on screen | Driven |
| A search engine that stopped listening closed the app | Driven, with a fake engine |
| Searching within an exchange missed nearly everything: "energy" on Bursa found nothing | `test_words_are_looked_for_in_the_whole_exchange` |
| "Funds" was empty for Malaysia, China and India, and never found mutual funds | `test_funds_yahoo_files_under_shares`, `test_funds_include_mutual_funds` |
| "Biggest" was led by receipts too new to test | `test_nothing_typed_lists_the_biggest_that_are_old_enough_to_test`, `test_a_first_page_of_new_ones_is_read_past` |
| Results from 5.0 dropped off the list after an update | `test_results_from_5_0_stay_listed` |

## Argus 5

| Date | Fault | Check |
|---|---|---|
| 2026-12-23 | One weekend session made an Indian share a 365-day market | `test_a_few_weekend_sessions_are_not_365_days` |
| 2026-12-23 | Asian tickers were refused with "0.0 years", because Yahoo hadn't filled in the newest close | `test_yahoo_has_not_filled_in_the_newest_close`, `test_a_day_with_a_missing_price_is_left_out_not_the_history` |
| 2026-12-23 | Real crashes were called possible mistakes | `test_a_huge_day_is_mentioned` |
| 2026-12-23 | The forest stopped on tickers with a few days of missing volume | None needed: the forest went in 5.1 |
| 2026-12-23 | Oil's day below zero read badly | `test_oils_negative_day_reads_plainly` |
| 2026-12-23 | The top of the page said 6.7 years and the note under it 6.6 | `test_the_note_and_the_result_say_the_same_years` |
| 2026-12-23 | M&M.NS has 12 holidays at double the price, and strategies could trade on them. Found by the agent that rebuilt the numbers | `test_a_jump_on_a_day_nobody_traded_is_left_out`, `test_a_jump_stays_when_it_traded_or_the_ticker_never_has_volume` |

Found by the agent that tried to break it, on 2026-12-23. Tests are in `tests/test_outside.py` unless named.

| Fault | Check |
|---|---|
| A ticker that stopped trading in 2019 showed a "latest decision" with no warning | `test_prices_that_stopped_are_said` |
| If Yahoo dropped old days for good, Argus kept its old copy for ever | `test_a_short_download_is_waited_out_then_used` |
| "Better, could be luck" was said of strategies that lost 98% or never traded | `test_losing_money_or_never_trading_is_no_better` |
| The look-ahead check said all was well after skipping a strategy | `test_check_says_what_it_skipped` |
| A strategy that saved its answers got past the check | `test_answers_saved_from_an_earlier_look` |
| So did a fixed price such as "under $5", which later splits change | `test_a_fixed_price_is_a_leak` |
| Dividends on days left out were lost | `test_dividends_on_days_left_out_are_paid_the_next_day` |
| ^GSPC's opens repeat the last close on 40% of days, which flatters trades | `test_opens_that_repeat_the_last_close_are_said` |
| Testing in the morning hid the afternoon's new prices | `test_a_new_day_at_the_exchange_downloads_again` |
| One odd strategy could spoil a whole ticker | `test_odd_settings_and_scores_are_made_plain`, `test_the_wrong_days_fail_alone` |
| One damaged result broke every ticker | `test_one_damaged_result_spoils_nothing` |
| A killed check left its workers running | `test_stopping_a_check_leaves_nothing_behind` |
| Some commands failed with a page of code | `test_faults_are_one_line_for_every_command` |
| The chart went flat after a near-total loss | `test_tiny_balances_are_kept`, and UVXY looked at on screen |
| An enormous percentage crashed the app | `chartLines` in the Swift tests |
| BRK.B and dead tickers only said "check the spelling" | `test_a_dot_for_a_dash_gets_a_hint` |
| `argus new None` and strategies with dataclasses wouldn't load | `test_names_python_keeps_for_itself`, `test_dataclasses_load` |
| `scripts/build-app` could fail without a word | Its errors are no longer hidden. No automatic test |

Found on 2026-12-25, building 5.2.

| Fault | Check |
|---|---|
| Going back from a result cleared the search | Driven |
| A test could finish before the joke changed once | Driven: two jokes in a 2.3 s test |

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
