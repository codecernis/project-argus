# Proof

## 5.9: one place for the data, and a way in for agents

Evidence for the [plan](docs/superpowers/plans/2026-12-26-data-store.md), gathered from 26 to 29 December 2026 on a cloud machine running Linux, with made-up prices and a pretend Yahoo. One agent built each part and another tried to break it, then two more reviewed the whole thing.

| # | Done means | Evidence |
|---|---|---|
| 1 | Tests pass | 739 of 741 Python tests. The other two fail only on that machine, which runs as an administrator, and did before this work. The Swift tests need a Mac |
| 2 | The app's answers haven't changed | Answers to a test, a list, sliders, comparisons, a mix, a watchlist and a removal were saved from 5.8's code. The new code gives the same ones: no differences. On other made-up data, some comparisons in a second currency differed by up to 0.007%, because tiny rounding changes in exchange rates are now ignored. No Swift, strategy or scoring file changed |
| 3 | Old data moves over whole | A home made by 5.8 with 13 tickers, a watchlist and rates: the move took about a second and "Everything matches." Stopped at four points, it finished next time |
| 4 | Nothing is lost when Argus is killed | 45 kills while moving, and over 300 while saving, backing up and restoring. No file was damaged, and nothing that was reported as saved was lost |
| 5 | Several programs can use it at once | Savers, readers, backups and restores raced each other. Nothing was lost in the final code |
| 6 | Damage never gives a wrong price without a word | 3,000 changes of one byte: no wrong price went unmentioned. 2,650 random histories, read 70,000 times: a good file was never called damaged |
| 7 | An old result always means the same prices | 240 random runs of saves, losses, restores and wrong clocks: no download's number was used twice |
| 8 | Collecting is fair and carries on | A daily run, a person and two agents at once made 112 downloads, none of them twice. With up to three tickers that always crash the collector, all the others still came in |
| 9 | An agent that has never seen Argus can use it | It answered 10 questions out of 10, checked against separate sums on the made-up prices |
| 10 | Hidden tickers stay hidden | 2,884 tries with every spelling the reviewer could think of. None got through |
| 11 | Fast enough | One ticker's prices take about 20 ms to read. The first slider after moving over takes 1.5 s, then they're about as quick as before |

**Then on Kyle's Mac,** on 29 December 2026, first with copies of his real data, then installed:

| Checked | Evidence |
|---|---|
| Tests pass | All 741 Python tests and the Swift tests. Five Python tests failed at first, because of the tests and not Argus ([CHECKS.md](CHECKS.md)) |
| His old data moves over whole | `argus data --check-move`: "Everything matches", in about 2.5 seconds. The old files were untouched |
| The answers haven't changed | All 20 saved tickers retested by 5.8 and 5.9 with no network: 3,055,776 values, 0 different. 115 comparisons and mixes, and 380 slider and monthly questions, gave the same answers. `tests.golden`: no differences |
| Damage never gives a wrong price without a word | 24 damaged copies, 120 reads: 111 right, 9 refused, none wrong. `argus data` alone doesn't notice damage. Reading the damaged part or backing up does |
| Backups | A damaged file was put back from its backup, and everything matched |
| It works with the real Yahoo | NVDA, 1155.KL, GLD, 7203.T and BTC-USD: 9 downloads, 0 failed. Stopped after the first and started again, none was fetched twice, and asking again fetched nothing. No impossible prices, and all five could then be tested with no network |
| An update adds little | NVDA added 1 row and 1155.KL 3, all new days. Yahoo had changed none of their old prices. That's two tickers, once, 3 and 7 days after their last download |
| The window works | Installed and driven on his real data, 418 and 851 wide: search, a first test of GLD in about 5 seconds, the strategies panel, a slider, comparing in ringgit, a mix both ways, closing the window straight after a drag, opening it again and removing GLD. No engine was left running, and every file from before was unchanged |

What this doesn't show:

- **The daily run on a real Mac,** or what the window looks like during the move. The move was started from the command line, just after the window opened.
- **A watchlist, the full chart and a stopped test** in the installed app.
- **The label under the pointer in a comparison, with a mix of four in a short window** (640 high). It's too tall for the chart there, so it still hangs below and covers the names while you point. It repeats them, and the texts no longer run together.
- **How often Yahoo changes old prices,** which decides how fast the file grows, and how it says "slow down". On 30 December 2026 all 200 tickers were collected into the real data at 2 seconds between downloads, stopped once on purpose and resumed: 17 minutes, 371 downloads started, none saved twice, and Yahoo never asked it to slow down. 199 came in and 189 can be tested. MSFT.SW was refused, and ten are under 5 years. No old row was lost or changed. The file went from 15 to 123 MB.
- **That Yahoo is right.** Argus keeps what Yahoo said, and says what looks odd.
- **That agents can't peek.** The hidden tickers are kept from the tools, not from an agent that opens the file itself.

Only Kyle can tick these, on his Mac:

- [ ] `scripts/test` passes, Swift included.
- [ ] On a copy of the real Argus folder, `argus data --check-move` says everything matches.
- [ ] Search, test, sliders, compare, mix and remove all work in the app.
- [ ] `argus data --collect` finishes after being stopped halfway.
- [ ] Collected again the next day, it adds under 20 rows a ticker on average. If it adds more, find out why before switching on the daily run.
- [ ] Seven daily runs in a row, and one backup restored into another folder and checked.
- [ ] A fresh agent answers ten questions on real prices.

## 5.8: comparing tickers

Evidence for the [handover](docs/superpowers/specs/2026-12-26-compare-handover.md), gathered on 26 December 2026 on copies of the data. The reviewers are role-played by fresh Sonnet agents, so they stand in for Kyle and don't replace him. What they wrote is in [docs/reviews/2026-12-compare](docs/reviews/2026-12-compare/README.md).

| Stage | Trader | Design | Beginner | The sums (a fresh Opus) | Second look |
|---|---|---|---|---|---|
| 1. Two to four | 1 blocks, 3 should fix, 1 idea | 1 blocks, 6 should fix, 3 ideas | 6 should fix, 4 ideas | 6 faults. 15,528 figures over 288 comparisons match | No blocks left. Later findings fixed too |
| 2. Five to eight | 4 should fix, 2 ideas | 4 should fix, 2 ideas, 1 for Kyle | 1 blocks, 4 should fix, 2 ideas | 6 faults, all in words and notes. 400 random rankings and 20,016 figures for six match exactly | No blocks left. Later findings fixed too |
| 3. Watchlists | 3 should fix, 3 ideas | 5 should fix, 2 ideas | 5 should fix, 3 ideas | Not needed | No blocks. Later findings fixed too |
| 4. Mixes | 4 should fix, 2 ideas | 4 should fix, 2 ideas | 6 should fix, 2 ideas | 6 faults, 4 ideas. 2,660,820 figures over 480 random mixes match | No blocks. One new should fix, since fixed |

| # | Done means | Evidence |
|---|---|---|
| 1 | Tests pass, no peeking | `scripts/test`: 16 Python files and 121 Swift tests. `argus check`: no peeking on 1155.KL, AAPL and BZ=F, and the planted cheat was caught |
| 2 | Nothing old moved | All 13 saved tickers tested by 5.7 and by the new code on the same prices, with no network: 130 parts compared, 0 different |
| 3 | Own currency matches each ticker's page | 488 figures over the same days match exactly, 0 differ. Where the days differ, the page says so and gives the ticker's own figure |
| 4 | A separate script agrees | [`rebuild.py`](docs/research/2026-12-26-compare/rebuild.py) imports nothing from Argus. NVDA, 1155.KL and U11.SI in ringgit, and a 60/40 mix both ways, are all within 0.0003 of a point. Reset each January: +315.08%, worst drop −33.51%. Left alone: +249.12%, −42.81% |
| 5 | A mix of one is that one | `test_all_of_one_ticker_is_that_ticker`, `test_two_copies_of_one_line_equal_it_before_costs` |
| 6 | The awkward cases are tested | `test_the_singapore_spike_is_left_out`, `test_a_real_devaluation_is_kept`, `test_pence_and_us_cents`, `test_holidays_are_carried_7_days_and_never_backwards`, `test_a_young_ticker_shortens_and_is_named`, `test_a_coin_beside_a_share`, `test_no_network_uses_the_saved_rates_and_says_their_date`, `test_no_network_and_none_saved` |
| 7 | Fast enough | Timed in the app, with four tickers: first answer 295 ms, a range 41 at most, a currency 48, a weight 46. Eight tickers: first answer 317 ms |
| 8 | Every view looked at | 215 pictures at 1900, 1280, 900, 566 and 418 wide, with 2, 3, 4, 6 and 8 tickers. Nothing cut off but one long fund name, which ends in "…", and no tags touching |
| 9 | Driven in the real window | Add, remove, change currency, save, reopen after quitting, drag weights, Escape, Back, Stop, and quit in the middle of a drag. No engine was left running |
| 10 | Nothing reads as advice | The beginner looked for it by name at every stage. "Today's weights" and the top of the ranking had read that way, and were changed. None left |
| 11 | Reviewed at every stage | The table above. No "blocks" is open |

What this doesn't show:

- **That past growth says anything about next year's.** You pick the tickers, the split and the strategy knowing how they turned out, and the app says so.
- **That Yahoo is right.** Impossible exchange rates are dropped, but the yen on 8 April and 8 October 2008 and the euro on 8 September 2008 look like small mistakes and are still in. A real shock of over 5% that fully reversed the next day would be dropped. Company figures are unchecked.
- **Tax, or the cost of changing money.** Neither is counted. A January reset uses that day's opening prices with its closing exchange rate, worth 0.11 of a point a year at most over three pairs.
- **Real use.** The reviewers read pictures and code, and only the main session drove the window, at 851 wide. 566 and 418 are narrower than the window goes.
- **VoiceOver heard, Reduce Motion seen, or the app run with the network off.** No network is tested in the engine only.
- **A real ticker priced in pence.** Pence are tested with made-up prices.

Only Kyle can tick these:

- [ ] Can you answer the three questions (which suits me, do they move together, how would a mix have done) in a minute?
- [ ] Is the four-ticker table too crowded?
- [ ] Do you trust the ringgit figures?

## 5.7: sliders, four more strategies, and colour

Evidence for the 5.7 half of the [design](docs/superpowers/specs/2026-12-26-sliders-and-options-design.md), gathered on 26 December 2026.

| Done means | Evidence |
|---|---|
| Old results don't move | All 13 saved tickers retested on a copy: the five older strategies match exactly on every one |
| The new strategies can't see the future | `argus check` on AAPL, 1155.KL, ^GSPC and BZ=F: no peeking found, and the planted cheat was caught |
| A slider answers at once | Timed inside the app on ^GSPC, the longest history: 19 to 31 ms a drag. The first drag, which starts the engine, took up to 0.28 s |
| Your setting is the same sum as the tests use | Monthly trend through `argus try` matched its saved line on all 13 tickers (the reviewer's check) |
| The window works | Driven on a copy of the data at 851 wide, on ^GSPC, NVDA and MP: dragging both of Breakout's sliders, one pushing the other, putting them back, the monthly plan and its years, clicking a line on the chart, Escape. The engine was frozen and killed mid-drag: the old answer cleared, it said so, and the next drag restarted it. Quitting leaves no engine behind |
| Looked at in every size | Apple, 1155.KL, ^GSPC, Brent and SPY drawn at 1900, 1280, 900, 851, 566 and 418 wide. Not every picture was opened |
| Tags never overlap | `tagsNeverTouchAndStayInside`, on 200 made-up sets |
| Tests pass | `scripts/test`: 12 Python files and 78 Swift tests |
| Someone else checked | A fresh Opus agent found seven faults and no look-ahead or money errors. All seven are fixed ([CHECKS.md](CHECKS.md)) |

What this doesn't show:

- **That any strategy will make money.** 7 of 117 results beat 99% of random timings, where luck alone would give about 1. Strategies and tickers that move together win together.
- **That a setting you pick will last.** You choose it knowing how things turned out, and the app says so.
- **The tags in a real window.** They need a chart 600 wide, and were only seen in pictures. Clicking a tag wasn't tried; clicking a line was.
- **VoiceOver, Reduce Motion, and clicking a source link.**
- **Two sources for the older rules** were read for 5.6 and not opened again.

Only Kyle can tick these:

- [ ] Drag a slider slowly, then fast. Does it feel live?
- [ ] Is it colourful enough now, or too much?
- [ ] In a wide window, are the names at the ends of the lines easy to match?
- [ ] After reading a new strategy's cards once, can you say what it does?

## 5.6, second layout: one page with a strategies panel

Evidence for the [design](docs/superpowers/specs/2026-12-26-strategies-panel-design.md), gathered on 26 December 2026. It replaces the tabs and sliding list proved in the next section. What that section says about the explanations, keywords and sources still holds.

| Done means | Evidence |
|---|---|
| This year's profit and drop are right | A separate Python calculation and the app agree on all 42 figures, over the seven saved tickers the app can open |
| The search does what the design's table says | `FilterTests.swift`: names, sums either way round, ranges, drops, just holding, both together, half-typed and nonsense |
| Looked at in every size | Apple at 1900, 1280, 900, 851, 566 and 418 wide, listing and explaining one. Also searching, half a search, no match, one strategy, none, and the full chart. SPY and Bitcoin at some sizes, not all |
| The window works | Driven on a copy of the data, on NVDA at 851 wide: the pill, a search, a row, going back with the search kept, a card the search hides, Full chart, and Escape closing the strategy, the panel, the full chart and the page in that order. The chart went back to 5Y |
| Earlier tests pass and the engine is untouched | `scripts/test`: 11 Python files and 72 Swift tests. No Python file differs from `main` |

What this doesn't show:

- **How the motion feels.** Choosing, going back and the lines drawing were caught partway in the real window, but only in stills. In a narrow window the page moves at once, and only the panel slides.
- **The panel over the page, in a real window.** That happens under about 800 wide, and was only seen in pictures. Clicking beside it to close it wasn't tried.
- **Anyone else's check.** The first layout was reviewed by a second agent. This one wasn't.
- **A source link clicked in the app, VoiceOver and Reduce Motion.**

Only Kyle can tick these:

- [ ] Open Strategies and choose one. Is the motion smooth, and no longer flat?
- [ ] Type `>5`, then `5<`. Do you get what you meant?
- [ ] Choose a strategy, then click a source. Does your browser open the paper?
- [ ] Can you say what Breakout does, and when it struggles, after reading its cards once?

## 5.6, first layout: the Strategies page matches (replaced)

Evidence for the [design](docs/superpowers/specs/2026-12-26-strategies-page-design.md), gathered on 26 December 2026.

| Done means | Evidence |
|---|---|
| The chart's frame is identical on both tabs | Measured in pixels on Apple's pictures at 1280 by 860, 900 by 640, 566 and 418 wide: same edges on both tabs, also with one strategy chosen. The scale's numbers can differ, because the strategies' lines need room |
| Every keyword has a meaning and a link, every strategy two sources, and the text stays short | `GuideTests.swift`. The busiest card on 13 tickers comes to 60 words, counted by a script and then trimmed. No test counts a finished card |
| Every link is the right page | All 14 opened in the built-in browser. One, the Sullivan PDF, drew blank there, but its text was read from the same address |
| Pictures of a share, a fund and a coin at all three sizes | Apple, SPY and Bitcoin, with nothing chosen, one chosen and the list open. Bitcoin was tested afresh into a copy of the data |
| The window works | Driven on a copy of the data, on NVDA at 851 wide: the button, choosing, clicking outside, two keywords, and Escape closing the list, the full chart, the strategy and the page in that order. In a short window the list scrolls to its last row. Test again kept the chosen strategy. After the review: choosing the chosen one again in the list, choosing one whose line was hidden, and the list's own Close button |
| Checked by someone else | An Opus agent that hadn't built it reviewed the whole branch and found ten faults. All ten were confirmed in the code and fixed. It didn't look at the fixes |
| Earlier tests pass and the engine is untouched | `scripts/test`: 11 Python files and the Swift tests. No Python file differs from `main` |

What this doesn't show:

- **A source link clicked in the app.** Its address was opened in a browser, but the click itself is left to Kyle.
- **Stopping a retest that was started with the list open, and Tab with the list open.** Both were fixed in the code only.
- **How the slide feels.** It was seen in still pictures, some of them caught halfway.
- **VoiceOver and Reduce Motion were never switched on.**
- **Whether the explanations are right for you.** The sources were read, but no beginner was asked.

## 5.5: a roomier ticker page

Evidence for the [design](docs/superpowers/specs/2026-12-25-roomier-design.md), gathered on 25 December 2026 on seven freshly tested tickers: AAPL, RIVN, 1155.KL, SPY, BTC-USD, EURUSD=X and GC=F.

| Done means | Evidence |
|---|---|
| The chart is at most a third of the window | `theChartIsAThirdOfTheWindowAtMost`. On Apple at 1280 by 860 it went from about 55% to 31% |
| Cards stand further apart than what's in them | `roomierOutsideThanIn`, `twoColumnsFit` |
| Every kind of screen looked at | 162 pictures taken at 900 by 640, 1280 by 860 and 851 wide. Every kind of screen was looked at, and each of the seven tickers, but not all 162. Twelve kinds were only looked at after this page first said so, on Apple, in a later set from the final build |
| The window works | Driven at 851 by 1067, on Rivian: opening by click, scrolling, Full chart on both tabs, choosing a strategy, and Escape stepping back through chart, strategy and page |
| Earlier tests pass and the engine is untouched | `scripts/test`: 11 Python files and 57 Swift tests. No Python file differs from `main` |
| The price label keeps off the lines | `theLabelKeepsOffTheLines`, and pictures of Apple with the pointer set at three places on four screens. Four were looked at in the final build, one for each screen. Not driven with a real mouse |
| The label seen at the far left was the mouse | A scratch copy put its window under the real pointer, nine times. A label came only where the pointer was, and never with it on Full chart |
| A narrow window works | `aNarrowWindowGetsOneColumn`, and four pictures of Rivian at 566 wide. The fault was seen in the installed 5.5. The fix is seen in pictures only: the installed app was checked at 851 wide, and couldn't be made narrower by remote control |

What this doesn't show:

- **How it feels to scroll.** It was scrolled by a tool and seen in still pictures.
- **VoiceOver and Reduce Motion were never switched on.** Whether VoiceOver reads the two columns left to right isn't known.
- **No agent or person reviewed it afresh.**
- **On the full chart with every strategy shown, the price label still hides a little of the lines.** It takes the corner that hides least.

Only Kyle can tick these:

- [x] Open a share you know. Does it feel roomy, or now too loose? Kyle, 26 December: "love it"
- [ ] Is the short chart enough, or do you keep pressing Full chart?

## 5.4: symbols, pictures and polish

Evidence for the [design](docs/superpowers/specs/2026-12-25-redesign-design.md), gathered on 25 December 2026 on nine freshly tested tickers: AAPL, RIVN, 1155.KL, TSM, GLD, SPY, BTC-USD, ^GSPC and EURUSD=X.

| Done means | Evidence |
|---|---|
| At most half of 5.3's words on a freshly opened share | 231 words down to 88, counting picture labels. `halfTheWords` |
| Pictures hold at their extremes | `everyPictureStaysInItsBox`, `whatIsntKnownIsAGapNotZero`, `lossesHangBelow`, `aFallIsTheRealPrices` |
| Every screen looked at | 144 pictures taken. Every kind of screen was looked at, and every kind of ticker, but not all 144 |
| 5.3's tests pass and the engine is untouched | `scripts/test`: 11 Python files and 53 Swift tests. No Python file differs from `main` |
| A beginner reads the pictures correctly | One agent played one. It misread the strategy bars, the tiles and the trend dots, and those were changed. **It wasn't asked again afterwards** |
| Keyboard and VoiceOver reach what they did | Driven: typing, Return, Escape from a result and from a test, both tabs, a **?**, a strategy, a date range, and NVDA tested from start to finish. VoiceOver labels were only read in the code |

What this doesn't show:

- **The longer holding times miss the half.** An ordinary share goes from 181 to 102 words, one that loses money from 182 to 127, and a fund from 72 to 55.
- **VoiceOver and Reduce Motion were never switched on.**
- **The two search menus, Tab, and dragging the window by its top weren't tried.** Background control can't open menus.
- **How smooth it feels.** That was only seen in still pictures.

Only Kyle can tick these:

- [ ] Does it feel like Asteria's sibling?
- [ ] Open both search menus, and drag the window by its top edge.
- [ ] Open a share. Can you say what could go wrong without pressing a **?**

## 5.3: the stock, in plain questions

Evidence for the [design](docs/superpowers/specs/2026-12-25-sidebar-design.md)'s 5.3 half, gathered on 25 December 2026 on 13 live tickers: AAPL, NVDA, TSM, RIVN, 1155.KL, U11.SI, SHEL.L, SPY, GLD, BTC-USD, GC=F, EURUSD=X and ^GSPC.

| Done means | Evidence |
|---|---|
| The numbers are right | An agent wrote its own calculation before opening the code. Every "lately" and date-range figure matched on all 13, the largest gap being rounding. After the fixes it was run again, and "a bad month" was recalculated separately |
| Company figures are Yahoo's | Compared with raw Yahoo answers for nine tickers |
| Missing figures never stop a test | `test_a_failure_uses_the_saved_copy`, `test_a_failure_with_nothing_saved`, `test_a_fetch_that_hangs` |
| The strategies' results didn't change | 72 parts of the results on nine tickers compared with 5.2. The only difference is a proper minus sign in one note |
| It reads well at every size | 191 pictures taken, and a share, a loss-maker, a bank, a fund, a currency and a future looked at, at 900 by 640 and 1280 by 860 |
| The window works | Driven: opening by click and by typing, both tabs, hiding, choosing a hidden strategy, Escape twice, typing straight after going back, an outdated result testing itself again, and the holding time surviving a restart |
| A beginner can learn from it, and a trader isn't missing much | Four agents, then two more on the fixed version. What they found is in [CHECKS.md](CHECKS.md) |
| Tests pass | `scripts/test`: 11 Python files and 39 Swift tests |

What this doesn't show:

- **The readers were agents playing people.** No real beginner or trader has used it.
- **Yahoo's company figures weren't checked against any company's own report.**
- **Running several tests at once in a new folder failed twice** with "Couldn't reach Yahoo", and worked when retried. The cause isn't known. The app only runs one at a time.
- **VoiceOver was never switched on,** and Expand was only looked at in pictures.

Only Kyle can tick these:

- [ ] Open a share you know. Is anything it says wrong?
- [ ] Show it to the traders who asked. Could they decide whether to look further?

## 5.2: a dry opening

Evidence for each "Done means" item in the [design](docs/superpowers/specs/2026-12-25-dry-opening-design.md), gathered on 25 December 2026. "Driven" means the same as under 5.1, on a copy of the saved results.

| Done means | Evidence |
|---|---|
| Opens on a joke, one large bar and recent tickers | Driven and looked at, at 900 by 640 and 1280 by 860 |
| Jokes fit, and none repeats until all are shown | The longest greeting was looked at in the smallest window: two lines. `everyJokeIsFilledInAndFits`, `noJokeComesTwiceUntilAllHaveBeenTold`. All 136 were read through |
| Searching, menus, keys, removing and Stop still work | Driven: a recent ticker, See all, remove, typing, both arrow keys, the arrow button, Return and Escape. Testing GLD took 2.3 s and showed two jokes |
| Tests pass, results untouched | `scripts/test`: 9 Python files and the Swift tests. No engine file changed |

What this doesn't show:

- **The two menus weren't clicked.** Choosing NYSE was done in code, and the list was looked at.
- **The history in the jokes is from memory.** Nothing was looked up.
- **VoiceOver was never switched on.**

Only Kyle can tick this:

- [ ] Open it a few times. Is it funny?

## 5.1: search, and the price in the middle

Evidence for each "Done means" item in the [window design](docs/superpowers/specs/2026-12-23-search-and-price-design.md), gathered on 23 December 2026. `scripts/test` passes: 9 Python files and the Swift tests.

"Driven" means a copy of the app that sends real key presses and clicks to its own window, with the real engine and live Yahoo prices.

| Done means | Evidence |
|---|---|
| Opens on search, menus where Kyle asked | Driven and looked at: exchange on the left, search in the middle, type on the right |
| Search finds every kind, on several exchanges | Live: Maybank, gold, oil, Apple, the KLCI and VFIAX by name; "energy" on Bursa gives 12. All 46 exchange and type pairs were run without errors, and the empty ones have since been fixed |
| The three chart states work | Driven on Maybank: all five, a click for one, another click for all five. Hidden: looked at in pictures for 11 tickers |
| The strategies' numbers are the same as in 5.0 | 55 of 55 results and all 11 holding results identical. Run twice: identical again |
| Searching feels instant, a test takes seconds | Measured on Kyle's Mac by an agent, with others running. Last key to answer: 0.44 s. A new test: about 5 s. Opening a saved one: under 0.1 s, and 0.13 s for the S&P 500's 99 years. The first word searched within an exchange takes 1 to 2 s, then it's remembered |
| Checked by subagents | Three: speed, ease of use, bugs. With what driving the window turned up, 15 faults are logged in [CHECKS.md](CHECKS.md). Declined: asking before a remove, since testing again takes seconds |

What this doesn't show:

- **Nobody but a script has used the window.** Pointing at the big chart was only checked with pictures and by setting the position in code.
- **VoiceOver was never switched on.** Labels were written and read in the code.
- **Tested tickers aren't updated by themselves.** "Test again" appears when a result is from an earlier day.
- **Some names are cut short,** because that's how Yahoo's search sends them.

Only Kyle can tick these:

- [ ] Search, click, and read a result. Is it what you were looking for?
- [ ] Move the mouse over the big chart: the date and values should follow it.
- [ ] Press Stop halfway through a test.

## 5.0: the engine

Evidence for each "Done means" item in the [design](docs/superpowers/specs/2026-12-23-walk-forward-design.md), gathered on 23 December 2026. Tests run with `scripts/test`: 8 Python files and the Swift tests, all passing.

| Done means | Evidence |
|---|---|
| Same prices, same results | 11 real tickers run twice in separate folders: every file identical. `test_same_prices_same_file` |
| No strategy sees the future, and a planted cheat is caught | `argus check` on SPY, 1155.KL, BTC-USD, CL=F, EURUSD=X and M&M.NS: "No peeking found in the last two years… and the planted cheat was caught." |
| Every kind of ticker runs | Live from Yahoo: SPY and GLD (funds), NVDA (share), 1155.KL and M&M.NS (foreign shares), VFIAX (mutual fund), BTC-USD (crypto), GC=F and CL=F (futures), EURUSD=X (currency), ^GSPC (index) |
| Too little history, a wrong ticker and no network each give one plain sentence | Live: "ARM needs 5 years of daily prices, and has 3.2." and "Yahoo has no daily prices for NOTATICKER…". No network is tested with a made-up failure: `test_no_network_and_no_copy`, `test_no_network_uses_the_saved_copy` |
| A strategy is one new file | `test_new_writes_one_file_that_works_at_once` |
| The numbers match a separate rebuild | An agent rebuilt the engine from the design alone, without reading the code. Five strategies and holding on 11 tickers: money within 0.00001%, scores to 14 decimals, same settings, trades and verdicts. The two differences it found: 12 fake prices in M&M.NS (since removed; the engine now gets its corrected figures), and a trade on the very last day, which is left out on purpose because nothing after it can be scored. The verdict rule changed afterwards, which moved one verdict and no numbers |
| The app was looked at | Pictures of the app's own window with real results for all 11 tickers, plus UVXY: wide, narrow, empty, running and an error |

Also done:

- A second agent tried to break it and reported 20 faults. The real ones are fixed, each with a test in `tests/test_outside.py` unless [CHECKS.md](CHECKS.md) says otherwise.
- The app's own code was run against the real engine without its window: test GLD, a wrong ticker, stop SPY halfway, remove GLD. All did what they should, and Stop left nothing running.

### What this doesn't show

- **That any strategy will make money.** 8 of 55 results beat 95% of random timings. Luck alone would give about 3, and SPY, VFIAX and ^GSPC are nearly the same thing.
- **That Yahoo's prices are right.** Nothing was compared with a second source.
- **That every cheat is caught.** The check misses a strategy that reads the price files itself, or one that bets on something that didn't happen in the last two years.
- **A perfectly fair start.** In the first five quarters or so, slow settings such as 252 days have too little history and are picked less often than they should be. On short histories the luck score is also slightly generous: on made-up prices with nothing to find, steady risk passed 8% of the time, not 5%.
