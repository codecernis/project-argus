# Argus 5.8: compare tickers. Handover

Written 26 December 2026 from an interview with Kyle, for a fresh session to build from alone while he's out. **Kyle said yes on 26 December ("do as you will"), and asked for a team of Sonnets and steady reviews. There are no more checkpoints.** He's out and can't answer questions or permission prompts.

**Decided** means Kyle chose it. **Call** means Claude did, and he can overrule it. Copy the calls into `DECISIONS.md`.

## Goal

Put two to eight tickers side by side and answer three questions: which stock suits me, do they move together, and which strategy works on more than one. Then save the set, and see what a mix of them would have done.

It succeeds if Kyle can open NVDA, add Maybank and SPY, and answer all three in a minute, in ringgit or dollars.

It fails, even if it works, if it reads as advice, if a number in it disagrees with the ticker's own page for no stated reason, or if a currency effect passes for a stock's own growth.

## Start here

- Work in `~/developer/project/argus-brainstorm` on `feat/compare`, cut from `main` at `f11b360`. Kyle's installed 5.7 runs its engine from `~/developer/project/argus`, so **don't edit that folder before the final merge.**
- Read `docs/STATUS.md`, `DECISIONS.md`, `CHECKS.md`, and Kyle's `~/.claude/CLAUDE.md` (Hand-offs).
- `scripts/test` passed on 26 December: 12 Python files and the Swift tests, in about 7 seconds.
- **Use a copy of the data:** `cp -R ~/Library/Application\ Support/Argus <scratch>` and set `ARGUS_HOME` to it. Never test against the real folder.
- This takes the number 5.8. The options work planned as 5.8 becomes 5.9.

## A session with it

Written by Claude, as the walk-through to build and review against. Kyle has NVDA open and wonders about Maybank instead. He presses **Compare** and adds 1155.KL, then SPY. Maybank was tested by an older Argus, so it's tested again while he watches. The chart shows all three from 100, in ringgit. He reads that NVDA grew most and fell furthest, and sees how much of its growth was the dollar. "Do they move together?" tells him NVDA and SPY often do, so owning both spreads less than it seems. He opens **Strategies** and sees which rules beat just holding on more than one. He opens **Mix**, drags NVDA down, and watches the worst drop shrink along with the growth. He saves it as "Maybe". Next week it's a tile on the opening page.

"Suits me" means he can say, in his own words, how much each one grew, how far it fell, and which fall he could live with. Argus never answers it for him.

## Decided

| Topic | Kyle's choice |
|---|---|
| Team | Built by Sonnet subagents, with the main session planning, checking and merging |
| Reviews | After every stage: trader experience, user design and experience, and beginner accessibility |
| Purpose | All three questions, not one |
| In this version | Comparison, watchlists and mixes. Not options |
| Currency | Prices as `Base \| Comparison`. The comparison currency can be changed, at the latest rate |
| Growth | Both shown: in the ticker's own currency, and in the comparison currency |
| Size | Up to 4 in full, up to 6 for scanning, up to 8 as a ranking of which ticker the strategies do best on |
| Winners | The best figure in each row is marked. No total, score or overall winner |
| Mix | One strategy for the whole mix, with a switch between resetting the weights each year and never touching them |
| Layout | A page with a side panel, like today's Strategies panel |
| Starting one | From a ticker's page, and from saved watchlists on the opening page |
| If time runs out | Ship the stages that are proven, in the order below |
| Finish line | Merge into `main` and install. **Don't push** |

## Not in it

Options figures. Any score, "buy", or overall winner. An AI advisor: "advisor" in Kyle's answer is read as the full view, not a model giving opinions. A different strategy for each ticker in a mix. Finding the best weights. Alerts. Sliders on the compare page. Prices within the day. New ideas go in `IDEAS.md`.

## What he sees

### Two to four: the full view

```
<  Compare   NVDA x   1155.KL x   SPY x   + Add      [Save] [Strategies] [Mix]
   Compare in  MYR v     1 USD = 4.1671 MYR, 24 Dec 2026
+--------------------------------------------------------------+
| YTD  1Y  5Y  Max            all start at 100, in MYR         |
|   one line per ticker, with a name tag at its end            |
+--------------------------------------------------------------+
Which one suits you?       NVDA                  1155.KL     SPY
  Price                    $141.83 | RM591.02    RM..        $.. | RM..
  Growth, own currency     ..                    ..          ..
  Growth, in MYR           ..                    same        ..
  Worst drop               ..                    ..          ..
Do they move together?
  NVDA and SPY             often        0.68
  NVDA and 1155.KL         hardly       0.12
```

NVDA's price and the rate are real. The correlations are made up, to show the layout.

- **Rows:** price, growth in both currencies, worst drop, yearly swing, a bad month, price against profit, dividend, debt, and size. Reuse the words, rounding and **?** texts of the ticker page. A figure a ticker doesn't have says so, and is never 0.
- **Marked best:** growth (highest, one mark in each currency's row), worst drop, swing and bad month (mildest). Bold, with no colour or medal. Ties at the shown rounding mark nobody. Price against profit, dividend, debt and size are never marked, because lower or higher isn't always better.
- **Strategies pill:** a grid of nine strategies and just holding, against the tickers, for the chosen range. Each cell shows its growth, with a quiet sign where it beat just holding on that ticker. Above it, one plain sentence such as "Momentum beat just holding on 2 of 3." Choosing a strategy explains it with the existing guide text.
- **Mix pill:** see stage 4.
- Clicking a ticker's name opens its own page. Back returns to the comparison.

### Five or six: a quick scan

The chart, and a table of price, growth in both currencies, and worst drop. No explanations, pairs or panels.

### Seven or eight: a ranking

A list, best first, of which ticker the strategies did best on. The figure is **yearly growth above just holding**, over the days all of them share, in each ticker's own currency. A menu picks one strategy, or "Typical of the nine", which is the median and the starting choice. Each row shows that figure, just holding's own growth, and how many of the nine beat 99% of random timings.

Above it, always in sight: "Eight tickers and nine strategies is 72 tries, so luck alone would give about 0.7 wins." Work the numbers out from the real counts.

**Call:** the view follows the number of tickers. Adding a fifth changes it, with a line saying what went and how to get it back. A ninth is refused in plain words.

## How it's built

**Call:** all comparison sums go in the Python engine, and the app only draws them. Turned down: sums in Swift, which would put the money maths in two places, and saved comparison files, which would go stale. Watchlists save only what was chosen, never results.

- **Engine:** `src/argus/rates.py` (exchange rates) and `src/argus/compare.py` (the sums), with `argus compare` answering one JSON line per question, in the pattern of `attempt.serve` and `talk.newest`. Every answer carries its question's id, and `trouble` in plain words.
- **App:** new files for the compare page, its panel and its state. Add a page to `Page` in `Model.swift` and use the existing `Talker`. Don't grow `Model` with everything: give comparing its own observable object. Reuse `LineChart`, `Choices`, `Pill`, `Explains`, `Space`, `panelWidth`, `panelBeside` and `Motion`.
- It builds with the Command Line Tools only. `@State` isn't available: use `Box`, as `Views.swift` does.
- No new packages. `yfinance`, `pandas` and `numpy` are already pinned.

### Rules for the sums

1. **Same facts as the ticker page.** Growth and falls use `price.close`, which includes dividends. The price shown is the last real close, which is what `priceText` shows today. Strategies and "just holding" beside them use the saved `balance`, which goes from open to open. Keep the two kinds apart, and keep the **?** that explains the gap.
2. **Shared days.** Every range starts at the later of its usual start and the first day that every ticker, and every rate needed, has a price. If that shortens it, name what did it: "Starts June 2020, when MP does." End on the earliest of their last days. Markets have different holidays, so carry a price forward for up to 7 days, and never backwards.
3. **Growth in the comparison currency** is own growth times the change in the rate, using each day's own rate. Today's rate is only for converting today's price.
4. **Moving together** is the correlation of weekly growth in the comparison currency. Weekly, because New York and Kuala Lumpur close at different hours. Under 52 shared weeks, say there isn't enough. Words: below 0.3 "hardly", 0.3 to 0.6 "somewhat", 0.6 to 0.85 "often", above that "nearly the same bet". Below -0.3, "often opposite". Behind the **?**: things that rarely move together can still fall together in a crash.
5. **Stale or old results.** The app refuses results that aren't `format` 4. On 26 December only MU of Kyle's 13 was format 4, so his first comparison will nearly always hit this. Compare tests them again, one at a time, showing progress and a Stop button. One that fails is dropped with its reason, and the rest carry on. Don't raise `FORMAT` unless a saved result really has to change, because that retests everything.

### Exchange rates, as checked on 26 December

| Pair on Yahoo | Days | From | Biggest one-day move |
|---|---|---|---|
| `MYR=X` (ringgit per dollar) | 6,005 | 1 Dec 2003 | 5.3% |
| `SGDMYR=X` | 5,978 | 1 Dec 2003 | **327.6%, on 2 Aug 2017: wrong** |
| `EURMYR=X` | 5,974 | 1 Dec 2003 | 5.6%, with a gap of 26 days |
| `JPY=X` | 7,819 | 30 Oct 1996 | 17.7%, on 8 Dec 2008 |

- **Go through US dollars, never a direct pair.** Ringgit per Singapore dollar is `MYR=X` divided by `SGD=X`.
- **Drop bad days:** a move over 10% that mostly reverses within 5 days is a mistake. Leave it out and carry the day before forward. Keep a big move that stays. Test with a made-up spike and a made-up real devaluation.
- **Ringgit comparisons can't start before December 2003.** Say so when it shortens a chart.
- **Units:** `USX` is US cents, `GBp` is pence and `ZAc` is South African cents. `Money.swift` knows these three. Israel's `ILA` is hundredths too, and isn't there yet. Convert before anything else. CNY needs a sign there as well.
- Keep rates in `rates/` in Argus's folder, not in `tickers/`, so they never show up as tested. Fetch when over 12 hours old. Offline, use the saved ones and give their date. With none saved, show own currency only and say why.
- **Call:** starts in MYR, and remembers the last choice. The menu has MYR, USD, SGD, EUR, GBP, JPY, AUD, HKD and CNY.
- When a ticker's own currency is the comparison currency, show the price once, and "same" for the second growth.

## Stages

Each stage ends with its tests passing, pictures looked at, a commit, and its `PROOF.md` rows. **Don't start the next until the last is proven.**

1. **Comparison, two to four.** Rates, sums, page, chart, table, pairs, the strategy grid, and the Compare pill on the ticker page. The biggest stage.
2. **Scan and ranking.** Five to eight.
3. **Watchlists.** Save names a set and keeps its tickers and comparison currency. Tiles go on the opening page under the recent tickers, showing the name and tickers, and there's rename and delete. They live in `watchlists.json` in Argus's folder, written with `write_json`. A damaged file is set aside, not overwritten, and says so. Deleting asks first.
4. **Mixes.** For two to four tickers, in the side panel:
   - A slider per ticker, in steps of 5%, always adding up to 100. Moving one shares the difference among the others in proportion. Starts equal.
   - One strategy for all, starting on just holding.
   - A switch: "Reset every January" or "Leave it alone". Starts on reset. Resetting happens on the first shared day of the year, and takes each ticker's usual trading cost off the amount moved. Build it from the saved `balance` lists, which already include each strategy's own costs, and add no cost for buying at the start.
   - Strategy lines start two years after prices do, so a mix can start later than the chart. Say so when it does.
   - Shows growth a year, worst drop, and today's weights if left alone, against each ticker held by itself, all from `balance` over the same days. The mix joins the chart as its own line.
   - Every mix is worked out in the comparison currency, and says so. Money a strategy keeps in cash stays in the ticker's own currency and earns nothing. Say that behind the **?**.
   - Always in sight: "You picked these knowing how they turned out."
   - A watchlist also keeps its mix.

## How to work

- Follow Hand-offs in Kyle's `CLAUDE.md`: `writing-plans` without its review, `test-driven-development`, then build. Settle the JSON between engine and app first, and commit an example file both sides test against.
- **Sonnet subagents build.** The main session plans, writes the engine-to-app example, re-runs every check itself, and merges. Pass `model: sonnet` each time. Small joins and fixes the main session can do itself.
- Run them side by side only on separate files, each in its own worktree cut from `feat/compare`. Stage 1 splits into the engine and the app. Later stages split the same way if both halves are sizeable. More builders than that would share files.
- Give each one its files, its check, and the decisions it can't change. Send failed work back once, then fix it yourself.
- **Downloads covered by Kyle's yes:** daily prices, company figures and exchange rates from Yahoo, through Argus's own code. Nothing else.
- **Nobody can answer a prompt.** Stay with what the session is already allowed to do: this repo, scratch copies, Argus's own Yahoo downloads, tests and builds. If something is blocked, don't look for a way round it. Write it down, and carry on with what doesn't need it. Kyle's "do as you will" doesn't cover pushing, new packages, other downloads, or changing settings.
- **Save as you go.** Commit after every finished piece and keep `docs/STATUS.md` current, so a flat battery or a stopped session loses little.
- Decide and log. If one item stays stuck after three different attempts, write down what was tried and move to what doesn't depend on it.

## Reviews, after every stage

Three fresh Sonnet subagents, side by side, none of whom built the stage. They only read and report. Each gets the walk-through above, this stage's pictures from `--shots`, a copy of the data, and the same brief every time, so rounds can be compared. Save the three briefs in `docs/reviews/2026-12-compare/` before stage 1 is reviewed, and each round's findings beside them.

| Reviewer | Plays | Tries to | Must answer |
|---|---|---|---|
| **Trader experience** | Someone who trades weekly and distrusts backtests | Choose between NVDA, MU and SPY, then between NVDA and 1155.KL | Which figure would I check elsewhere, and does it match? What's missing that I'd leave the app for? Does anything flatter a strategy or hide a cost, a currency or a short history? |
| **User design and experience** | A Mac app designer who knows Argus 5.7 | Every path: add, remove, change currency, strategies, mix, save, reopen, go back, at every window size | Is the next step obvious? Does it look and move like the rest of Argus? What's crowded, cut off, inconsistent, or a dead end? What happens when empty, loading, failed or offline? |
| **Beginner accessibility** | Someone who has never bought a share | Say in their own words what each part of the page means, using only what's on it | Which words did I not know, and did the **?** help? What did I read wrongly? Did anything sound like "buy this"? Also: VoiceOver labels, keyboard only, contrast, colour-blind safe lines, Reduce Motion, small text |

- Each finding has where it is, what happened, why it matters to that person, and a grade: **blocks** (misleads, or stops the task), **should fix**, or **idea**.
- **A stage isn't proven while a "blocks" stands.** Fix those and the "should fix" ones, then have the reviewer who found them look again. At most two rounds a stage. What's left goes in `docs/STATUS.md`, and a "blocks" that survives means the stage isn't merged.
- Ideas go in `IDEAS.md`. A finding that goes against something Kyle decided is logged for him, not acted on.
- When two reviewers disagree, being understood correctly beats being complete, and detail goes behind a **?**. Log it.
- Every fault fixed gets a row in `CHECKS.md` with its check. `PROOF.md` gets each round's counts.
- They're role-played, not real people. `PROOF.md` says so.

**The sums get their own check,** because none of those three would catch a wrong one: after stages 1, 2 and 4, a fresh Opus subagent looks for errors in the money, dates and rates, and for look-ahead. This is Claude's call.

## Done means

Put evidence for each in `PROOF.md`, by stage, with what it doesn't show.

| # | Check |
|---|---|
| 1 | `scripts/test` passes, and `argus check` finds no peeking |
| 2 | Nothing old moved: on a copy, test all 13 saved tickers with 5.7 and with the new code on the same saved prices, and every strategy result matches |
| 3 | In own currency, with no shortened range, each ticker's growth and drop match its own page exactly |
| 4 | A separate script that imports nothing from `src/argus` rebuilds NVDA, 1155.KL and U11.SI in MYR, and a 60/40 mix both ways, to within 0.1 of a percentage point |
| 5 | A mix of 100% one ticker equals that ticker. Two copies of the same line, at any weights, equal it before costs |
| 6 | Tests cover the Singapore spike, a real devaluation, cents and pence, different holidays, a young ticker (MP), a coin beside a share, and no network |
| 7 | With four saved tickers and saved rates, the first answer takes under 2 seconds, and a new currency, range or weight under 0.3. Measured in the app |
| 8 | `--shots` draws every new view at 1900, 1280, 900, 566 and 418 wide, with 2, 4, 6 and 8 tickers. Look at each one: nothing cut off, no tags touching |
| 9 | Driven in the real window on a copy of the data: add, remove, change currency, save, reopen, drag weights, Escape, Back, Stop, and quit with no engine left running |
| 10 | No new wording reads as advice. The beginner reviewer checks for it by name |
| 11 | All three reviews ran on every stage merged, their findings are saved, and no "blocks" is open |

Leave for Kyle, unticked: can you answer the three questions in a minute? Is the four-ticker table too crowded? Do you trust the ringgit figures?

## Finishing

1. Set the version to 5.8.0. Update `README.md`, `docs/STATUS.md`, `DECISIONS.md`, `CHECKS.md`, `PROOF.md` and `IDEAS.md`.
2. If all four stages are proven, merge `feat/compare` into `main` in `~/developer/project/argus`. If not, merge only up to the last proven stage's commit, and keep the rest on the branch. **If stage 1 isn't proven, merge nothing.** Check `main` hasn't moved and has no uncommitted work first. If it has either, stop there and tell Kyle.
3. Run `scripts/test` again on `main`, then `scripts/build-app --install` from `~/developer/project/argus`. If Argus is open, the script refuses. **Don't quit it for him:** leave it merged, and give him the command.
4. **Don't push.** The repo is public, and Kyle chose to look first.
5. Add a short entry to today's daily note through `VaultWriter`, then run `kyle-cli vault snapshot`.
6. End with one short message: what shipped, which stages didn't, the calls made, and what to try first.
