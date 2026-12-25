# Argus 5.7 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Sliders on every strategy that has settings, four more strategies, a stricter luck bar, a monthly plan, and colour with pills.

**Architecture:** Python does every sum. A second long-lived process, `argus try`, answers slider moves from saved prices. The app picks, rounds, words and draws.

**Tech Stack:** Python 3.14, numpy, pandas; SwiftUI with the Command Line Tools only.

**Spec:** [design](../specs/2026-12-26-sliders-and-options-design.md), 5.7 half, and the parts of the [earlier one](../specs/2026-12-25-sidebar-design.md) it points to (One strategy, Sliders, New strategies, `argus try`).

Kyle's answer to the design was "I plan and build", so there's no stop for this plan. Built in one session, because the tasks share types; then one fresh reviewer.

## Global Constraints

- No score, no "buy", no advice. No green or red on a stock's own facts. Every pill has words.
- "Yours" never gets a rank, a verdict or a luck score.
- The five older strategies' returns don't change.
- `argus try` never downloads and never writes.
- No new packages. No `@State` (its macro needs Xcode): use `Box`.

## Review Focus

- A slider moved fast, or a strategy closed mid-answer: an old answer never shows as the new one.
- Prices saved since the result was made: say "test again", don't draw a line that doesn't line up.
- A strategy Kyle wrote himself, with no sliders, guide or kind: everything still works.
- Results saved by 5.6 (format 3): listed, and tested again on opening; the tally's words match the bar it was counted with.
- Under five years of test, or under a year of months: the row or slider goes, no crash.

### Task 1: strategies and the luck bar

**Files:** `strategies/{monthly_trend,average_of_five,winter_only,turn_of_month}.py`, `src/argus/{strategy,market,score,report,cli}.py`, `tests/test_{strategies,strategy,report}.py`

**Produces:** `market.next_day(index) -> DatetimeIndex` (the next calendar day if it trades weekends, else the next weekday); `strategy.Slider(name, low, high, step, starts, unit="days")`; `Strategy.sliders: list`, `Strategy.order: str` (`""`, `"rising"` first below second, `"falling"` first at least second), `Strategy.chosen(values) -> setting`; `score.recent(returns, days) -> float | None`; `SURE = 0.99`, `FORMAT = 4`; each result entry gains `sliders`, `order`, `recent`, `hold` gains `recent`, the tally gains `bar`.

- [ ] Tests: nine load; none sees the future on weekdays or every day; Monthly trend changes only on a month's first close; Winter holds from the last close of October; Turn of month holds the last and first days it says; Average is the mean of its five; every slider reaches each tested setting; verdict at 0.99 and 0.991; an older result's `beats` is recounted at the new bar
- [ ] Build, run `python -m unittest`, commit

### Task 2: `argus try`

**Files:** `src/argus/{attempt,talk}.py`, `src/argus/{search,cli}.py`, `tests/test_attempt.py`

**Produces:** a JSON line in, one out, only the newest answered.
- In: `{"id", "ticker", "through", "strategy", "values"}`. Out: `{"id", "trouble", "balance", "annual", "drop", "recent", "position", "days"}`.
- In: `{"id", "ticker", "through", "years"}`. Out: `{"id", "trouble", "years", "most", "paid", "worth", "low", "dates", "values"}`, for 1 a month.

- [ ] Tests: each tested setting equals `simulate`; the plan equals a loop written in the test; a changed price file, an unknown strategy, nonsense and no saved prices each give one plain sentence; nothing is written
- [ ] Build, time it on AAPL and `^GSPC`, commit

### Task 3: the app's core

**Files:** `app/Sources/ArgusCore/{Results,Guide,Layout,Words,Pills,Slide}.swift` and tests

**Produces:** `Slider`, `Attempt`, `Plan`; `pushed(values, moved:, sliders:, order:) -> [Double]`; `tagSpots(_ wanted: [Double], height:, in: ClosedRange) -> [Double]`; `kind(strategy:)`; `pills(r, topic, today) -> [Pill]`, `pills(strategy) -> [Pill]`; guides, words and sources for the four.

- [ ] Tests: pushing both ways; tags never overlap and stay inside; each pill at its edges; guides within their word limits
- [ ] Build, `swift test`, commit

### Task 4: sliders and the plan on screen

**Files:** `app/Sources/Argus/{Engine,Model,Cards,Panel,Try}.swift`

- [ ] `Finder` becomes one of two users of a shared long-lived child; `Model` holds slider values, tries and the newest answer
- [ ] "Try your own settings" card, "Yours" dashed on both charts, the monthly plan card
- [ ] Commit

### Task 5: chart and colour

**Files:** `app/Sources/Argus/{Chart,Detail,Style,Questions,Views,Shots}.swift`

- [ ] Colour for the best and worst two or the chosen one, grey for the rest; tags; pointing and clicking
- [ ] Topic tints and pills
- [ ] Commit

### Task 6: prove it

- [ ] `scripts/test`; `argus check`; old returns compared with 5.6 on the saved tickers; slider speed; pictures at every size; the window driven on a copy of the data; a fresh reviewer; `PROOF.md`, `DECISIONS.md`, `CHECKS.md`, `STATUS.md`, README, vault
