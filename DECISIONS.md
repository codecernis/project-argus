# Decisions

## Strategy settings

Settings change only through Claude, at Kyle's request. Each change gets a row here, with the reason written before the new result is seen.

| Date | Strategy | Change | Reason | Before | After |
|---|---|---|---|---|---|
| 2026-12-21 | Moving average cross | First version: 10/50, 20/100, 50/200 | Common textbook pairs, taken from the prototype | none | return for risk on SPY 0.68, holding 0.64 |
| 2026-12-21 | Momentum, breakout, buy the dip, steady risk, forest | First versions, settings as in the design | The design fixed them before any of these results were seen (momentum, dip and forest had prototype results) | none | see `argus run` |

## Build

| Date | Decision | Why |
|---|---|---|
| 2026-12-21 | Tests use Python's own `unittest` | No extra tool to download |
| 2026-12-21 | A price set is saved only when something changed | Keeps the 10 copies useful |
| 2026-12-21 | `--accept` takes changed old prices, never broken rows | A zero price is wrong whoever approves it |
| 2026-12-21 | `run --strategy` re-runs everything if prices changed | Results from two price sets must not mix |
| 2026-12-21 | A New York day counts as closed from 17:00 there | An hour for Yahoo to settle |
| 2026-12-21 | Commits carry no co-author line | None of Kyle's other repos do |
| 2026-12-21 | Breakout uses closing prices, not the day's high and low | One rule for every strategy: decide at the close |
| 2026-12-21 | The look-ahead check re-runs only the block being tested | Earlier blocks are never handed later prices, and the forest was too slow otherwise |
| 2026-12-21 | Kyle: run steps 2 and 3 without stopping, then have agents confirm | His words, during step 2. Merging and pushing still need a yes |
| 2026-12-21 | The catalogue always shows the whole period | Otherwise it kept half-replayed numbers after a visit to Compare |
| 2026-12-21 | The app isn't installed to ~/Applications until the repo has a permanent folder (done 2026-12-22) | It runs the engine from the repo's folder |
| 2026-12-21 | Refuse any old close that moves over 20% without a split | Five or fewer small corrections are normal; a tripled price isn't |
| 2026-12-21 | Results carry a fingerprint of the engine's code and of each strategy file | Edited code must never sit beside old results |
| 2026-12-21 | No notarising and no updater | It runs on Kyle's Mac only |
