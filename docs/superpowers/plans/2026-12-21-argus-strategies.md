# Argus Strategies Implementation Plan

**Goal:** all seven strategies and the luck check, on live prices. Step 2 of the [design](../specs/2026-12-21-argus-strategy-pokedex-design.md); constraints as in the [engine plan](2026-12-21-argus-engine.md).

- [x] **One block at a time.** `walk.block(prices, strategy, asset, start) -> DataFrame`; `walk_forward` joins them; `lookahead.leak` re-runs only the block holding the cut. Earlier blocks are never handed anything after it.
- [x] **Momentum, breakout, buy the dip, steady risk.** One file each, with the settings in the design. Breakout uses closing prices. Steady risk needs days in a year: 365 if the prices include weekends, else 252 (`strategy.days_in_year`). Each has a test worked out by hand.
- [x] **Forest.** `strategies/argus_forest.py` replaces `fit` and `decide`. Tests: a win, a loss, both on one day is a loss, neither is a loss; no training row whose 10 days aren't over; same seed, same answer.
- [x] **Luck.** `luck.beats(prices, sim, cost, days) -> float | None`: the share of 1,000 random starting points beaten on return for risk, None if the position never changes. Saved as `luck` in each entry. Tests: perfect timing beats over 99%; always-in gives None; same answer twice; reversed perfect timing beats under 1%.
- [x] **Proof.** All seven pass `argus check`. Forest, momentum, dip and cross match the prototype. A full run takes under 2 minutes.
