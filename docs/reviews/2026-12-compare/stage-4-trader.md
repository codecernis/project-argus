# Stage 4, round 1: trader experience

A role-played reviewer (a fresh subagent), word for word.

Trader review, stage 4 (mixes). No blocks. The sums I rebuilt match. Three should-fixes matter most: the late start, two different figures for one ticker, and no luck warning on strategy choice. I changed nothing in the repo.

**Findings**

1. **Should fix. Mix with a young ticker, "Just holding".** `mix.py` starts it from the test dates, and the chart cuts every line to match. MP+NVDA at 5Y starts June 2022, not December 2021. NVDA reads **+59% a year, drop −49%**; the comparison has +358% over 5Y (about +36% a year) and −59%. 5Y and Max give identical figures. The note blames "learning", which holding doesn't need. The cut hides much of NVDA's 2022 fall and flatters the mix.
   Fix: build holding mixes from prices over the chosen range. If not, say "Leaves out Dec 2021 to Jun 2022, including part of NVDA's fall", with a holding-specific reason. (The handover says to use `balance` lists, but not in the Decided table.)

2. **Should fix. "Each just held" against the table (NVDA/1155.KL/SPY, 5Y).** NVDA's worst drop is −61% in the panel, and −64% and "In MYR −59%" in the table. SPY is −20% in the panel, −24% and −19% in the table. The only explanation is behind the **?** at the bottom. I'd think one is wrong.
   Fix: a visible line under that heading: "Counted open to open, like the strategies, so it differs a little from the table."

3. **Should fix. Strategy menu.** I can try ten rules, two reset choices and any weights, then keep the best. The warning covers only picking "these". On NVDA/1155.KL 5Y, Turn of month gives −0.3% a year and Monthly trend +29.7%. Of NVDA, MU, SPY and 1155.KL, only Momentum on NVDA and Breakout on MU beat 99% of random timings, and the panel doesn't say.
   Fix: when a rule is chosen, show "You chose this rule seeing how it did", plus how many of these tickers it beat random timing on.

4. **Should fix. "Today's weights" with Reset on.** Sliders say 35/35/30 (NVDA/MU/SPY) and today says 17/61/22. It doesn't say this is drift since 2 January 2026. I'd read it as what the mix holds by design, or as a bug.
   Fix: "Today, drifted since 2 Jan 2026".

5. **Idea. Costs.** "Buying at the start is free", and tax and money-changing are left out, but only behind the **?**. A ringgit buyer of NVDA pays FX spread at the start and at every reset.
   Fix: one visible line: "Before tax and money-changing fees."

6. **Idea. Judging a change.** To see whether a rule or a new split helped, I have to remember the last figures.
   Fix: show "Same split, just holding", or the previous answer in small type.

**The brief's questions**

*Which figure would I check, and does it match?* NVDA/1155.KL, 60/40, 5Y, in MYR:

| | Argus | My rebuild from saved balances | My rebuild from raw prices and dividends |
|---|---|---|---|
| Reset: a year / drop | 33.0% / −33.5% | 33.0% / −33.5% | 32.8% / −33.6% |
| Reset: today's weights | 53/47 | 53/47 | 53/47 |
| Left alone: a year / drop | 28.5% / −42.8% | 28.5% / −42.8% | 27.6% / −42.7% |

It matches. The raw rebuild reinvests dividends my own way and trades at the next open; I didn't trace its 0.9-point gap. I checked nothing against an outside source.

*What would I leave the app for?* Real broker and FX costs, tax on US dividends, and when the worst drop happened and how long recovery took.

*Does anything flatter or hide?* Yes: finding 1 (short history), 3 (hindsight) and 5 (costs, currency).

**The two choices**
- **NVDA/MU/SPY, 5Y, reset.** 35/35/30 gives 47% a year, −42%. 60/10/30 gives 39%, −46%. 20/20/60 gives 33%, −32%. It shows clearly that SPY buys a shallower fall.
- **NVDA/1155.KL.** 60/40 gives 33%, −34%. 20/80 gives 21%, −18%. The reset choice matters a lot: leaving 60/40 alone ends 81% NVDA with a −43% drop.

**What works:** the hindsight warning stays in view, the dashed line reads clearly, and the drift in today's weights is useful once labelled.

I viewed a sample of the pictures, not all 45, and skipped the loading, waiting and trouble states. I checked saving a mix only by reading the code. My scripts are in /private/tmp/claude-501/s/872361377458/scratchpad/review-trader.

## Second look, after the fixes

Second look at mixes, commit 825fc65. No blocks, and no new should-fix.

**My four should-fixes**

1. **Late start: fixed, as words.** For MP+NVDA 5Y, just holding, the engine now says it starts June 2022, not December 2021, "even when you just hold", and that anything which fell earlier isn't counted. That stops it misleading me. NVDA still shows +59% a year against about 36% in the table, which is the choice logged for Kyle.
2. **Two figures for one ticker: fixed.** A visible line under "Each just held" says it can differ from the table by several points.
3. **Strategy hindsight: fixed.** The hindsight line and the luck count show in picture 98 and `mix-late`. Engine check: Momentum on NVDA/1155.KL is 1 of 2, Monthly trend 0 of 2.
4. **Today's weights: fixed.** It now reads "By 24 Dec 2026 your split had drifted to".

My two ideas about costs and judging a change are in `IDEAS.md`, not built. My 60/40 rebuild still matches: 33.0% a year, −33.5%.

**New, all Idea grade**
- **Late-start note, 900 wide with four tickers** (`mix-late-900`): the headline figures are pinned at the top, but the reason is below the fold. The chart says only that every line starts June 2022. Fix: add "earlier falls aren't counted" to that chart line.
- **Luck count:** it comes from each ticker's whole tested history in its own currency, whatever range and currency are showing, and doesn't say so. Fix: add "over all its tested years".
- **"Each just held" note:** it blames the last day's move, but the worst drop also differs because it's counted on opens all the way through. Fix: "Counted on opening prices, not closing, so it can differ from the table by several points."

Keeping the two headline figures above the sliders is a real improvement.

I checked a sample of the redrawn pictures and captures 98 and 99, plus 96. I didn't open 97, and didn't re-test keyboard or remembered splits. I changed nothing.

The luck count and the "Each just held" note were reworded after this. The late start on the chart's own line is in `IDEAS.md`.
