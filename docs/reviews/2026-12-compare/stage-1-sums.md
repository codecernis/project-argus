# Stage 1: the sums, checked by a separate Opus agent

A role-played reviewer (a fresh subagent), word for word.

**Verdict:** the core sums are right on the 13 real tickers. The faults are in what happens around price gaps, stale rates and bad rate days, and two of the notes name the wrong cause.

**What I recomputed**
- My own calculation, importing nothing from argus: 8 ticker sets × 9 currencies × 4 ranges, 288 comparisons and 15,528 figures.
- All start and end dates and week counts matched. Growth, drop, swing, line and correlations agreed to about 1 part in 100,000 or better. Every "just holding" and strategy growth matched exactly.
- For that match I dropped the same two rate days `tidy` drops (8 Dec 2008, euro and yen). My stricter filter first showed a 9% chart gap, which is fault 2.
- I found no look-ahead in the comparison sums. Prices and rates are only carried forward.

**Confirmed by running, worst first**

1. **A gap in one ticker hides another's crash.**
   - Input (made up): one ticker halves for two days, inside another's 13-day price gap. YTD, in MYR.
   - Says: worst drop −51%, "In MYR −11%", and the chart line never falls below 94. No note.
   - Should say: about −51% in MYR (line low 51, as it does without the gap), or a note that days were left out.
   - Cause: `shared` drops the day for every ticker (compare.py:90), and `drop_in` uses only what's left (:185).
   - The 13 tickers have no such gap after 1933. I'd expect it with long Lunar New Year closures. A rate gap also drops days silently: a made-up one from May to July did.

2. **Wrong rate days survive.** There are two causes in `tidy`:
   - **Under 10% is never checked** (rates.py:19, :35). This is in Yahoo's real data. Dollars to euros go 0.736, **0.669**, 0.735 on 7–9 Oct 2008. Yuan go 6.43, **5.86**, 6.47 around 18 Jul 2011.
     - It puts false spikes of up to 9% on Max charts.
     - AAPL with SPY, EUR, Max says a drop of −57%. With such days removed it's −56%. That was the only rounded drop that changed in 44 Max comparisons.
     - The code follows the handover's 10% rule, so the rule is what needs changing.
   - **A two-day mistake keeps its second day** (rates.py:36). I made a rate 4.27 times too high, then 2 times. The second day counts as "back", because it's within half the first leap. The drop in MYR says −55% and should say −22%.

3. **"Starts…" can blame the wrong ticker.**
   - Input (made up): AAA with a yuan share closed 14–26 Feb 2025, 1Y to 17 Feb 2026.
   - Says: "Starts February 2025, when AAA does." AAA goes back to 2018. The other ticker's gap caused it.
   - Cause: compare.py:149-151 looks for each series' first value after the ideal start. Here they tie, and the first ticker wins.

4. **"Ends…" can blame the wrong thing, or say nothing.**
   - Input: rates stop 14 Dec, prices run to 24 Dec.
   - Says: the chart stops on 21 Dec with no reason for ending there. Offline, it only adds that rates are from 14 December.
   - With a third ticker ending 23 Dec, it says "Ends 21 December 2026, the last day CCC has." That's false: the rates ended it.
   - Cause: compare.py:158 ignores anything under 8 days, then :166 names the ticker whose last day is `end`, not the day the chart stops.

5. **Old rates are reported as a ticker problem.**
   - Input: rates stop 1 Dec 2025, YTD.
   - Says: "These tickers share too few days to compare." It should name the rates (compare.py:244).

6. **A ticker with no currency is reported as a failed download.**
   - Says: "Couldn't get exchange rates…", though none was tried for it. It should say that ticker's currency isn't known (compare.py:122, :248).

**Suspected, from reading only**
- **Swing can differ from the ticker's own page unexplained.** `differences` checks only growth and drop (Compare.swift:226-229 when I read it). It never happened alone across all 78 pairs × 4 ranges, in MYR and USD.
- **"Not tested" could mean "lost everything".** The engine sends null for a strategy whose balance is zero at the start (confirmed with an edited result), and the app words null as "Not tested" (:247). Prices at or below zero are cut earlier, so I doubt it can happen.
- **"This year so far" can mean last year.** On 2 Jan, a coin beside a share ending 31 Dec covers all of 2026. The engine's dates and note are right, but the button's label isn't.

**Tried and held up**
- Every range, 29 February, 1 January, and a coin beside a share.
- One market a day behind, a young ticker, and rates that start late (named correctly).
- Pence and US cents, two tickers in the comparison currency, and an index.
- A flat price and one near zero.
- A rate spike on the newest day: it uses the day before's rate, with its date.
- No reply held NaN or Infinity.
- When growth or drop differed from the ticker's own page, the page's dates always differed too, so "because it covers…" was true for real tickers.

**Not checked**
- The app on screen: I read the Swift but didn't run it.
- Yahoo's prices against another source, or whether the saved strategy balances are themselves right.
- Mixes and ranking, which aren't built.
- The existing test suite, and speed.

**Uncommitted app changes appeared while I worked,** including in `Compare.swift`, so its line numbers may have moved. `src/` is unchanged, and I changed nothing in the repo. Using the engine did fetch and save the missing rate files in your data copy.

Scripts are in `/private/tmp/claude-501/s/872361377458/scratchpad/sums`: `indep2.py` (recalculation), `run1.py`, `run2.py` and `run3.py` (made-up cases), `sweep.py` (rate mistakes), `real.py` (own-page differences).

## Second look, after the fixes

**Five of the six faults are fixed, and fault 2 is partly fixed.** `src/argus/compare.py` was edited again while I worked, so I re-ran everything on a clean copy of commit `6a9512d`. Later edits aren't covered.

| Fault | Result | Re-run |
|---|---|---|
| 1. Hidden crash | Fixed | Drop in MYR is now −51% (was −11%). The line still misses it, but the note says 4 days are left out, and why |
| 2. Wrong rate days | Partly | Two-size mistakes, my 9% spike, and the euro and yuan days I named are gone. AAPL in EUR now says −56% |
| 3. "Starts" | Fixed | Names the gap in the yuan share |
| 4. "Ends" | Fixed | Names the ringgit rates, also with a third ticker |
| 5. Old rates | Fixed | Says there are no exchange rates for these days |
| 6. No currency | Fixed | Names the ticker |

**288 comparisons:** all 15,528 figures match again, to about 1 part in 100,000, using my own version of the new rate rule and drop.

**Still in Yahoo's real data:** yen on 8 Oct 2008 (+8.5%, then back to −1.9%) and 8 Apr 2008 (+5.6%, −0.6%), and euro on 8 Sep 2008 (−5.2%, +0.9%). They look like mistakes, but miss the "within a tenth" test. Ringgit has several of 3 to 5%, under the limit.

**Can `tidy` drop a real move?** Yes, in made-up cases:
- A real 7% shock that's back to 0.6% the next day goes.
- A devaluation that jumps 90% and settles at +10.5% over three weeks loses all 15 days in between. The old code would have kept some. The note then blames "gaps in Argus's ringgit rates", though Argus removed them.
- A real 8% move on the newest day waits a day, and a 25% one up to five. The older rate is shown with its date, but no note says why.

An 8% move that stays is kept.

**New notes that are wrong (made-up cases):**
1. A young ticker starts inside a rate gap: "Starts July 2020, the first day all of them have a price." They all had prices from 22 June. The rates were missing. (`shortened`, `since != start`)
2. Rates begin on a day the markets are shut: "after a gap in Argus's ringgit rates". They simply start then. (`own[0] >= since`)

Both are rare. The notes on 180 real comparisons looked right.

Not checked: the app on screen, and the newer uncommitted code. I changed nothing in the repo. New scripts: `/private/tmp/claude-501/s/872361377458/scratchpad/sums/indep3.py` and `/private/tmp/claude-501/s/872361377458/scratchpad/sums/run4.py`.
