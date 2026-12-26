# Stage 2: the sums, checked by a fresh Opus

A role-played reviewer (a fresh subagent), word for word.

**The ranking arithmetic is right. The faults are in the wording, plus wrong notes when there's a gap.**

The repo's files changed while I worked (uncommitted edits on top of b6a5d5b). I reran everything on the edited engine. Line numbers are for that version.

**Recomputed**
- **Ranking:** 400 random sets of 7 or 8, from the raw balances. Every hold, above and typical figure, date, win, try and expected count matched, with zero difference.
- **Tally:** wins over all 13 tickers come to 7, and the app's tally says 7 of 117.
- **Six against pairs:** 100 sets of six over four ranges. All 20,016 figures were identical where the dates matched. 249 pairs had other dates, so I skipped them.
- **Look-ahead:** none found by reading `walk.py`, `score.py` and `rank`.
- **Held up on made-up data:** one a day behind, a coin, a tie, a mid-history gap, missing strategies or luck scores, and the 360-day limit.

**Confirmed faults, worst first**

1. **"Stood out" hides that it's return for risk.**
   - Input: MP, TSLA, NVDA, MU, AAPL, SPY, ^GSPC, 1155.KL, ranked by Average of five.
   - Says: ^GSPC −8.9 points, stood out "Yes". Over its whole test that strategy made 4.3% a year against 6.2% for holding. AAPL's Steady risk is similar: 13.5% against 20.3%.
   - Should say: it beat random timings *for the bumps taken*, and may still have made less than holding. The random tries are the same trades shifted in time, not "made-up strategies".
   - `CompareRank.swift:23`

2. **"First here means the strategies suited its past" can be false.**
   - Input: NVDA, 1155.KL, SPY, MU, AAPL, U11.SI, TSLA.
   - Says: "Just holding did better on 7 of 7", then that sentence. First is 1155.KL, at −2.6.
   - Should say: they fell least short there. This happened in 8 of 300 sets.
   - More broadly, the order is mostly holding's growth upside down: median rank correlation −0.90, and the best holder came last in 90% of sets. The "went nowhere" line behind the **?** only hints at this.
   - `Compare.swift:302`

3. **Gap notes name the wrong ticker or date** (made-up gaps).
   - SPY missing June to September 2012: says "Starts October 2012, when TSLA's strategies do". TSLA's start in June; SPY's gap is the cause.
   - SPY missing 1 November to 22 December 2026, AAPL ending 18 December: says "Ends 6 November 2026, the last day AAPL has".
   - `compare.py:297-298` print `days[0]` and `days[-1]` but explain `start` and `end`.

4. **A wiped-out strategy vanishes from the median** (made-up).
   - Input: four NVDA strategies at zero before the window.
   - Says: null, which the app words as "Not tested". The median uses the other five, with no note.
   - Should say: it had already lost everything.
   - `compare.py:280`, `Compare.swift:291`

5. **Exactly 99% reads two ways.** MU's Average of five scores 0.990. Its page says it did better than 99% of random dates, but the ranking doesn't count it, because the bar is strictly above 0.99. The words should say "more than 99%". `compare.py:287, 293`

6. **"Stood out" has two definitions.** The opening page also needs the "beats" verdict (`report.py:95`); the ranking needs only the luck score. They agree on all 13 tickers now. With a made-up 0.995 score and a "no better" verdict, NVDA showed 1 there and 2 in the ranking.

**Suspected only**
- A strategy with no luck score would read "Not tested" under "Stood out" beside a real growth figure (`Compare.swift:292`). The engine does return null; I didn't draw it.

**Not checked**
- The app on screen, or any Swift tests. I read the wording in the source.
- `argus check`, `scripts/test`, or regenerating balances and luck scores from prices. I took the saved ones as given.
- Real gaps or zero balances in the ranking: those cases were made up.
- Rates and the two-to-four sums, beyond the six-against-pairs match.

I changed nothing in the repo. Scripts are in `/private/tmp/claude-501/s/872361377458/scratchpad/sums2`.
