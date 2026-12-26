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

## Second look, after the fixes

**Four of the six faults are fixed and two are partly fixed. The sums still match exactly.** I tested 9f4d50f. The working copy changed again while I ran, so the notes and edge cases below come from a scratch export of that commit.

My 400 sets show zero difference. Six against pairs is also unchanged.

| Fault | Now |
|---|---|
| 1. "Stood out" | Fixed |
| 2. "First here means" | Partly |
| 3. Gap notes | Fixed |
| 4. Strategy at zero | Fixed: NVDA's typical goes from −25.5 to −47.9 |
| 5. "Over 99%" | Fixed |
| 6. One definition | Partly |

- **Fault 2:** 7 real set-and-strategy pairs still go wrong. Example: 1155.KL, AAPL, BZ=F, SPY, TSLA, U11.SI, ZS=F by Monthly trend. The top row shows 0.0 and the rest are negative, yet it says "beat holding by most" (`meaning`, `Compare.swift`).
- **Fault 6:** the ranking and opening-page rows now agree, but the tally still counts luck alone (`report.py:113`). My made-up NVDA case gives a tally of 8 against 7 standing out. On real data both are 7.

**Notes**
- **All 3,003 real sets:** no false gap notes, and every start note and "without it" date is right.
- **Two gaps, or one ending early inside another's:** right. With overlapping gaps, only the one that decides the date is named.
- **Two starting late together:** the date is rightly left out, but only one ticker is named.
- **Still wrong (made-up):** "without it" ignores gaps. It said January 2020 when SPY's gap ran to March 2021.

**Broken or new**
- The "under a year" advice can be wrong. With U11.SI ending June 2002, it says to take out TSLA, which doesn't help. An uncommitted edit seems to address this; I haven't tested it.
- With seven tickers, "Without it… the order could change" leads to six, which has no ranking.
- "Luck alone would make about 0.7 stand out" is now slightly high, since standing out also needs to beat holding for the risk. "At most about" would be right.

**Not checked:** the app on screen, and Swift tests. I read the wording in the source.

Fixed after this: "came closest to holding" when none did better, "at most" on the luck line, and "without it" now allows for gaps and says nothing of an order when six are left. The opening page still counts luck alone, because that is what its words say.
