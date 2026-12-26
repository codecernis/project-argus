# Stage 4: a fresh check of the sums

A role-played reviewer (a fresh subagent), word for word.

**The mix sums are right: my rebuild matches the engine everywhere. What's wrong is some of the wording and a few rare cases. Nothing blocks.**

I tested commit 9ed1a49. The app files were being edited while I worked, so I also read the uncommitted Mix.swift and MixPanel.swift. `src/` didn't change.

## What I compared
- **Rebuild:** 480 random mixes covering everything you listed, in MYR, USD, SGD and EUR. That's 2,660,820 decimal figures, plus 674,302 dates and reset counts, all of which matched exactly.
- **Largest gaps:** lines 5 parts in a million and `today` 0.0000005, both from the engine's rounding to six digits. Growth, annual, drop and cost differ by under 1e-12.
- **Rules:** all hold, within the same rounding. I checked 416 mixes at 100% of one, 256 with two copies of a line, and 150 reordered.
- **Looking ahead:** I changed prices, balances and rates after four dates. None of about 947,000 earlier line values moved.
- **Awkward cases:** 24 of the 25 mixes the engine answered matched the rebuild. The other had no rate files, which the rebuild can't read. The future below zero also matched: its history starts after that day.

## Should fix
1. **"They can differ a little from the chart" is too weak.** Balances stop at the last day's *open*, so that day's trading is missing.
   - **Case:** MP with SPY, USD, YTD. The page says MP −17.7%, the mix panel −26.0%. MP rose 10.4% after the open on 24 December.
   - The uncommitted "differs a little from the table" has the same fault.
   - **Fix:** "Counted at each day's open, so the last day's own move isn't in it. After a big day that can be several points."

2. **A paid reset reads as "took 0.00%".** This happens in all 312 YTD and all 312 1Y 50/50 pairs I ran.
   - **Case:** NVDA and SPY, 60/40, YTD: the cost is 0.00007%.
   - **Fix:** say "under 0.01%".

3. **A gap in one ticker hides another's crash.** This is stage 1's fault 1 again. The comparison's drop was fixed, but the mix's wasn't.
   - **Case (made up):** one ticker falls 60% for three days while the other is shut for 19. The page says −60%. The mix and its "just held" row say 0%, and the mix's `note` is empty.
   - The page's own note does say days were left out. In real data, 36 of 1,248 pair questions drop days; the ones I saw were EUR, Max, 6 days each.
   - **Fix:** work out each just-held drop on its own days, and put the left-out note in the mix too.

4. **A ticker at 0% can block the mix.**
   - **Case (made up):** weights 50/50/0, where the third's strategy reaches nothing: "Z had lost everything… can't be reset."
   - **Fix:** skip zero weights in `split`'s check, and in the check at the start.

5. **NaN in the answer.**
   - **Case (made up):** 100% in a strategy that reaches nothing, left alone, gives `"today":[NaN,NaN]`. That isn't valid JSON, so I'd expect the app to drop the reply and keep waiting. I read that in the code and didn't run it.
   - Real balances are unlikely to reach zero.
   - **Fix:** give the weights as zeros or null when the total is 0.

6. **"Try a longer range" can't help.**
   - **Case (made up):** one ticker ends June 2021 and the other's test starts later. 5Y and Max both say it.
   - **Fix:** name the two tickers and suggest taking one out.

## Ideas
7. **"Buying at the start is free" isn't quite true** when the mix starts on a ticker's first tested day. MP on Max pays its 0.05% that day, because the saved balance includes it, while SPY beside it pays nothing. Fix: divide that cost out, or reword.
8. **"When all their markets are open" really means "when each has a price".** U11.SI with 1155.KL reset on 1 January 2004, with no volume in either. Fix: say "has a price", or skip days with no volume.
9. **The start note can name the wrong cause.** Made up: it says February 2023 "when Y's tested results do", but they began in December 2022 and the other ticker's gap caused it. All 1,248 real pair questions were right.
10. **A reset uses that day's *open* but that day's *closing* exchange rate,** which nobody had yet. Using the day before's rate moved yearly growth by 0.11 of a point at most, over three pairs on Max. Fix: say so behind the **?**.

**What "cost" is:** each reset's fee over the money that day, added up. "% of the money in all" is fair. A reset charges the full amount moved, even if the strategy is in cash, as the handover asks.

## Not checked
- The app on screen, or the Swift tests. `tests/test_mix.py` passes (22 tests).
- GBP, JPY, AUD, HKD and CNY, which have no saved rates.
- Whether the saved balances are right. I took them as given, and used `prices.csv` only for opens, closes and volumes.
- The rate clean-up beyond copying its rule. It looks up to five days ahead to spot a mistake.

I changed nothing in the repo and blocked the engine's network. Scripts are in `/private/tmp/claude-501/s/872361377458/scratchpad/review-sums4`: `mine.py` (the rebuild), `cmp.py`, `rules.py`, `awk.py`, `facts.py`, `last.py` and `neg.py`.

## After the fixes

The main session fixed all six faults and ran `cmp.py` again on the new code. All 480 mixes match. Only "worst drop" beside a gap moved, by 0.27 of a point at most, which is what the fix for hidden falls was meant to do. Ideas 8 and 10 are now said behind the **?**, and 7 is in `IDEAS.md`.
