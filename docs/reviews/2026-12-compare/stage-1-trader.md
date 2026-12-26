# Stage 1, round 1: trader experience

A role-played reviewer (a fresh subagent), word for word.

**Trader experience, stage 1.** 5Y unless said. I used the 2-, 3- and 4-ticker pictures at 1280, the help and panel pictures, the engine for NVDA/MU/SPY and NVDA/1155.KL on all four ranges, and my own sums from the saved prices. I did not look at the narrower widths.

**Choices**
- **NVDA, MU, SPY: SPY.** MU grew far more (+725%, against +361% and +66%), but MU and NVDA fell 58% and 64% at worst, against SPY's 24%. I could hold through SPY's fall. NVDA moves "often" with SPY (0.72), and it is down 24% this year, which I only saw by pressing YTD.
- **NVDA or 1155.KL: 1155.KL** as the holding: worst drop −16% against −64%, 6.1% dividend. At 0.11 they hardly move together, so holding some NVDA as well is reasonable.

**Which figure I'd check, and does it match?** Yes, it matches.
- NVDA growth: mine is +361.0% with dividends, +358.2% in MYR. Screen: +361%, +358%.
- NVDA worst drop: −63.7%, −59.4% in MYR. Screen: −64%, −59%.
- 1155.KL: +66.0% from 27 Dec and +67.0% from 24 Dec, which matches the footnote. Drop −16.1%.
- NVDA with SPY: 0.723.
- Maybank's price alone rose only 21.7%, so a price chart elsewhere will look very different. The footer and **?** do say dividends are counted.
- Dividend yields are Yahoo's: 6.1% against my trailing 6.34% (1155.KL), and 0.7% against 0.54% (NVDA).

**What I'd leave the app for:** where each stands now (NVDA is 41% under its 52-week high), the next results date, and what my broker actually charges.

**Findings**

1. **Blocks: Maybank's data warning is missing from Compare.**
   - **Where:** Strategies panel, and the whole compare page.
   - **What happened:** the engine sends "On 41% of days the open only repeats the last close, so trades may look better than they were." `placed()` (`ArgusCore/Words.swift:121-122`) files it under `.strategies`. `ComparePage.swift:157` shows only `.top`, and `ComparePanel.swift` shows neither. The ticker page does show it (`Cards.swift:73`).
   - **Why it matters:** this flatters exactly the figures I distrust. On YTD and 1Y with NVDA and 1155.KL, all nine strategies "beat" holding on both, so by the code the headline reads "9 strategies beat just holding on 2 of 2."

2. **Should fix: the strategy headline is much stronger than its evidence.**
   - **Where:** top of the Strategies panel.
   - **What happened:** the luck warning is hidden behind **?**. On 1Y, NVDA fell, so almost any rule that sat in cash "beat" it. Maybank's holding made about +0%, so tiny gains count as wins. The grid shows growth only, with no drop or number of trades.
   - **Why it matters:** a weekly trader would read a one-year sweep as an edge. The warning should be in sight under the headline.

3. **Should fix: bold "Worst drop" can disagree with the ringgit figure.**
   - **Where:** table, NVDA/MU/SPY on 5Y (from the engine; not in the pictures).
   - **What happened:** between the two big names, MU is milder in dollars (−58% against −64%). In MYR it is NVDA (−59% against −60%). Marking follows own currency only, although the chart and "compare in" are MYR. SPY is mildest either way, so the bold lands on SPY here. With just NVDA and MU, MU gets the bold while the line underneath says the opposite.
   - **Why it matters:** my money is ringgit. Yearly swing and bad month are also own-currency only, which only the **?** or the drop help tells you.

4. **Should fix: costs are nearly invisible.**
   - **Where:** Strategies panel.
   - **What happened:** "after costs" appears only behind **?**, with no figure. Saved results use 0.05% each way for 1155.KL, and `market.py` calls the cost "A guess". Nothing says that currency conversion, or tax on US dividends, is left out.
   - **Why it matters:** Bursa trading usually costs me more than that (my assumption, not checked), and frequent rules suffer most.

5. **Idea: add a "now" row** with distance from the 52-week high, last month's move and the next results date. The engine already sends these in `lately` and `company.next`.

**What works:** dates, rates and short history are stated plainly ("Starts June 2020, when MP does"). The footnotes explain why a ticker's own page differs. The dollar's effect sits beside the growth it affects. Every price figure I recomputed matched.

## Second look, after the fixes

**Second look, commit `f7eca17`.** I read its app diff and the new `compare-2-1280-panel`, `compare-2-1280-one`, `compare-3-1280-tall`, `compare-2-418-panel` and `compare-4-900-panel` pictures. I did not run the tests or the app.

1. **Maybank's warning (blocks): fixed.** It sits above the grid at 1280 and 418, and in the strategy card. The block is lifted.
2. **Strategy headline: partly, good enough.** The luck line is in sight and the dot says "even if both lost". The grid and cards still show growth only, with no drop or trade count. Idea grade now.
3. **Worst drop bold: fixed** (by the code; no NVDA/MU picture). It now needs the same winner in both currencies. "Yearly swing" says "in its own currency". **Left over (idea):** "A bad month" still doesn't say so under its name.
4. **Costs: fixed.** "After trading costs" is in sight, and the **?** text in the code says what's left out. Still no figure anywhere on Compare (idea).
5. **"Now" row: not recorded.** `IDEAS.md` is unchanged in the commit and in the working tree, and I found no such row in it. Should fix, as record-keeping only.

**New breakage:** none seen in what I looked at.

**Note:** `Compare.swift` and `CompareTests.swift` have uncommitted edits (hiding "Growth, in MYR" when every ticker is already in MYR). I did not review them as part of this commit.
