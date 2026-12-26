# Stage 2, round 1: user design and experience

A role-played reviewer (a fresh subagent), word for word.

**Stage 2, design and experience review.** I changed nothing and never opened the app. I read the pictures and code, and did not run the engine.

**Brief**
- **Next step:** mostly obvious. The "Take it down to four/six" lines work. The ranking's failed state is a dead end.
- **Looks like Argus:** yes. Cards, pills, serif headings, menu and **?** boxes all match 5.7.
- **Crowded or cut off:** nothing is cut off at any width. Six at 900 is needlessly long.
- **Loading and testing:** the old answer stays, dimmed, with Stop in reach (from code). Losing a fifth or seventh pick through Stop or a failed test says why. No rates are needed to rank.

**Findings** (none blocks)

1. **Should fix. Ranking failure** (code: `compare.py` `rank`, `ComparePage.swift` `page`). If seven or eight share under a year of strategy results, the card says so and offers Try again, currency and range. The ranking ignores currency and range, so none of the three can help. It doesn't name the short ticker or say to take one out, and the "Take it down to six" line is gone because there is no reply. The user is stuck unless he guesses.

2. **Should fix. Colours after going from eight to six** (code: `Comparing.colors`, `add`, `remove`). Picks keep their slot. The comment says the last two colours "draw no line", but removing any two of the first six leaves slots 7 and 8 (pink `E24D8B`, violet `6F5CF0`) on the chart. Pink sits near red and violet near the blue and lavender, so lines may be confused, especially by colour-blind eyes. I haven't seen this in a picture.

3. **Should fix. Six at 900 wide** (picture `compare-6-900-tall`; `compareColumns`). The table drops into stacked blocks: about 24 value lines in a narrow strip with most of the card blank. The quick scan can no longer be scanned across. From the layout sums, the columns miss the 98-point minimum only narrowly, and prices already go on two lines. A smaller label column or minimum would probably keep it a table.

4. **Should fix. "Rank by" carries over** (code: `Comparing.start`). It resets range, panel and strategy, but not `rankedBy`. A new comparison that reaches seven opens ranked by, say, Momentum instead of the decided starting choice, the typical strategy.

5. **Idea. Strategies panel after four, five, four** (code: `heard`). Adding a fifth closes the panel and forgets the chosen strategy, and removing it doesn't bring them back. The line on screen explains the loss, so this is minor. Remembering them would make trying a fifth free.

6. **Idea. Ranking rows are dead ends** (pictures `compare-8-*`; `CompareRank`). "2 of 9" invites "which two?", but the row and name aren't clickable. The only way in is the chip at the top. Making the name open the ticker's page would fix it.

7. **For Kyle. Five or six** (picture `compare-6-*`). The spec says "No explanations", but each row has a **?**. I would keep them and correct the spec.

**What works:** the ranking reads well at all five widths, with clean stacked blocks at 566 and 418. The luck sentence sits above the list where it can't be missed. The six-line chart has tidy end tags, and a named legend when narrow. Colours stay with their tickers, and going back below five or seven restores the fuller view with range and currency intact.

## Second look, after the fixes

**Second look at fbfe858.** I read the diff and five new pictures, and ran nothing.

1. **Failed ranking: fixed** (code only). It names a ticker to take out and shows the "down to six" line instead of currency and range. One edge remains: it always names the latest starter. If the overlap is short because another ticker's results end early, that advice is wrong (idea).
2. **Colours eight to six: fixed** (code only). `recolor` covers Remove, a failed test and Stop.
3. **Six at 900: fixed.** It is a table again, and three tickers fit beside the panel.
4. **"Rank by" carrying over: fixed** (code).

Ideas 5 and 6 are parked and 7 is logged, as you said.

**New from the fixes**
- **Should fix:** with one strategy picked, the new top line still speaks of "the strategies". `compare-8-900-help` shows Momentum chosen beside "First here means the strategies fell short by least". `meaning(by:)` should name the chosen strategy.
- **Idea:** in the narrower columns, SPY's name is now cut to "S&P 500 ETF Tru..." (`compare-6-900-tall`) and "SPDR S&P 500..." (`compare-3-900-panel`). The ticker stays clear, so little is lost.

I saw nothing else broken in those pictures. The "Only 6.4 years of prices" mark sits well in the ranking at 418 and 1280.
