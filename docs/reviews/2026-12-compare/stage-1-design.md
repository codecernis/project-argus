# Stage 1, round 1: user design and experience

A role-played reviewer (a fresh subagent), word for word.

**UX review, stage 1 (compare two to four).** I read pictures of every kind and width (a sample, not all of them) and the Swift files, and rendered 5.7's ticker page. I changed nothing in the repo and didn't open the app.

**Brief questions**
- **Next step obvious?** Mostly yes. Compare opens with the search already up and tested tickers listed, and one ticker reads "Add another to compare it with."
- **Like the rest of Argus?** Yes: same header, cards, pills and side panel, with matching motion in code (not seen moving).
- **Crowded, cut off, dead end?** Nothing important is clipped. There are two dead ends (1 and 3).
- **Empty, loading, failed, offline?** Empty and testing are clear. Loading keeps the old answer, dimmed. In code, offline rates fall back with a note. Failure is the weak one.

**Findings**

1. **Blocks (narrow path). Code: `Model.open(compared:)`, `test`.** While a ticker is being tested, clicking its name chip halts the comparison's test and opens the full Testing page. Press Stop there and you return to Compare without `resume()` being called. The test card, loading spinner and error are all absent. With no earlier answer the page is just chips and blank space; with one, the ticker is silently missing from it. If that test fails, you get a banner over the same page, with no Try again. Adding or removing a ticker recovers it, but nothing says so.

2. **Should fix. Pictures: `compare-4-1280-panel`.** At Max, the table says MP grew +316% while the panel beside it says just holding MP made +13%. HOGS.L is +28% against −29%. The panel's dates differ (June 2022), but the sentence explaining why sits below the grid, and in code it's outside the date line. It looks like one of them is wrong. Put "starts June 2022" at the top, by the dates.

3. **Should fix. Code: `Comparing.fail`; picture `compare-trouble`.** An error removes the whole answer, including the range buttons and currency menu. If the range caused it (the engine raises "too few days to compare", plausible for YTD in early January), Try again repeats the same question and there's no control to change it. Keep those two controls on screen.

4. **Should fix. Code: `ComparePage.page`.** The testing card and "left out" warnings are at the top of the scrolling page. Add an untested ticker from the pinned header while scrolled down to the table, and you see only the page dim. Stop is out of sight. Pin it, or scroll to it.

5. **Should fix. Picture `compare-3-900-one` (also 900 panel).** At 900 wide with Strategies open beside, three tickers' table turns into stacked blocks and the chart is squeezed. The columns you came to scan are gone. Laying the panel over the page at this width, or keeping narrower columns, would fix it.

6. **Should fix. Pictures `compare-4-*`.** Warnings read "ZS=F: ZS=F is a future…", and HOGS.L's says "3 January 2012" twice in one line, while the rest of the page writes "3 Jan 2012". Four of them push the chart well down.

7. **Should fix. Code: `Detail.title`.** On a ticker page opened from a comparison, the back button's tooltip and VoiceOver label still say "Back to search". It goes back to the comparison.

8. **Idea. Code: `Model.back`, `Comparing.start`.** One Escape or Back leaves the comparison, and Compare then starts a new one, so your tickers are gone. Stage 3's Save may cover this. Restoring the last one would be cheaper for the user.

9. **Idea. Pictures against 5.7's `NVDA-panel`.** The comparison's strategy rows have no icons, kind or any sign they can be clicked. 5.7's rows have icons and kind. A small chevron would do.

10. **Idea.** There's no Full chart button, though the ticker page has one. The ticker names in the table headers don't open their pages (only the chips do). At 1280 and wider, "Do they move together?" leaves the verdict a long way from its pair.

**What works:** The layout holds from 418 to 1900. The blocks layout is very readable when narrow. Ticker colours carry through chips, chart, table and panel, always with a name. The partial-failure and Stop messages say plainly what was left out and why, and the adder matches Argus's search.

## Second look, after the fixes

**Second look at `053e17d`.** I read the diff and six new pictures. I changed nothing and didn't open the app, so click paths come from code.

1. **Blank page after Stop or failure: partly.** The dead end is gone (`Model.test` now resumes). Waiting chips are disabled only for tickers already in `unfinished`. See A.
2. **Why strategies start later: fixed.** `compare-4-1280-panel` and `4-418-panel` show it above the grid, with the holding difference explained.
3. **Controls lost on failure: fixed.** `compare-trouble-418` shows currency and range.
4. **Stop out of sight: fixed.** `compare-testing-old-900`, and the card is outside the scroll in code.
5. **Table turning to blocks: fixed.** `compare-3-900-panel` lays the panel over; `compareBeside` matches the table's own rule.
6. **Warnings: fixed.** `compare-4-900-page` shows short dates and no doubled ticker.
7. **Back label: fixed**, from code (`Detail.title`).

8 to 10: ideas list, not rechecked.

**New**

- **A. Should fix (code).** A ticker added mid-test, or clicked before the engine reports it untested, can still be opened. Stop on its Testing page now resumes the comparison, which immediately starts testing it again.
- **B. Should fix (code, `Model.escape`).** Escape now stops the test and removes every unfinished ticker, even when you meant to close the strategies panel or go back. Close the panel or strategy first. I'd leave stopping to the Stop button.
