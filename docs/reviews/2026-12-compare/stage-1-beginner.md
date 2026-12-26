# Stage 1, round 1: beginner accessibility

A role-played reviewer (a fresh subagent), word for word.

**Beginner accessibility, stage 1. Nothing blocks.** I wrote down my first reading before opening the handover. I used a sample of the pictures and read the code; I never ran the app, so real VoiceOver and Tab order are untested.

**What each part means to me**
- Top pills: the things being compared.
- "Compare in": the money everything is converted to, and the rate used.
- Chart: what 100 ringgit in each would have become.
- "Which one suits you?": price, how much each grew, fell and wobbled, and company facts.
- "Do they move together?": whether they rise and fall in the same weeks.
- Strategies: timing rules tried on past prices, against doing nothing.

**Brief's questions**
- **Words I didn't know:** YTD, split, future, contracts, P/E, Breakout, Momentum, Moving average cross. The **?** helped with P/E, yearly swing, "strategy" and the correlation number. YTD, split and future have no visible explanation.
- **Read wrongly at first:** the 500 axis as a price; "same" under 1155.KL as "same as NVDA"; "dollar −1%" as losing a dollar.
- **"Buy this":** no line told me to. The nearest were "Which one suits you?", the bold "best" figures, "5 strategies beat just holding on 3 of 4" and the strategy name "Buy the dip". "Not advice" offsets the first two well.

**Findings**
1. **Should fix. Nothing on screen says what each ticker is** (header and table). Names exist only in hover text and VoiceOver labels (`ComparePage.swift` chips). "1155.KL", "ZS=F" and "SPY" mean nothing to me: not Maybank, soybeans or a fund.
2. **Should fix. "Made more than just holding it" is shown on losses** (panel, compare-4). HOGS.L −23% against −29%, and ZS=F −8% against −22%, carry the dot. Nothing was made; it lost less. "Beat" reads the same way.
3. **Should fix. The luck warning is hidden in the overview.** "5 strategies beat just holding on 3 of 4" is bold and visible, while "some will beat just holding by luck alone" sits behind **?**. It only shows openly once one strategy is opened.
4. **Should fix. VoiceOver can't hear which search result Return will add** (`AddCard`). Arrows move a highlight while focus stays in the text box. There is no announcement, and the rows carry no selected trait.
5. **Should fix. Nothing is announced** when testing starts or moves on, an answer arrives, or a ticker is left out. I found no accessibility announcement anywhere in the app's sources. A VoiceOver user waits in silence and can miss "was left out".
6. **Should fix. Escape during a test leaves the page** (`Model.escape`, `ComparePage` testing). On a ticker's test, Escape means Stop. Here it halts the test and goes back, and pressing Compare again starts a fresh list. Stop has no shortcut of its own.
7. **Idea. In narrow windows, lines are matched to names by colour alone.** Under 600 wide the end tags become a colour key. The thin lines can cross, as red, green and amber do. A dash pattern or tap-to-highlight would help.
8. **Idea, before stage 2. Amber and orange (colours 4 and 6) are nearly identical with deuteranopia** (colour difference 3.6, against 19.6 for normal sight). Orange and red (9.1) and amber (9.6) are close with tritanopia. Also, `Pick.color` gives the sixth ticker the text colour, not orange.
9. **Idea. The chart's in-between values need a mouse.** VoiceOver gets the dates and end values only.
10. **Idea. Strategy rows don't look clickable.** Only VoiceOver is told "Explains it", so a beginner may never find what "Breakout" means.

**Checked and fine**
- **Contrast:** main text is 12.1:1 on cards and secondary text 7.9:1 (5.7:1 on the lighter grey fill). All six line colours are at least 3.8:1. Only the brief dimmed state while reloading drops secondary text to 3.3:1.
- **The four colours in use:** the closest pairs are red and green (13.4, deuteranopia), green and amber (14.4, protanopia) and blue and green (10.2, tritanopia). These are tellable apart, though less easily on thin lines.
- **Colour method:** my own script, using the Machado simulation and CIEDE2000.
- **Reduce Motion:** slides and pushes become fades.
- **Small text:** the notes are 11 pt with good contrast. Some figures can shrink to about 8 pt if space is very tight; I didn't see that in the pictures I opened.

**What works:** each table cell is read as ticker, measure, value and "best in this row"; colour always has a name beside it in the table and pairs; and the **?** texts turn figures into money ("$1,000 of it lost $145 or more"), which is where I actually understood them.

## Second look, after the fixes

**Second look at `053e17d`** (diff plus a sample of the new pictures; app not run, VoiceOver unheard).

1. **Names: fixed.** compare-4 tall and 1280 panel, compare-3 at 418. At 566, SPY's name is cut to "ETF Tr..." (testing-old).
2. **"Made more" on losses: fixed.** New headline, dot note "even if both lost", spoken label.
3. **Luck line: fixed.** Visible under the headline (compare-4 panel).
4. **Search row spoken: fixed in code** (`sayMarked`). On first opening, the default row isn't said until an arrow or a result.
5. **Announcements: partly.** They exist. But "left out" is followed at once by "Testing …" or "Compared …" (`Comparing.test`, `stuck`, `stop`), which may cut it off.
6. **Escape means Stop: fixed** (`Model.escape`).
- **"already in MYR": fixed** (compare-3 418).

**7, 9, 10: not fixed, deferred.** I couldn't find them in `IDEAS.md` or elsewhere in docs outside my review file.
**8: not fixed**, waiting for stage 2.

**New**
- **Should fix:** during a re-test the old answer and Strategies button remain. With the panel open, Escape stops the test and drops the untested tickers instead of closing the panel (`Model.escape` checks testing first).
- **Idea:** a ticker waiting for its test has a disabled pill, but VoiceOver still says "Open its page".

Nothing blocks. The working tree also has uncommitted edits to `Compare.swift` and `CompareTests.swift` (hides the MYR growth row when every ticker is in MYR). They aren't mine and I didn't review them as part of this.
