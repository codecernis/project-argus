# Stage 2, round 1: beginner accessibility

A role-played reviewer (a fresh subagent), word for word.

**What it says to me (written before reading the spec)**
- **Six:** what each one costs, how much it grew (in its own money and in ringgit), and its biggest fall. Bold wins the row.
- **Eight:** some buying-and-selling rules were tried on each company. "+4.4 points" means the rules did 4.4% a year better than buying and keeping it. I didn't know that from "points". "Against holding" is rules minus just keeping. "Stood out 0 of 9" means none of the nine rules did anything special, which I only understood from the **?**.
- **Is the first the best thing to buy?** At first glance, yes: MP is top, under "best". It isn't. MP's typical rule made about 7% a year (3 + 4.4). MU, listed last, made about 41% (79 − 38.4).

**Brief's questions**
- **Words I didn't know:** strategy, points, typical, stood out, random timings, "open only repeats the last close".
- **Did the ? help?** It helped with "against holding" and "typical". It doesn't explain "points" or what a strategy is, and "random timings" is still jargon.
- **Read wrongly:** MP as the pick. "dollar −1%" as a loss on the stock.
- **"Buy this" lines:** none outright. Closest are "Which did the strategies do best on?" over a bold, top-placed MP, and "Which one suits you?" over a bold MU +725%. Both pages say "not advice".

**Findings**
1. **Blocks. Ranking, `CompareRank.swift`.** "High on the list means these rules suited its past. It doesn't mean it grew the most, or that it will do well" is hidden behind the **?**. The first place reads as the best buy, as above. Keep that sentence in sight. The ranking measure is Kyle's decision, so that is for him to weigh.
2. **Should fix. MP's row.** The "only 6.4 years, results are shaky" warning sits at the top of the page, not on the list MP leads, and nothing on its row marks it.
3. **Should fix. "Stood out".** It counts all of each ticker's years (said only in the **?**), but sits under "23 Jun 2022 to 24 Dec 2026". I assumed the same period.
4. **Should fix. Reduce Motion (from code).** `.animation(Motion.glide, value: c.rankedBy)` becomes a 0.15s ease when reduced, so rows should still slide when re-ranked. `Motion.open` (nil when reduced) is the existing fit.
5. **Should fix. VoiceOver (from code).** Going from six to seven announces only "Compared …", not that the chart and prices went. Changing "Rank by" announces nothing about the new order.
6. **Idea. Colour.** Simulated (Machado matrices, CIEDE2000; higher is easier to tell apart), the closest pairs of the six lines are:
   - tritan: NVDA/SPY, 10.2
   - deutan: MU/AAPL, 12.7
   - protan: SPY/MU, 14.4
   - normal vision's closest: 24
   
   Under 600pt wide, the lines are matched to names by colour alone, apart from hovering. The eight-ticker dots always have names beside them.
7. **Idea.** The **?** is announced as "How to read this"; name the ranking. At wide widths it also sits far from the column it explains.

**Contrast and text:** dots are at least 3.5:1 on both backgrounds and grey text is over 7:1. The smallest text is 11pt and readable in the pictures.

**Keyboard and VoiceOver:** the controls are real buttons and menus with labels. Each rank row and table cell reads as a full sentence with its ticker. I did not run the app, so focus order, focus rings and actual speech are unchecked.

**What works:** the luck line is always in sight, the 1155.KL warning sits right on the ranking, names accompany colours, and narrow layouts stack cleanly.

## Second look, after the fixes

**No, I would not take the first as the best to buy now.** The bold line says holding did better on 7 of 8, and that first isn't the best one to own. I read it before reaching MP, at 1280 and 418 wide. **"Blocks" is lifted.**

1. Ranking read as "buy the first": **fixed**.
2. MP's short history: **fixed**, on its row and in its VoiceOver label.
3. "Stood out" years: **fixed**.
4. Reduce Motion: **fixed** (from code: `Motion.open` is nil when reduced).
5. VoiceOver: **fixed** (from code; not heard running).
6. Colour-only line matching under 600pt: **not** changed (idea).
7. "How to read this": **not** changed (idea).

Of the words I didn't know, "points" is now explained. "For the bumps taken" is new jargon (idea: "for how much the price jumped around").

**From the fixes**
- **Idea:** ranked by Momentum, NVDA says "Stood out: Yes" beside −10.7 points. Without the **?**, that looks contradictory, or like a recommendation.
- **Idea:** in that same view, the line above says "Four did" while the column shows one "Yes", because the line counts all nine strategies.
- **Idea:** with one strategy picked, the bold line still says "the strategies fell short by least". It should name the strategy or say "it".

I saw nothing that blocks or needs fixing first. I did not re-check the six-ticker pictures after the column-width change.

**Advice-like lines:** none. The closest is "Stood out: Yes", above.
