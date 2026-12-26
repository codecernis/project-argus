# Stage 2, round 1: trader experience

A role-played reviewer (a fresh subagent), word for word.

**Trader review, stage 2**

**What I chose:** NVDA and 1155.KL. The 8-ticker view has no worst drop or price, so it couldn't narrow anything. I dropped MP and TSLA on a saved-data check (worst falls -74% and -67% since June 2022), then read the 6 view. NVDA has big growth (+358% in MYR) but a -64% fall. 1155.KL has the mildest fall (-16%) and barely moves with NVDA (0.11 weekly, from the engine). MU grew more (+720%) but moves more with NVDA (0.51). SPY moves "often" with NVDA (0.72).

**Is the ranking figure right?** Yes. From the saved balances, over 23 Jun 2022 to 24 Dec 2026, all eight typical and just-holding figures match mine (MP +4.4, 1155.KL -2.7, MU -38.4). Raw prices plus dividends agree on holding for 1155.KL (9.9%) and MP (2.8%).

**What I'd check elsewhere:** 1155.KL's +66%. Price alone is +21.7%; with dividends reinvested I get 66.0%, so it matches. The footnote discloses dividends.

**Could it be read as "best stock"?** Yes.

**Findings**

1. **Should fix. Ranking card, header and order.** "Which did the strategies do best on?" tops a list where just holding beat the typical strategy on 7 of 8. The order is almost exactly just-holding growth upside down: MP (+3% a year, loses money) is first and MU (+79%) last. "Doesn't mean it grew the most" is hidden behind **?**. A visible line such as "Holding did better on 7 of 8; high up often means the stock did little" would stop me reading MP as the pick.

2. **Should fix. Ranking dates.** MP alone cuts everyone to 4.5 years, starting near the 2022 low. Without MP it's 14.5 years: MU's typical goes from -38.4 to -11.9, TSLA's from -15.3 to -24.5, and the order shifts. Over the last year alone, most typical strategies beat holding (NVDA +12.0, 9 of 9). The note names MP, but not that the figures depend this much on the window.

3. **Should fix. "Stood out" column and luck line.** These count all tested years (AAPL from 1982), beside figures for 2022 to 2026. AAPL shows "2 of 9" next to -12.7. Only the **?** says so. When ranking by Momentum, it still counts all nine, so I can't tell whether Momentum stood out on that ticker. Put "all years" in the column head.

4. **Should fix. Ranking columns.** "Just holding, a year" mixes MYR, SGD and USD, and only the **?** says "own currency". I compare in ringgit, and the currency line and menu vanish in this view.

5. **Idea. Ranking rows.** Show the worst drop, holding against the typical strategy. That is why I'd use a rule at all: MU -59% held against -42% median strategy; MP -74% against -53%. The ranking makes the rules look purely worse.

6. **Idea. 6 view.** Add a dividend row, or "incl. dividends" on the growth label. Any price chart will show me +22% for Maybank.

**Missing that I'd leave the app for:** today's trend and recent fall (in the 6 view I only have the chart), dividend yield, and bid/ask or my broker's fees and FX spread. The **?** does admit the cost guess and uncounted FX.

**What works:** the 6 view is quick and honest. It shows both currencies, how much the dollar moved, why Maybank's own page differs, and bold marks with no overall winner. The luck line, the 41% stale-open warning and MP's short history are in plain sight. I saw no overlap or cut-off text in the 418 and 1280 pictures.

I didn't view the 566, 900 or 1900 widths, and changed nothing in the repo.

## Second look, after the fixes

**Second look, commit fbfe858**

1. **Holding did better / read as "best stock": fixed.** The bold line is in plain sight: "7 of 8" for Typical and "8 of 8" for Momentum, with the right "beat by most" or "fell short by least" wording. It would stop me reading MP as the pick. MP's row also flags its 6.4 years.
2. **MP setting the window: fixed.** The note says they'd start June 2012 without it, which matches my own run (28 Jun 2012), and that the order could change.
3. **Stood out: fixed.** The column says "all years", and Momentum shows Yes or No (only NVDA says Yes, matching the engine).
4. **Currency in the ranking: fixed.** "In its own currency" is visible, and the unused controls are gone.
5. **Worst drop: not done**, parked in IDEAS.md. That's fine for an idea.
6. **Dividends on the 6 view: fixed.** It shows at 418 and 1280.

**Broken by the fixes:** nothing that blocks or needs fixing.

**One idea:** when ranked by Momentum, the luck line still says 72 tries and "Four did" above a column with one Yes. Adding "Momentum: one of eight" would tie them together.

I looked at 8 at 418, 900 and 1280 (plus 1280 help) and 6 at 418 and 1280, not every width. I changed nothing in the repo.
