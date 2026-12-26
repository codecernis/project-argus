# Argus 5.3 and 5.4: a sidebar that explains the stock and the strategies

> **Changed on 2026-12-25 by [5.5](2026-12-25-roomier-design.md):** the sidebar is gone. What this page calls 5.4 (cards, filter, sliders, tags) is now 5.6, and goes on the Strategies tab, whose list sits beside the chart. Rework its placement before planning it.

Status: **waiting for Kyle's approval.** Nothing built. Evidence is in the [research](../../research/2026-12-25-sidebar/README.md). It changes the result page of the [5.1 window](2026-12-23-search-and-price-design.md). Search, waiting and how strategies are tested stay as they are.

## Why

A few traders liked Argus and asked for a sidebar with every strategy, sliders to adjust them, and the best and worst at the top. Kyle then asked that it hold what someone needs to decide whether a stock is worth buying, explained for people new to this.

**In one sentence:** someone who has never bought a share can look one up and say what they'd be buying, what could go wrong, and why they'd buy or pass.

**The key phrase is "worth buying".** Argus doesn't answer it. It gives the facts, in plain words, so the reader can. So there's no score, no "buy" and no advice.

## Using it

Aina is thinking about Apple, for the long run. She opens it and picks "Over 5 years". The sidebar says what Apple is, that sales grew 15%, that she'd pay $38 for each $1 of yearly profit, and that its worst fall ever was 82%. She points at the purple line on the chart, clicks it, and reads what Steady risk does and that it made less than holding. She drags its slider, and sees her version did no better in the last five years. She goes back, types `drop<40`, and one strategy is left. She decides to buy a little each month, and can say why.

![The stock tab](../../research/2026-12-25-sidebar/stock.jpg)
![The Strategies tab, expanded](../../research/2026-12-25-sidebar/strategies.jpg)
![One strategy open](../../research/2026-12-25-sidebar/one-strategy.jpg)

These are pictures of the mockup Kyle used. Its [source](../../research/2026-12-25-sidebar/mockup-source.html) holds the approved wording, filter rules and tag placement: **copy the words from there** unless this page says otherwise.

## Decided by Kyle

- A sidebar right of the chart. A button expands it to half the window.
- Four cards (best two, worst two), then a ranked list of every strategy with a search bar above it.
- The list is plain. Selecting a strategy moves its title to the top of the sidebar and opens the full explanation, with sliders.
- The search bar takes sums such as `>20` or `20<` and filters by itself.
- Room at the right of the chart, with a tag at the end of each line. Clicking a line opens that strategy in the sidebar.
- YTD, 1Y, 5Y and Max. No intraday prices now, but don't rule them out.
- Profiles are rough guides to which metrics someone cares about.
- One strategy, all or none on the chart (5.1).

Everything else here is the builder's call. The ones most worth checking are at the end.

## Not in it

A score or advice. Alerts or a watchlist. Saved slider settings. Combining strategies. Searching the whole market by numbers. Filtering tested tickers (goes in `IDEAS.md`). Analyst targets and news. Intraday prices. Quick dip, MACD, Supertrend, Ichimoku and chart patterns.

**It has failed, even if it runs, if** a beginner reads "best" as "makes the most", takes a slider result for a forecast, or sees a number nobody can explain.

## The window

| Part | Rule |
| --- | --- |
| Sidebar | Always there. 380 points wide, or half the window when expanded, though the chart's side never goes under 480 points. So at the smallest window, 900 by 640, expanding adds little. It has to work there both ways |
| Tabs | **The stock** (first) and **Strategies** |
| "How long might you hold it?" | Weeks, Months, 1–5 years, Over 5 years. Starts at Months, then remembers the last choice |
| Under the chart | The small charts, the overall block and the "about" card go. Warnings about the data stay above the chart, and strategies that failed are listed under the ranked list |
| Escape | Closes an open strategy first. Otherwise goes back to search |

### The chart

- **Ranges:** YTD starts at the last close of the year before. 1Y and 5Y start on the same date, or the next trading day. Starts at 5Y. The heading gives the change over the range, dividends included. On Max it's how many times the first price.
- **Lines:** the price, and each strategy starting at the price on the first day shown, or on the first day it was tested if that's later. A line above the price made more than holding over that range, near enough: the price goes close to close, while strategies trade at the open and pay costs. On today's saved results 7 of 180 line ends fell on the wrong side, all close calls. The app never states a result from the lines; the table, which compares like with like, is the exact one. Still a log scale.
- **Tags:** each line ends in one, joined by a thin line and moved apart when crowded, never overlapping. They replace a colour key.
- **Pointing** within 8 points of a line brightens it and its tag, fades the rest, and shows the date and values.
- **Clicking** a strategy's line or tag opens it, from either tab. Clicking the price goes to The stock. Tags can be reached by keyboard and VoiceOver.
- **One open:** only it, the price, and "Yours" (dashed) once a slider moves.
- **Hide strategies** leaves the price. Opening a strategy shows that one anyway.
- A filter hides the lines that don't match, only while the Strategies tab is open.

## The stock tab

Questions as headings, each with a short answer beside it, opening to its metrics. The first two start open. Each metric has its proper name, the number, a sentence using this stock's own figures, and "How to read this": what to compare it with and when it misleads. 60 words at most.

| Question | Metric | How it's worked out | When it can't be |
| --- | --- | --- | --- |
| **What's it doing lately?** | Trend | Last close against its 50 and 200-day averages. Within 1% is "about level with" | |
| | Typical daily move | Average size of a day's change, last 20 days and past year, as money on 1,000 | |
| | Trading volume | Last 5 days against the 60 before. Over 115% is busier, under 85% quieter | Left out if the 60 days have none |
| | Place in its year | Where the close sits between the year's lowest and highest closes | |
| **What is it?** | Business, size | Yahoo's sector, industry and market value | Funds: category. Others: its type only |
| **Is the business healthy?** | Sales growth | Last full year against the one before, with the two years before that | Left out with fewer than two years |
| | Profit margin | Last full year's profit over sales | A loss: "It lost X cents for every 1 it sold" |
| | Profit each year | The last four full years | |
| | Debt | Months of spare cash to repay it. Over 24, in years | Spare cash zero or less: say it spends more than it brings in. Banks: say debt is their business, and skip it |
| **Is it expensive?** | P/E | Yahoo's trailing P/E | A loss: "No number, because it made a loss" |
| | Its own past | Close at each year-end over that year's diluted profit per share | **Only when it reports in the currency it's priced in.** Loss years say "loss" |
| **How rough is the ride?** *(follows the range)* | Worst drop | Deepest fall from a high, with both dates, as money on 1,000 | |
| | Time to recover | From that high until it got back there | "Not yet" |
| | Yearly swing | Yearly volatility of daily changes | |
| | Worst ever | The worst drop and recovery over the whole history. Shown whenever the range isn't Max | |
| **Does it pay me?** | Dividend, share of profit paid | From Yahoo | Zero: "It doesn't pay one" |
| | Yearly fee | Funds only, as money on 1,000 | |
| **What's coming?** | Next results | Yahoo's date, marked as an estimate when it is | Past or missing: "Yahoo has no date" |

- A metric with no figure is left out. A question with no metrics is left out. Crypto, currencies, commodities and indexes get "lately", "what is it" and "ride".
- Days in a year, month (a twelfth) and so on follow the market: 252 or 365.
- Money uses the ticker's own currency. Company totals use the currency it reports in.
- The foot says it isn't advice, and that Yahoo's figures weren't checked against the company's reports.

**What each choice changes.** Nothing is hidden. The list below is the order of the questions.

| Choice | Meant for | Order |
| --- | --- | --- |
| Weeks | 2 days to 2 months | lately, coming, ride, what, healthy, expensive, pay |
| Months | 2 months to 1 year | lately, ride, healthy, coming, what, expensive, pay |
| 1–5 years | 1 to 5 years | what, healthy, expensive, ride, pay, coming, lately |
| Over 5 years | 5 years and up | what, healthy, expensive, ride, pay, coming, lately |

"1–5 years" and "Over 5 years" differ in the Strategies tab, where the second puts the monthly plan first.

## The Strategies tab

From the top:
1. **One line of truth:** "None made more than just holding. 2 of 6 gave a smoother ride for the return." **Smoother counts only what the engine's `verdict` doesn't call "no better",** so never one that lost money or didn't trade. Then the test's years, and "Ranked by smoothness for the return, not by money made".
2. **Just holding,** the one to beat.
3. **Four cards:** Best, 2nd best, 2nd worst, Worst, each with yearly return and worst drop. With fewer than four strategies, no cards.
4. **Search bar,** example filters to click, and a line saying in words what's shown.
5. **The list:** rank, colour, name and yearly return. While filtering, the figures filtered on instead.
6. **Buy a bit every month.** For "Over 5 years" it comes second, after the line of truth.

Ranking is the engine's return for risk over the whole test. The range, sliders and filters never change it.

### One strategy

Back button and title at the top, then: what it does, the rule with the slider's numbers in it, works when, struggles when, the sliders, how it did here, could it be luck, what "Tested" means, and its place in the list. What it does, the rule and both "whens" take 90 words at most.

**How it did** compares Just holding, Tested and, once a slider moves, Yours: made a year, worst drop, last 5 years a year, and right now (In, Out, or a share for Steady risk). If the test covers less than five years, the third row goes.

**Under Yours,** always: how many settings have been tried on this ticker since it was opened, whether this one beat holding overall and in the last five years, and that it was picked knowing how things turned out. Yours never gets a verdict, a luck score or a rank.

**Could it be luck?** The mockup missed this, and today's page has it. For Tested only: "Its timing beat 99% of random tries. That isn't a 99% chance it works." Without a score, say why. The engine's verdict sits here in words: "no better than holding", "better, but could be luck" or "better, and unlikely to be luck", so the sidebar and the search page never disagree.

### Sliders

| Strategy | Slider | From, to, step | Weeks | Months | 1–5 years | Over 5 |
| --- | --- | --- | --- | --- | --- | --- |
| Breakout | Days for the high | 10, 200, 5 | 20 | 55 | 100 | 200 |
| | Days for the low | 5, 100, 5 | 10 | 20 | 50 | 100 |
| Buy the dip | How low RSI must go | 15, 45, 1 | 35 | 30 | 25 | 25 |
| Momentum | Days to look back | 10, 300, 1 | 21 | 63 | 126 | 252 |
| Moving average cross | Short average | 5, 100, 5 | 10 | 20 | 50 | 50 |
| | Long average | 20, 300, 10 | 50 | 100 | 200 | 200 |
| Steady risk | Yearly swing, % | 5, 50, 1 | 20 | 20 | 15 | 15 |
| Monthly trend | Months in the average | 6, 12, 1 | 6 | 8 | 10 | 10 |

- The last four columns are where sliders start. Changing the holding time puts them back there and clears Yours.
- The short average stays below the long one, and the low's days never exceed the high's: moving one pushes the other.
- "Suits your holding time" appears in "its place in the list": Breakout, Buy the dip and Momentum for Weeks; Breakout and Moving average cross for Months; Monthly trend for 1–5 years; Monthly trend and Steady risk for Over 5.

### The filter

Text is matched against the name and what the strategy does. Several parts must all be true.

| Typed | Means |
| --- | --- |
| `>14`, `> 14%`, `14<` | Made more than 14% a year. No name means yearly return, and `20<` reads as "20 is less than it" |
| `return`, `drop`, `recent`, `trades` | Yearly return; worst drop as a positive size; yearly return over the last 5 years; trades a year |
| `>` `<` `>=` `<=` `=` (also `≥` `≤`) | |
| `10<return<16` | Between |
| `>14 drop<70`, with a space, comma or "and" | Both |
| `>holding`, `drop<holding` | Against just holding |
| `drop<-70` | The same as `drop>70`: a minus is read the way drops are shown |
| `breakout >10` | A strategy's name, then a number |

- **It compares the rounded numbers on screen,** so a strategy showing 17% is never "more than 17".
- Half-typed sums filter nothing and ask for the rest. Unknown names and two bare numbers say what's wrong. Neither empties the list.
- No match says so, with what holding did.
- Opening a strategy and coming back keeps the filter. Opening one that the filter hides, from a card, clears it.

### New strategies

- **Monthly trend.** On the first trading day of a month, hold if the close is above its average of the last 10 months, otherwise cash until the next month. The setting stays at 10: two years hold too few trades to choose from. A month is 21 days, or 30 for markets open all week. It takes the sixth line colour, after checking all six against each other for colour blindness.
- **Buy a bit every month.** Not a strategy file, and never ranked, because it adds money. The same amount at the open of each month's first trading day, less the usual cost. Two sliders: 50 to 1,000 a month in steps of 50 (starts at 200), and 1 to 30 years (starts at 10), up to the history there is. Shows money put in, what it's worth now, and the lowest it got against what was put in. Ends with a reminder that you're looking at this one because you know it, and most don't do as well as the famous ones.

## How it's built

### Approaches

The question was where slider results are worked out.

| | Trade-off |
| --- | --- |
| **A. The Python engine answers each move (the builder's pick)** | One engine, so Yours and Tested can't disagree. Measured: 8 to 11 ms for Apple and about 17 ms for 99 years of the S&P 500, plus sending 120 to 265 KB |
| B. Rewrite the strategies in Swift | Nothing to send. But every strategy exists twice, and one you add yourself gets no sliders. The mockup did this in JavaScript |
| C. Work out every setting beforehand | Instant. But hundreds of settings a ticker, and big files |

Kyle left this to the builder. The sidebar's shape was his, from the mockup.

### Engine

- **`argus try`:** a second process that stays open, like `argus serve`: one JSON question per line in, one answer out, only the newest question answered. It's separate because a search can wait a second on Yahoo. Started when a strategy or the monthly plan is first shown, stopped with the app.
  - A setting: ticker, strategy and values in; balance, yearly return, worst drop, last five years, position today out.
  - The monthly plan: ticker and years in; the results for 1 a month out, which the app multiplies.
  - It uses the saved prices and never downloads. If they no longer end on the day the result does, it says to test again.
- **Strategy files** describe themselves: what it does, works when, struggles when, the rule for a setting, and sliders with their starts. All but the first are optional: a strategy without sliders still loads and simply has none. `argus new` writes them in.
- **Company figures** are fetched during a test and saved as `facts.json` beside the prices. No figures never stops a test: the last copy is used and its date shown, or the questions are left out.
- **`result.json` becomes format 3,** adding the "lately" and per-range "ride" numbers, trades a year, the last five years for each strategy and holding, and the figures. 5.4 makes it format 4, with Monthly trend. Older formats stay listed and are tested again when opened, as 5.0's were.
- **Results of the current format open at once, however old,** with "Test again" as today. The sidebar's first line then gives the date: "As of 24 December". From a week old it's a warning, and "right now" becomes "on 24 December". A results date that has passed counts as missing.
- Every number comes from the engine. The app only picks, rounds and words them.
- Dates stay as text and ranges as one list, so intraday could come later. Nothing else is done for it.

### App

- The filter is its own file in `ArgusCore`, tested without a window. So are the range starts and tag placement.
- `Detail.swift` is replaced. `LineChart` gains ranges, tags and clicking.
- Works with the Command Line Tools only, as now.

## Build order

Two versions, each usable by itself. **Stop for Kyle after each.**

1. **5.3, the stock.** Sidebar, The stock tab, holding time, date ranges, company figures. The Strategies tab holds what's under the chart today, moved over: the line of truth, Just holding, then the five strategies as plain rows. Choosing a row shows its line and today's small chart and description beneath the list. The overall block, the row of small charts and the "about" card go. The line of truth replaces "Best: Breakout", which two of three role-played traders read as "makes the most money".
2. **5.4, the strategies.** Cards, filter, one strategy's own page, sliders, tags and clicking, Monthly trend, the monthly plan. The small charts go.

## Done means

**5.3**
1. AAPL, NVDA, 1155.KL, U11.SI, TSM, RIVN, SPY, GLD, BTC-USD, GC=F, EURUSD=X and ^GSPC each show only what they should. TSM shows no past P/E, RIVN no P/E, and the banks no debt figure.
2. "Lately" and "ride" numbers match a separate calculation on three tickers, for every range.
3. With Yahoo's company figures failing, a test still finishes.
4. The five strategies' numbers are the same as in 5.2.

**5.4**

5. For every strategy, a slider set to one of its tested settings gives exactly what the engine's own `simulate` gives.
6. From letting go of a slider to the new line: under 0.1 s on Apple, under 0.25 s on ^GSPC. Measured in the app.
7. Every filter in the table above has a test, and so do half-typed and nonsense ones.
8. Every line and tag opens the right strategy, from both tabs. No tags overlap on 12 tickers and all four ranges.
9. `argus check` passes with Monthly trend, and the planted cheat is still caught.
10. The monthly plan matches a separate calculation on three tickers.

**Both**

11. Looked at in light of the mockup, at 900 by 640 and 1280 by 860, narrow and expanded. Keyboard only, start to finish.
12. Every explanation is within its word limit and uses no unexplained term. A subagent playing a complete beginner reads both tabs and says back what each number means; what it gets wrong is reworded.
13. Kyle: show it to one of the traders. Can they say why they'd buy or pass?

## Left to the builder

File layout, field names, animation, exact spacing, how money is abbreviated, and wording for cases the mockup doesn't cover, within the word limits.

## The builder's calls worth checking

1. **"Worth buying" is never answered,** only informed.
2. **Best and worst are by smoothness for the return,** as today. On Apple, the best card made less than the second best.
3. **`20<` means more than 20.**
4. **The date range doesn't re-rank strategies.** Over a few months that would mostly reward luck.
5. **The holding time starts at Months,** which is where Argus's strategies mostly sit.
6. **Two versions,** the stock first, because it's what you asked about most and it stands alone.
7. **Old results aren't refreshed by themselves.** They say how old they are, and you press Test again.
