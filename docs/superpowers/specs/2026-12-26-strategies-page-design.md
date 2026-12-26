# Argus 5.6: the Strategies page matches the stock page

> **Changed the same day by [one page with a panel](2026-12-26-strategies-panel-design.md):** the tabs and the sliding list are gone. The explanations, sources and keywords below still hold.

Kyle, 2026-12-26: "it needs to match what we have on the general information. We should modernise it, keep the stock chart the same, hide the sidebar with a button on the left that will expand and hover over the main window, upon selecting a strategy the bottom will populate with simple explanations and hyperlinks to sources of the strategy and keywords." Shown the design below, he said: "So one cohesive page? I like it".

**For:** learning what a strategy does and whether it helped this stock, not picking a winner. (An assumed reading. Kyle was asked to correct it and didn't.)

**"Simple", made testable:** no unexplained term, and at most 60 words showing in a card before anything is opened.

## What changes

- **One layout for both tabs.** The chart has the same size and place on each. Only what's below it changes. The side-by-side layout from 5.5 goes.
- **A key under the chart,** on Strategies only: each strategy's symbol, colour and name. Clicking a name chooses it. Without this, hiding the list would leave five unnamed lines.
- **The list hides.** A **Strategies** button at the chart's top left slides it over the page from the left, with today's ranking, bars and wording. Choosing one, clicking outside or Escape closes it. It works over the full chart too.
- **Nothing chosen:** one card with the line of truth ("None made more than just holding…") and what a strategy is.
- **One chosen:** cards in two columns, all open, in the style of the stock questions.

| Card | Holds |
| --- | --- |
| What does it do? | The engine's description, the rule, the setting in use |
| When does it work? | Works when, struggles when |
| How did it do here? | The small chart of the whole test, money and bumps against just holding, worst drop, what the test did last |
| Could it be luck? | Today's luck line |
| Where does it come from? | Two sources: title, who and when, what it found, and a link |

- **Keywords** are underlined. Clicking one opens its meaning in that card, with a link to read more. Links open in the browser.
- **Your own strategies** have no written guide, so they get What does it do?, How did it do here? and Could it be luck?
- **Cautions never hide.** Strategies that failed, and notes about them, show on the page as well as in the list.
- **Escape** closes the list, then the full chart, then the chosen strategy, then the page.

## Not in it

The engine, its numbers and the stock tab's questions. Sliders, the number filter, best and worst cards, line-end tags and new strategies: these were 5.6 and become 5.7. Keeping the list pinned open.

**It has failed, even if it runs, if** the chart moves or changes size between tabs, a line on the chart has no name in sight, a caution shown before is now hidden, or a source doesn't say what Argus says it does.

## Using it

You open Apple and click Strategies. The chart stays put and coloured lines appear, named underneath. You press the Strategies button, compare the bars and click Steady risk. The list closes, its line stays beside the price, and the cards below explain it. You click "volatility", read one sentence, and follow the link. Then you click Breakout under the chart to compare.

## Approaches

| Way | Trade-off |
| --- | --- |
| **List closes when you choose (picked)** | You see the whole chart at once. Comparing rankings means opening it again, but the names under the chart switch without it |
| List stays open until dismissed | Easier browsing, but it covers about a third of the chart, and nearly half in a small window |
| No list, only the names under the chart | Simplest, but the ranking and bars would have nowhere to go |

## The words

"Works" and "struggles" are the wording Kyle approved in the [sidebar mockup](../../research/2026-12-25-sidebar/mockup-source.html). The rest is new.

| Strategy | Rule (keyword in bold) | Works when | Struggles when |
| --- | --- | --- | --- |
| Breakout | A **breakout** here is the highest close in a set number of days. The lowest close in a shorter spell sells it. | A long run starts. It gets in early on and stays while the run lasts. | The price keeps poking out of a range and falling back. Expect many small losses between a few big wins. |
| Buy the dip | **RSI** scores recent rises against falls, from 0 to 100. Buys at a low score, sells above 55. | A sharp fall is a wobble in something that keeps rising. | A fall keeps going. It buys on the way down and has no way to cut a loss. |
| Momentum | **Momentum** here means today's price is above the one a set number of days ago. If not, it sells. | The price climbs, or falls, for months at a time. | The price bounces up and down. It can flip in and out for days. |
| Moving average cross | Each **moving average** is the mean price over its last so many days, so one jumpy day counts for little. | There's a long, steady trend, up or down. | The price zigzags: you buy high and sell low, again and again. It also reacts late. |
| Steady risk | **Volatility** is how much the price swings. Above a set level, the strategy holds less. It never borrows to hold more. | Wild spells come with falls, which they often do. | The price rises wildly, because you own little of it. |

| Keyword | Meaning | Read more |
| --- | --- | --- |
| Breakout | The price moving past a level it had been stuck under or above. | [Wikipedia](https://en.wikipedia.org/wiki/Breakout_(technical_analysis)) |
| RSI | Relative strength index, a 0 to 100 score. Below 30 is usually called oversold: it has fallen hard lately. | [Fidelity](https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/rsi) |
| Momentum | The tendency of rising prices to keep rising, and falling ones to keep falling. | [Wikipedia](https://en.wikipedia.org/wiki/Momentum_(finance)) |
| Moving average | The average of the last so many prices, worked out again each day. It smooths the line, but lags behind it. | [StockCharts](https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/moving-averages-simple-and-exponential) |
| Volatility | How much a price moves around, up or down. | [Wikipedia](https://en.wikipedia.org/wiki/Volatility_(finance)) |
| Worst drop | The deepest fall from a high to the low after it. Elsewhere it's called the maximum drawdown. | [Wikipedia](https://en.wikipedia.org/wiki/Drawdown_(economics)) |
| Test | Running a rule over past prices to see what it would have made. Elsewhere it's called a backtest. | [Wikipedia](https://en.wikipedia.org/wiki/Backtesting) |

## The sources

Checked 2026-12-26. "Abstract" means only that was read. Most strategies get one source in favour and one against.

| Used for | Source | What Argus says it found | Read |
| --- | --- | --- | --- |
| Breakout, Moving average cross | [Brock, Lakonishok and LeBaron, 1992](https://ideas.repec.org/a/bla/jfinan/v47y1992i5p1731-64.html), "Simple Technical Trading Rules" | Tested on the Dow from 1897 to 1986, this kind of rule had strong support. | Abstract |
| Breakout | [Sullivan, Timmermann and White, 1999](https://bashtage.github.io/kevinsheppard.com/files/teaching/mfe/advanced-econometrics/Sullivan_Timmermann_White.pdf), "Data-Snooping, Technical Trading Rule Performance, and the Bootstrap" | Over the next ten years, 1987 to 1996, there was scant evidence such rules were worth anything. | The relevant passages |
| Momentum | [Moskowitz, Ooi and Pedersen, 2012](https://econpapers.repec.org/RePEc:eee:jfinec:v:104:y:2012:i:2:p:228-250), "Time series momentum" | Across 58 futures, returns tended to continue for up to 12 months, then partly reverse. | Abstract |
| Momentum, Moving average cross | [Zakamulin, 2014](https://ideas.repec.org/a/pal/assmgt/v15y2014i4d10.1057_jam.2014.25.html), "The real-life performance of market timing" | Reported results for these rules are highly overstated once costs and hindsight are counted. | Abstract |
| Buy the dip | [Arthur Hill, StockCharts, 2016](https://articles.stockcharts.com/article/articles-arthurhill-2016-07-systemtrader---testing-a-basic-mean-reversion-system---catch-the-knife-or-wait-for-the-bounce-/), "Testing a Basic Mean Reversion System" | One analyst's test on large US shares made money, but the average loss was bigger than the average gain. | Article |
| Buy the dip | [Fidelity](https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/rsi), "Relative Strength Index (RSI)" | The gauge is J. Welles Wilder's. This explains how to read it, not whether buying on it pays. | Page |
| Steady risk | [Moreira and Muir, 2016](https://econpapers.repec.org/RePEc:nbr:nberwo:22208), "Volatility Managed Portfolios" | Taking less risk when prices were wild gave better returns for the risk. | Abstract |
| Steady risk | [Cederburg and others, 2020](https://ideas.repec.org/a/eee/jfinec/v138y2020i1p95-117.html), "On the performance of volatility-managed portfolios" | Across 103 share strategies, doing this didn't reliably beat leaving them alone. | Abstract |

No peer-reviewed study of buying on a low RSI was found, so that card says it rests on one analyst's test. The papers tested their own versions, not Argus's exact rules, and the card says so. Investor.gov, SSRN and NBER refused automated reading, so none is linked.

## Left to the builder

Panel shadow and dimming, exact card symbols, how names wrap when narrow. The builder's calls: the list is 400 points wide, or the window less its margins if that's smaller; all five cards start open.

## Done means

1. The chart's frame is identical on both tabs at 1280 by 860, 900 by 640 and 566 wide.
2. Tests hold the 60-word limit, that every keyword has a meaning and link, and that all five strategies have two sources.
3. Every link opened in a real browser, and the page is the right one.
4. Pictures looked at for a share, a fund and a coin, at all three sizes, with nothing, one strategy and the list open.
5. Driven in the real window: the button, choosing, clicking outside, each Escape, a keyword, a link.
6. All earlier tests pass, and no Python file changes.
