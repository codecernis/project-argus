# Argus 5.5: a roomier ticker page

Kyle, 2026-12-25: "we now need to reduce the overall tightness of the app with better spacing. When selecting a ticker, we don't need to outright show the chart with 80% of the screen. Research how other apps do this and implement best practices but maintain the same design language as we have now". Shown the design below, he chose "Build the scrolling page".

**For:** you open a ticker to judge whether it's worth buying, and the chart should support that instead of crowding it. (An assumed reading. Kyle was asked to correct it and didn't.)

**"Not tight", made testable:** the gap between cards is always larger than the gaps inside them, and nothing is cut off at 900 by 640.

## What was found

Apple's page, in a window of 1280 by 860. Shares are estimated from screenshots.

| | Chart's share of the window | Around it |
| --- | --- | --- |
| Argus 5.4 | about 55% | Questions in a 380-point sidebar |
| [TradingView](https://www.tradingview.com/symbols/NASDAQ-AAPL/) | about 40% | Tabs above, a "Full chart" button |
| [Robinhood](https://robinhood.com/us/en/stocks/AAPL/) | about 25% | Price above, and the page scrolls on |
| [Stock Analysis](https://stockanalysis.com/stocks/aapl/) | about 15% | Key figures beside it, a "Full chart" button |

In 5.4 the figures inside a card were 18 points apart and the cards only 12 apart. [Usual practice](https://cieden.com/book/sub-atomic/spacing/spacing-best-practices) is that the space around a group is at least the space inside it.

## What changes
- **The page:** the ticker, price and tabs stay put. Below them one page scrolls: a short chart, then the questions in two columns, in the same order as before, left to right.
- **The chart:** at most a third of the window. **Full chart** fills the page below the tabs. Escape or the same button brings it back.
- **Strategies:** chart and list side by side, because choosing one changes the lines. The chosen strategy's explanation is under the chart.
- **Spacing, every screen:** 32 at the window's edge, 24 between cards, 20 inside them, 16 between figures. The smallest text goes from 11 to 12.
- **The sidebar and its expand button go.**

## Not in it
The engine and its numbers. Any wording of the questions. Colours, fonts, symbols and pictures. Sliders, cards, the filter and line tags: they were to be 5.5, become 5.6, and move to the Strategies tab.

**It has failed, even if it runs, if** the first two answers aren't in sight when a ticker opens, choosing a strategy changes a chart you can't see, or a caution shown before is now missing.

## Using it
You click Apple. The price, its five-year shape and the start of the first two answers are there without scrolling. You scroll for the rest, with the price still at the top. You press Full chart to study a dip, and Escape to come back. On Strategies you choose Steady risk: its line stays, the others go, and what it does appears under the chart.

## Approaches
| Way | Trade-off |
| --- | --- |
| **One scrolling page (picked)** | The most change, and it removes the sidebar the next version was designed around |
| Keep the sidebar, shorten the chart | Less work, but the questions stay cramped beside empty space |
| A small chart beside the figures, as Stock Analysis does | The most compact, but dense, which is the complaint |

## Done means
1. The chart's panel is at most a third of the window's area when a ticker opens, at 900 by 640 and 1280 by 860. Tested.
2. The spacing order above is tested, and used on every screen.
3. Every kind of screen looked at, at both sizes, on a share, a fund and a currency or coin, and at 851 wide.
4. Driven in the real window: scrolling, Full chart and Escape, both tabs, choosing a strategy.
5. All earlier tests pass, and no Python file changes.
