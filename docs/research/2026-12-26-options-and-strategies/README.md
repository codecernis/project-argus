# Research: more strategies, and what option traders look at

26 December 2026. Two Sonnet agents, plus checks by the main session. Most papers were read as abstracts, not in full.

## Strategies

Eight new rules, fixed in [PLAN.txt](strategies/PLAN.txt) before any was run, went through Argus's own test on the 13 saved tickers. All passed the look-ahead check. Counts are tickers out of 13, recounted from [results.csv](results.csv).

| Strategy | Better for the risk, and made money | Made more than holding | Beat 95% of random timings | Trades a year |
|---|---|---|---|---|
| Average of five | 10 | 5 | 5 | 20 |
| Trend with steady risk | 7 | 5 | 3 | 26 |
| Winter only | 4 | 5 | 2 | 2 |
| Turn of month | 3 | 3 | 4 | 24 |
| Weak close | 2 | 2 | 4 | 79 |
| Busy day | 2 | 3 | 0 | 7 |
| Weekly reversal | 2 | 4 | 1 | 38 |
| Dip in an uptrend | 0 | 3 | 2 | 10 |
| *Monthly trend, already designed* | 6 | 6 | 4 | 2 |
| *Steady risk, best of today's five* | 8 | 4 | 2 | 29 |

- **Average of five** holds the average of today's five rules at middle settings. It's a blend, not a new idea. Middle worst drop 39%, against 82% for holding.
- **Winter only** holds November to April. [In 81 of 108 markets](https://rpc.cfainstitute.org/blogs/enterprising-investor/2012/the-halloween-indicator-a-stock-market-anomaly-that-is-stronger-than-ever). Against: [two crash months explain it in the US](https://econpapers.repec.org/RePEc:ejw:journl:v:1:y:2004:i:1:p:29-46).
- **Turn of month** holds the last few and first few trading days. [Strong from 1926 to 2005](https://ideas.repec.org/a/taf/ufajxx/v64y2008i2p49-64.html). Against: [gone after 2001](https://ideas.repec.org/a/eee/finlet/v71y2025ics1544612324014909.html).
- **Turned down:** Weak close and Weekly reversal trade too much and did badly. Busy day and Dip in an uptrend have little support for one ticker. Trend with steady risk repeats what's there: 0.72 to 0.77 correlated with the trend rules and Steady risk.
- **How alike they are** is in [correlations.csv](correlations.csv). Turn of month is the most different of the three.

**More strategies means more lucky winners.** With five, there's about a 23% chance that at least one beats 95% of random timings on a ticker by luck. With nine it's 37%, and with a bar of 99% it's 9%. (That treats strategies as unrelated. They aren't, so these are rough.) Over the 13 tickers, nine strategies pass 95% 23 times, against about 6 by luck, and 99% 7 times, against about 1.

## Options

**Yahoo has option prices for US shares, funds and `^SPX` only.** Maybank, UOB, Shell, Bitcoin, gold futures and `^GSPC` returned none, and nor did nine other foreign shares the agent tried. A chain takes under a second.

**Yahoo's implied volatility can't be used.** Worked out from the middle of the buying and selling price for 29 January ([greeks.py](greeks.py)):

| | From the call | From the put | Yahoo, call | Yahoo, put | Gap between buying and selling |
|---|---|---|---|---|---|
| AAPL | 22.7% | 22.8% | 25.1% | 21.8% | 6% |
| NVDA | 46.5% | 46.5% | 48.5% | 45.5% | 2 to 3% |
| TSLA | 42.1% | 42.4% | 44.7% | 41.3% | 4 to 5% |
| MP | 59.4% | 73.7% | 60.9% | 71.8% | 44 to 56% |

The call and the put should agree, and do when an option is easy to trade. MP shows what happens when it isn't. Some quotes are also crossed (the buying price above the selling one) or zero.

**Worth having:** gap between buying and selling, volume, open interest, break-even, implied volatility, that against how much the price really moved, expected move, delta, theta, vega, gamma, chance of profit, results and dividends before expiry, skew, volatility by expiry, put/call ratio.

**IV rank needs a year of history,** which Yahoo doesn't have. Argus can save one figure a day from now on. Yahoo does carry ready-made indexes for Apple, Amazon, Google, Goldman Sachs and IBM (`^VXAPL` and so on).

**Left out:** max pain (no evidence found that it predicts one share's price), gamma exposure (needs to know what dealers hold, which nobody publishes), rho and the second-order Greeks.

**Sources:** [liquidity](https://www.tastylive.com/concepts-strategies/options-liquidity), [chain metrics](https://robinhood.com/us/en/support/articles/options-chain-metrics), [Yahoo's volatility fault](https://31416.org/blog/post/yahoo-finance-implied-volatility/), [implied against real volatility](https://econpapers.repec.org/RePEc:eee:jfinec:v:94:y:2009:i:2:p:310-326), [expected move](https://www.tastylive.com/definitions/calculating-expected-move), [the Greeks](https://en.wikipedia.org/wiki/Greeks_(finance)), [results](https://marketchameleon.com/Learn/stock-earnings-implied-moves), [dividends and early assignment](https://www.fidelity.com/learning-center/investment-products/options/dividends-options-assignment-risk), [IV rank](https://tastytrade.com/learn/platforms-and-tools/research/what-is-iv-rank/), [skew](https://ideas.repec.org/a/cup/jfinqa/v45y2010i03p641-662_00.html), [put/call](https://users.nber.org/~confer/2003/aps03/pan.pdf), [gamma exposure](https://www.cboe.com/insights/posts/volatility-insights-evaluating-the-market-impact-of-spx-0-dte-options/).

**Not checked:** prices while the US market is open, and what real option traders say. No trader forum was read. Kyle's friends are the better source.
