# Research for the sidebar, 2026-12-25

What the [sidebar design](../../superpowers/specs/2026-12-25-sidebar-design.md) rests on. The scripts here run against tickers already saved on the Mac: `PYTHONPATH=docs/research/2026-12-25-sidebar .venv/bin/python docs/research/2026-12-25-sidebar/holdout.py`.

`mockup-source.html` is the approved mockup without its data, because prices belong to Yahoo. It won't run as it is. The working copy is `spike/sidebar.html` in `~/developer/project/argus-brainstorm`, on Kyle's Mac only.

## 1. Three role-played traders

Sonnet agents used working sliders on real saved results. **They're role-play: they show where the design misleads, not what real people do.** Their stories were checked against logs of every setting they tried.

| Trader | Settings tried | What happened |
| --- | --- | --- |
| Chart trader | 26 | Tuned Tesla until two settings "finally looked good", then would have set alerts and bought on either |
| Long-term investor | 20 | Found a Maybank setting that "beat 99%", read it as a 99% chance of working, and would probably have paused a monthly purchase |
| Rules-based trader | 64 | Checked neighbouring settings and other tickers, and would trade nothing |

- The first two read "best" as "makes the most money". On Tesla the best made 13% a year, against 44% for holding.
- Those two were moved most by "holding" or "in cash" today, and missed it for their own setting.
- All three said the best and worst cards misled them, or barely used them. Kyle has seen this and wants the cards.

## 2. Does tuning last? (`holdout.py`)

Each strategy's best slider setting was picked on every year except the last five, on seven tickers (1155.KL, AAPL, NVDA, TSLA, U11.SI, USO, ^GSPC), then scored on those five.

| | Of 35 |
| --- | --- |
| Beat holding, on return for risk, in the years they were tuned on | 28 |
| Of those 28, still beat it in the last five years | 9 |
| Argus's own tested strategies that beat holding in those five years | 7 |

The tuned setting beat the tested strategy in the last five years 19 times of 35, about a coin toss. So the tested result isn't a better forecast. It's only a fairer record.

## 3. How long strategies hold (`hold.py`)

Same seven tickers, as tested, in calendar days. Holds still open at the end are left out.

| Strategy | Middle | Middle 80% | Trades a year |
| --- | --- | --- | --- |
| Momentum | 7 | 1 to 96 | 12.8 |
| Breakout | 30 | 10 to 126 | 6.5 |
| Buy the dip | 34 | 13 to 82 | 2.8 |
| Moving average cross | 65 | 11 to 328 | 3.9 |
| Steady risk | never fully out | | 26.8 |

## 4. Two new strategies (`monthly_and_quick_dip.py`)

| | Holding | Monthly trend | Quick dip | Moving average cross |
| --- | --- | --- | --- | --- |
| 1155.KL | 0.54 | 0.64 | 0.45 | 0.58 |
| AAPL | 0.64 | 0.56 | 0.25 | 0.58 |
| NVDA | 0.74 | 0.89 | 0.23 | 0.82 |
| TSLA | 0.90 | 0.75 | 0.22 | 0.70 |
| U11.SI | 0.46 | 0.43 | 0.07 | 0.26 |
| USO | -0.04 | 0.01 | 0.02 | 0.12 |
| ^GSPC | 0.42 | 0.55 | 0.27 | 0.45 |

Return for risk. Monthly trend: middle hold 182 days, about 2 trades a year. Quick dip: middle hold 6 days, never above 2.7% a year. **Monthly trend goes in, Quick dip doesn't.**

## 5. Company figures from Yahoo (`probe.py`)

| Ticker | What it showed |
| --- | --- |
| AAPL, NVDA, TSLA | Nearly everything. Four usable yearly statements; a fifth comes back empty. NVDA's past profit per share is already adjusted for its split |
| TSM | **Priced in USD, reports in TWD.** Dividing one by the other gives a P/E of 0.9. Yahoo's own P/E (22.6) looks converted |
| RIVN | Makes a loss: no P/E, spare cash is negative |
| 1155.KL, U11.SI | Banks: no spare cash figure. U11.SI has no sales in its statements either |
| SPY, GLD | Yearly fee and category. SPY has a P/E, GLD doesn't |
| GC=F | Nothing |

About half a second a ticker, plus 0.2 s for statements. The figures weren't compared with company reports.

## 6. What the sources say

**Read** means the page or its abstract was opened. **Snippet** means only a search summary was seen.

| Finding | Source | |
| --- | --- | --- |
| Backtest scores barely predicted later results for 888 strategies (R² under 0.025), and more backtesting went with a bigger gap | [Quantopian study](https://quantpedia.com/quantopians-academic-paper-about-in-vs-out-of-sample-performance-of-trading-alg/) | Read, a summary |
| A "top traded" list made people 14% likelier to trade those stocks (2,430 people, play money) | [Ontario Securities Commission](https://www.osc.ca/en/news-events/news/osc-study-finds-gamification-techniques-influence-retail-investors) | Snippet |
| The standard past-performance warning barely helped, and hurt people with little financial knowledge | [Weiss-Cohen, Newall and Ayton](https://eprints.whiterose.ac.uk/172480) | Snippet |
| Plainer fee names raised correct answers from 1.31 to 2.41 of 5 (1,575 people) | [SEC staff](https://www.sec.gov/files/jargon-mutual-fund-fees.pdf) | Read |
| Moving-average timing's reported results are "highly overstated" once tested fairly with costs | [Zakamulin](https://ideas.repec.org/a/pal/assmgt/v15y2014i4d10.1057_jam.2014.25.html) | Read, abstract |
| Individuals held Singapore shares about 10 months on average, 2007 to 2011 | [MAS](https://www.mas.gov.sg/news/parliamentary-replies/2013/reply-to-parliamentary-question-on-average-holding-period-of-sgx-stocks) | Read |
| Investing a lump sum at once beat spreading it out about two-thirds of the time | [Vanguard](https://corporate.vanguard.com/content/dam/corp/research/pdf/lump_sum_vs_cost_averaging.pdf) | Snippet; the page refused us |

- **Investopedia blocks automated reading, so nothing here covers it.** StockCharts, Fidelity, CFI, Motley Fool and MoneySense were read instead. No strategy page gave good evidence that its strategy works.
- The four profiles and their cut-offs are judgement. No source says which cover the most people, and nothing was found for Malaysia.
- No good data was found on what ordinary traders do after a backtest.
- Left out as repeats: MACD, Supertrend, Ichimoku (moving average cross); Donchian and turtle (breakout). Left out as subjective: candlesticks, Fibonacci, chart patterns. The engine can't do pairs, options, shorting or day trading.
