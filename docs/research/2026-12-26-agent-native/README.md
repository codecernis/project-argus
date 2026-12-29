# Research: an agent-native Argus

26 December 2026. Four agents, each told to attack the first design. The main session checked the simulation figures against the saved output, and searched for data sources.

**How far to trust it.** Many sites were blocked. **Read** means someone opened the page or code. **Summary** means only a search summary was seen, so check it before quoting. Every statistics paper here is a summary.

## Agent access

- **Two ways in is right.** Playwright's makers say coding agents increasingly favour commands, and MCP suits longer exploring. [Read](https://raw.githubusercontent.com/microsoft/playwright-mcp/main/README.md)
- **MCP's own background tasks aren't widely supported yet,** including by the official Python package. [Read](https://raw.githubusercontent.com/modelcontextprotocol/modelcontextprotocol/main/docs/extensions/client-matrix.mdx), [read](https://raw.githubusercontent.com/modelcontextprotocol/python-sdk/main/docs/migration.md). So slow work has to be an Argus job.
- **Claude Code loads a server's instructions at the start,** cut at 4,096 characters, and warns at answers over 10,000 tokens. [Read](https://code.claude.com/docs/en/mcp)
- **Tools:** few, clear names, short answers, errors with an example that works. [Read through a summariser](https://www.anthropic.com/engineering/writing-tools-for-agents). Examples in the description raised accuracy from 72% to 90% in Anthropic's own test. [Same](https://www.anthropic.com/engineering/advanced-tool-use)
- **Testing with agents:** 20 to 50 tasks, repeated, judged on the outcome. [Same](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- **A leak in the first design:** ordinary tools accepted the exam's hidden tickers. Found separately by three of the four agents.

## Evolving

- Simple loops reportedly matched full evolution systems in three fields. [Summary](https://arxiv.org/abs/2602.16805). AlphaEvolve's own tests say evolution helps. [Summary](https://arxiv.org/abs/2506.13131). So it's unsettled.
- FunSearch shows only two parents at a time. [Read](https://github.com/google-deepmind/funsearch). ShinkaEvolve writes down what worked and what didn't every ten generations. [Read](https://github.com/SakanaAI/ShinkaEvolve)
- RD-Agent feeds its test years back into its loop, by the agent's reading of its code, so its headline returns deserve doubt. [Read](https://github.com/microsoft/RD-Agent)
- Across 888 strategies on Quantopian, past results barely predicted later ones, and more testing meant a bigger letdown. [Summary](https://quantpedia.com/quantopians-academic-paper-about-in-vs-out-of-sample-performance-of-trading-alg/)
- QuantConnect's MCP server is the closest thing that exists. [Read](https://github.com/QuantConnect/mcp-server). No shared family or judge was found in it.
- "Holds on the same days" is a poor test for copies: Turn of month's first two settings matched on 95.4% of made-up days.

## The judge

Made-up markets with nothing to find, 48 tickers, 20 years. Scripts and output are in [judge/](judge/).

| Ideas bred | First design's exam lets through | A reality check at 5% lets through |
|---|---|---|
| 1 | 0.3% | 0% |
| 100 | 2 to 6% | 0 to 0.3% |
| 400 | 3 to 6% | 0% |

The first design promised 0.5% for a first exam. It failed because hidden tickers live through the same history as open ones.

| Real edge (yearly return for risk above holding) | Reality check finds it, after 100 ideas |
|---|---|
| About 0.08 | 14% |
| About 0.21 | 79% |
| About 0.40 | 97% |

| Followed on new prices | 1 year | 3 years | 5 years |
|---|---|---|---|
| Worthless, but still ahead | 45 to 49% | 38 to 41% | 34 to 41% |
| Edge of 0.24, still ahead | 88 to 93% | 95 to 99% | 99 to 100% |
| Edge of 0.24, unlikely to be luck | 37 to 53% | 59 to 81% | 73 to 92% |

- 400 runs a row for hunts (200 for 400 ideas), 600 for the rest. Real markets are messier, so real power is lower.
- Holding less in wild markets passed the first exam's first two conditions 15% of the time in a world where it was worthless. That output wasn't saved; `vol.py` makes it again.
- The full new procedure, with the steady-risk comparison and the extra gates, **has not been simulated.**
- Methods (all summaries): [reality check](https://users.ssc.wisc.edu/~bhansen/718/White2000.pdf), [deflated Sharpe](https://papers.ssrn.com/abstract=2460551), [backtest overfitting](https://papers.ssrn.com/abstract=2326253), [trading protocol](https://papers.ssrn.com/abstract=3275654), [models remembering prices](https://arxiv.org/abs/2504.14765v2), [results after a model's training ended](https://arxiv.org/abs/2510.07920v1).

## The engine

Run on Linux with Python 3.14.6 and 25 years of made-up prices.

| Measured | |
|---|---|
| One full ticker test | 5.6 to 6.5 s |
| One strategy on 32 tickers, one worker | 15 to 29 s, by strategy |
| Rereading 32 results for the list | 0.39 s, on every test |
| One result file | 1.1 MB |
| A single question piped to `argus compare` | Answered 19 times in 40. With a small fix in a copy, 40 in 40 |
| Four threads writing one file | 674 errors in 1,200 writes, because the temporary name is shared |

- The app is safe from the piped question fault, because it keeps the pipe open.
- 14 of 16 Python test files passed. `test_watch` failed because the box runs as root, and one test in `test_outside` because Linux starts workers differently. Swift wasn't available.
- `result.json`, `index.json`, `serve` and `try` have no example shared by the Python and Swift tests.

## Data

| Source | Holds | Checked |
|---|---|---|
| Yahoo, through yfinance | Prices, dividends, splits, today's company figures. For personal use, and it blocks heavy users | Summary, and Argus's own code |
| [SEC](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) | US company accounts. No key, 10 requests a second at most, nightly bulk file | Summary. That each figure has its filing date is from memory, to be confirmed |
| [ALFRED](https://fred.stlouisfed.org/docs/api/fred/fred_vs_alfred.html) | US economic figures as they stood on past dates. Free key | Summary |
| [Kenneth French](https://mba.tuck.dartmouth.edu/pages/faculty/Ken.French/data_library.html) | Daily returns of known effects since 1926 | Summary |
| Dead companies' prices | No solid free source found | Summary |

A throwaway test of keeping it all in one SQLite file is in [store/bench.py](store/bench.py). Results are in the [design](../../superpowers/specs/2026-12-26-data-store-design.md).
