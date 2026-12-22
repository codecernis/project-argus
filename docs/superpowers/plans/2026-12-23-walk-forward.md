# Walk-forward engine: plan

**Goal:** the [design](../specs/2026-12-23-walk-forward-design.md), built by three agents and one lead. Kyle said to run through to done, so there's no review stop.

**Stack:** Python 3.14, numpy, pandas, scikit-learn, yfinance (all in `uv.lock`), `unittest`. SwiftUI and Swift Charts, built with the Command Line Tools.

## Rules for everyone
- Test first, and watch it fail. No new packages. No network in tests.
- Only touch your own files. Old code to port: `git show main:<path>`, which passed outside checks.
- Plain words in anything Kyle reads: one sentence, no jargon.
- Short code, few comments, no feature that isn't in the design. Commit on your branch; never push.

## Interfaces
```python
# market.py (done)
Market(days: int, cost: float)

# data.py (agent 1)
class NoData(Exception)                      # its text is one plain sentence for Kyle
Prices(ticker, name, kind, currency, frame, notes: list[str], market: Market)   # frozen dataclass; .years -> float, .short -> bool
clean(ticker: str) -> str                    # " nvda " -> "NVDA"; NoData if it can't be a ticker or a safe folder name
folder(ticker: str) -> Path                  # home()/"tickers"/ticker
get(ticker, download=yahoo, now=None) -> Prices
yahoo(ticker) -> tuple[DataFrame, dict]      # columns Open High Low Close Volume Dividends Splits; facts name kind currency timezone
adjust(frame) -> DataFrame                   # Open High Low Close Volume, dividends worked in

# strategy.py (agent 2)
Fitted(model, setting: str = "", promised: float | None = None)     # frozen dataclass
class Strategy: name, description, settings = [None]; id and code are set by the loader (id is the file name)
  .position(prices, setting) -> Series 0..1     .holding(setting) -> str    .cash(setting) -> str    .label(setting) -> str
  .fit(past, rows, market) -> Fitted            .decide(prices, model) -> DataFrame[position, reason]
find(folder=FOLDER) -> tuple[list[Strategy], dict[str, str]]        # sorted by name; errors by file name

# walk.py (agent 2)
walk_forward(prices, strategy, market) -> tuple[DataFrame, list[dict]]   # decisions; windows as in the result file
simulate(prices, position, cost) -> Sim(returns, held, trades)

# score.py (agent 2)
measures(returns, days) -> dict              # risk money annual drop
luck(prices, sim, market) -> float | None

# lookahead.py (agent 2)
leak(prices, strategy, market) -> str | None ; class Planted(Strategy)

# report.py, cli.py (lead)
run(ticker, folder=FOLDER, download=yahoo, now=None, say=print) -> dict
```

## Tasks
| Who | Owns | Proves |
| --- | --- | --- |
| Agent 1 | `data.py`, `tests/test_data.py` | every rule under Prices |
| Agent 2 | `strategy.py`, `walk.py`, `score.py`, `lookahead.py`, `strategies/`, their tests, `tests/made_up.py` | rules, timing, leaks, luck |
| Agent 3 | `app/`, `scripts/` | reads the result file; one screen; Swift tests |
| Lead | `report.py`, `cli.py`, their tests, docs, merging | the design's "Done means" |

Then two fresh agents: one rebuilds the numbers without reading the engine, one tries to break it.

## Review focus
- A ticker with strange characters (`^GSPC`, `GC=F`, `M&M.NS`, `../x`).
- A share with zero prices in its early years, and oil's negative day in April 2020.
- Stopping the app in the middle of a test: no half-written file, no process left.
- A damaged or old-format result file: ignored, not a crash.
- Volume that is always zero (currencies): the forest must not crash or trade on nonsense.
