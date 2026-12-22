# Argus 5: a simple walk-forward engine

Kyle approved this in chat on 2026-12-23: "perfect, fix the Feb version as a rewrite of the entire repo. Loop till completed", then "use multiple agents to build it".

## What it's for
Finding out whether a simple rule beats just holding, on any ticker you type in.

**Beats** means both: a better return for risk than holding after costs, and better than 95% of random timings. A strategy that lost money or never traded is never better.

## Using it
1. Type `NVDA`. Argus downloads its daily prices and checks them.
2. Too little history stops it: "NVDA needs 5 years of daily prices, and has 3.2."
3. Otherwise each strategy learns from 2 years, trades the next 3 months, and rolls forward to today.
4. One screen: each strategy beside just holding, with return, worst drop, and whether it could be luck.

## Not included
Portfolios, news, AI opinions, recommendations, live trading, replay, a catalogue.

## Approaches
| Way | Verdict |
| --- | --- |
| Rewrite in this repo, porting the parts that passed outside checks | **Picked** |
| New repo | Loses the history for no gain |
| Patch February's files | No tests, and the test method itself is wrong |

## February's faults, and what replaces them
| Fault | Now |
| --- | --- |
| Tuned on all of history, then tested on it | Settings are chosen again each quarter, from the past two years only |
| The tuned win and loss levels were never used | One path: what `fit` picks is what `decide` uses |
| Four "on-chain" signals made from price and volume | Gone |
| Traded at the price that triggered the trade | Decides at the close, trades at the next open |
| No tests, no look-ahead check, no luck check | All three |
| Bitcoin only | Any Yahoo ticker with 5 years of daily prices |

The February forest stays as one strategy file, with those faults fixed.

## Parts
Each can be swapped without touching the others.

| File | Job |
| --- | --- |
| `src/argus/data.py` | One ticker's prices: download, check, save |
| `src/argus/strategy.py` | What a strategy is, and how files in `strategies/` are found |
| `src/argus/walk.py` | The walk-forward test |
| `src/argus/score.py` | Return, risk, drop, and luck |
| `src/argus/lookahead.py` | Can a strategy see the future? |
| `src/argus/report.py` | Runs a ticker and writes its result file |
| `src/argus/cli.py` | `argus run`, `list`, `remove`, `check`, `new` |
| `strategies/*.py` | One strategy each |
| `app/` | The Mac window. Reads the result files, runs the commands |

Data lives in `~/Library/Application Support/Argus/tickers/<TICKER>/`: `prices.csv`, `info.json`, `result.json`. `tickers/index.json` lists them. `ARGUS_HOME` moves it. The old version's `prices/` and `results/` there are left alone.

## Prices
- **Finished days only:** a day counts once the date at the exchange has moved on.
- **One rule for bad data:** history starts after the last unusable day, and the notes say so. Unusable: a price that is zero or negative; a dividend that is negative or over half the price; a jump of more than 10 times either way with no split; the first day after a gap of over 15 days (that day itself is kept).
- Days with a missing price are left out, and counted. Yahoo can take a day to fill in the newest close.
- A day with no volume whose price is over 1.5 times off the last traded one, either way, is left out and counted. Only for tickers that usually have volume.
- A price that doubles or halves in a day (10% for a currency) with no split is mentioned as a possible mistake.
- A high or low that doesn't fit the open and close is widened, and counted in the notes if it was out by over 0.01%.
- Fewer than 5 years left after that is refused. Under 10 years carries a short-history warning.
- If the newest price is over 15 days old, or 20% of opens only repeat the last close, a note says so.
- A dividend on a day left out is paid on the next day kept.
- A later download missing old days is not used, unless it is over 15 days newer than the saved copy. One that changes old closes by over 0.5%, after allowing for splits, is used, and the notes say how many.
- No network: the saved copy is used, and the notes say so.
- Costs, one way, are guesses: fund 3 bp, share 5, crypto 15, future 3, currency 3, index 3, anything else 5.
- An index can't be bought: say so in a note. A future's price jumps between contracts: say so.

## The result file
```json
{"format": 1, "ticker": "SPY", "name": "SPDR S&P 500 ETF", "kind": "ETF", "currency": "USD",
 "days": 252, "cost": 3.0, "years": 33.9, "short": false, "notes": ["..."],
 "from": "1995-01-30", "through": "2026-12-22", "ran": "2026-12-23T01:00:00+00:00",
 "dates": ["1995-01-30"],
 "hold": {"balance": [1.0], "measures": {"risk": 0.6, "money": 26.0, "annual": 0.1, "drop": -0.55}},
 "strategies": [{"id": "momentum", "name": "Momentum", "description": "...",
   "balance": [1.0], "held": [1.0],
   "measures": {"risk": 0.6, "money": 7.2, "annual": 0.07, "drop": -0.3, "invested": 0.78, "trades": 330},
   "luck": 0.56, "promised": 1.1, "verdict": "no better",
   "now": {"decided": "2026-12-22", "position": 1.0, "reason": "Holding: ..."},
   "windows": [{"learned_from": "1993-01-29", "from": "1995-01-27", "to": "1995-04-27", "setting": "126 days", "promised": 1.4}]}],
 "failed": {"broken_one": "what went wrong"}}
```
- `dates`, every `balance` and every `held` have the same length. `balance[i]` is the money at the open of `dates[i]`, starting from 1.
- `luck`: the share of random timings beaten, or null if it never changes its mind. `promised`: the average return for risk of the chosen setting while learning, or null.
- `verdict`: `beats`, `maybe luck` (better than holding, but luck is null or 0.95 or less), or `no better`.
- `money`, `annual`, `drop`, `invested` are fractions.

`index.json`: `{"tickers": [{"ticker", "name", "through", "years", "short", "beats": 0}], "tally": {"tested": 66, "lucky": 3, "expected": 3.3}}`. `tested` counts results with a luck score, `lucky` those above 0.95, `expected` is 5% of `tested`.

## Done means
1. The same prices give the same results.
2. No strategy sees the future, and a planted cheat is caught.
3. Real tickers of every kind run: shares, funds, crypto, futures, currencies, an index, a foreign share.
4. Too little history, a wrong ticker and no network each give one plain sentence.
5. A strategy is one new file.
6. The numbers match a separate rebuild.
7. The app is looked at on screen, wide and narrow, with results, with none, and with an error.
