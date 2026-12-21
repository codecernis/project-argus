# Argus Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Steps use checkbox syntax. Kyle approved planning and building this step together on 2026-12-21, so there is no separate plan review.

**Goal:** `argus refresh`, `run`, `check` and `new` work on all 11 assets with buy and hold and moving average cross.

**Architecture:** A Python package reads Yahoo prices into dated, fingerprinted sets, tests each strategy file with one walk-forward core, and writes one JSON file per asset for the app. Strategies are files in `strategies/`, found by scanning the folder.

**Tech stack:** Python 3.14, numpy, pandas, yfinance, locked by uv. Tests use the standard library's `unittest`, so no test tool is added. scikit-learn waits for step 2.

**Spec:** `docs/superpowers/specs/2026-12-21-argus-strategy-pokedex-design.md`

## Global constraints

- Train on 2 years, trade 3 months, up to 300 earlier days for warm-up. Funds 252 days a year, Bitcoin 365.
- Decide at the close, trade at the next open. Position 0 to 1. Changes under 0.05 skipped, except to zero. Cash earns nothing.
- One-way costs in basis points: SPY QQQ 2; IWM EFA TLT GLD 3; EEM 4; SLV USO 6; DBC 8; BTC-USD 15.
- Data lives in `~/Library/Application Support/Argus/`, or `ARGUS_HOME` when set. Tests always set it. No price data in the repo.
- Files the app reads are written under a temporary name, then swapped in.

## Files

| File | Job |
|---|---|
| `src/argus/assets.py` | the 11 assets, their calendars and costs |
| `src/argus/prices.py` | download, closed days, checks, dividend adjustment, saved sets |
| `src/argus/walk.py` | walk-forward, trading simulation, measures |
| `src/argus/strategy.py` | what a strategy is; finding and checking strategy files |
| `src/argus/results.py` | testing assets in parallel and writing the files |
| `src/argus/lookahead.py` | the scrambled-future test |
| `src/argus/cli.py` | the four commands |
| `strategies/*.py` | one strategy each |
| `tests/test_*.py` | one per module |

## Review focus

1. Refreshing while New York is open: today's row must not be saved. (Task 1)
2. First ever run with no prices, or one asset that has never downloaded: a plain message, and the other assets still work. (Tasks 1, 4)
3. A strategy file with a typo, or one that returns gaps or 1.5: named and skipped, others still run. (Tasks 3, 4)
4. `run --strategy X` after prices changed: must not mix results from two price sets. (Task 4)
5. A run killed halfway: the old result file is still whole. (Task 4)

### Task 1: Prices

**Interfaces, produces:** `Asset(ticker, name, days, cost)`, `ASSETS: dict[str, Asset]`, `home() -> Path`; `closed(df, asset, now) -> df`; `problems(new, old) -> list[str]`; `adjust(df) -> df` (Open High Low Close Volume); `refresh(download, now, accept=()) -> Report(problems: dict, changed: bool)`; `latest() -> PriceSet | None` with `.fingerprint`, `.through`, `.problems`, `.load(ticker)`.

- [ ] Tests, then code, for: a row for today dropped at 15:00 New York and kept at 18:00; Bitcoin's current UTC day dropped; each refusal in the spec has its own test (duplicate day, missing price, zero price, high below close, low above open, fewer days, 8-day gap, 6 old closes changed by 1%); the same change with a new split passes; 5 changed closes pass; a refused asset keeps its last good file and records the problem; `accept` takes it; a failed download of one asset leaves the others updated; unchanged prices make no new set; only 10 sets kept; `adjust` turns a 1.00 dividend on a 100 close into a 0.99 factor before that day.
- [ ] Commit `feat: prices with checks and a last good copy`

### Task 2: Walk-forward core

**Produces:** `walk_forward(prices, strategy, asset) -> DataFrame[position, reason, setting]`; `simulate(prices, position, cost) -> Sim(returns, held, trades)`; `measures(returns, days) -> dict[risk, money, annual, drop]`.

- [ ] Tests, then code, for: `fit` never receives a row after the decision day; the first decision is on day `2*days`; blocks are `days//4` long; a position decided on day N earns open N+1 to open N+2; holding with no costs equals last open / first open; a 0.04 change is skipped and 0.04 to 0 is not; cost charged on the size of the change; hand-worked measures for returns +10%, -50%, +20%.
- [ ] Commit `feat: walk-forward core`

### Task 3: Strategies

**Produces:** `Strategy` with `id number name kind description settings`, `position(prices, setting) -> Series`, `holding(setting) -> str`, `cash(setting) -> str`, and overridable `fit(past, rows, asset)` and `decide(prices, model)`; `find(folder) -> (list[Strategy], dict[file, error])`.

- [ ] Tests, then code, for: both real strategies found; a file with a syntax error, one with a missing name, and a repeated id are reported by file name while the rest load; files starting `_` ignored; the default `fit` picks the setting with the best past return for risk; a position with a gap or above 1 raises a clear error; moving average cross is in when 10-day is above 50-day.
- [ ] Commit `feat: strategies as single files`

### Task 4: Results and commands

**Produces:** `run(strategy=None, asset=None) -> RunReport`; `results/<TICKER>.json`; `results/index.json`; `check() -> bool`; `main(argv) -> int`.

- [ ] Tests, then code, for: two runs give identical bytes apart from `ran`; a strategy that crashes on one asset is reported and the rest are written; `--strategy` replaces only that entry when prices are unchanged and re-runs all of them when they aren't; a crash while writing leaves the old file; no prices gives exit code 1 and "Run argus refresh first"; `check` passes both strategies and catches a planted leak; `new "Golden cross"` writes `strategies/golden_cross.py` with the next number, which then loads and runs, and refuses to overwrite.
- [ ] Remove the old engine, tag its last commit `v3.3-bitcoin`.
- [ ] Commit `feat: argus commands`

### Task 5: Proof

- [ ] Real refresh and run, timed. Compare moving average cross with the prototype's numbers. Run `argus check`. Turn the network off for a refresh and confirm the last copy is used.
- [ ] Record in `PROOF.md`, `DECISIONS.md`, `docs/STATUS.md`. Commit.
