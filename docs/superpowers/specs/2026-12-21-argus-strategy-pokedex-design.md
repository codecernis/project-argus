# Argus: a local pokedex of trading strategies

Status: **approved by Kyle on 2026-12-21.**

## Why

Argus today is one strategy (a random forest) on one asset (Bitcoin), welded into one program that prints tables. Kyle wants one place on his Mac to look up trading strategies, watch each run through history, and compare them fairly. It is a reference, not a trading bot. An entry that says "this doesn't work, and here's why" is a good entry.

A throwaway prototype (forest, three simple rules, a SwiftUI window) was built on 2026-12-21. Kyle is happy with how it looks, so this design is about what Argus does.

## What it does

1. **Keeps prices current.** Opening the app refreshes prices, at most once a day (the day turns at midnight UTC, 8am in Kuala Lumpur, when New York and Bitcoin have both closed), then re-runs the tests. Yesterday's results stay on screen until the new ones are ready.
2. **Shows the catalogue.** A grid of every strategy: number, type, one-line description, and results for the chosen asset. Sort by return for risk, money made or worst drop. Tick up to four and compare them.
3. **Compares.** The prototype's screen: filters, combined chart, one strategy in depth, up to four quarters, replay. With fewer than four ticked, the empty quarters offer "Add a strategy".
4. **Takes new strategies.** Adding one means adding one Python file. It then appears in the app after the next run, with no other file changed.
5. **Says how much could be luck.** Each entry shows how it did against the same trades at random times, and how many strategies have been tried.

## Not in this version

Live trading or broker links. Betting on falls, or borrowing. One pot split across assets. Typing in any ticker. Changing a strategy's settings in the app. Prices within the day. Sharing the app with other people. Docker.

It has failed, even if it runs, if a strategy can see the future, if a result can't be reproduced, or if a losing strategy is quietly hidden.

## Decided by Kyle

- SwiftUI app and Python engine. Results are saved files the app reads.
- Assets: big ETFs and commodities, one price a day. Keeping Bitcoin was Claude's suggestion; he saw it in the prototype and didn't object.
- Rank by any of the three measures. No blended score.
- Main screen layout as in the prototype.
- Strategy settings change only through Claude, at Kyle's request, never in the app. Each change is logged in `DECISIONS.md` with its reason written before the new result is seen, and the old result kept beside the new one.

## Approaches considered

| | Trade-off |
|---|---|
| **Saved files between engine and app (chosen)** | Instant replay, nothing running in the background, same split as Asteria. A new result means waiting for a run. |
| Always-on Python service | Better for constant tweaking. It can crash, hang or fall out of step. |
| Python inside the app | One program. Hardest to build and update, and a Python crash takes the app down. |

## The engine

```text
prices -> strategy -> position -> costs -> results -> app
          '------- walk-forward core -------'
```

A Python package, `argus`, with versions locked by `uv`. Commands:

| Command | Does |
|---|---|
| `argus refresh` | Download, check and save prices |
| `argus run [--strategy ID] [--asset ID]` | Test strategies and save results. No options means all |
| `argus check` | Run the look-ahead test and the strategy file checks |
| `argus new NAME` | Write a starter strategy file |

**Prices.** Yahoo, through `yfinance`, behind one small function so the source can be swapped.
- Download the full history every time, because a split changes old prices.
- Use closed days only. Funds: up to the last finished New York session. Bitcoin: up to the last finished UTC day.
- Keep plain prices and dividends, and adjust for dividends ourselves. Yahoo's adjusted closes change by about a millionth between identical requests.
- Reject a download with duplicate days, missing or non-positive prices, a high below the open or close, a low above them, fewer days than last time, a date gap of over 7 days, a missing, negative or absurd dividend, a dividend that has vanished, or old closes that changed without a split to explain it (more than 5 by over 0.5%, or any by over 20%). The newest 5 days are exempt, so a wrong latest price can be put right. The last good copy stays in use, and the app names the asset and the date it is stuck at. One bad asset doesn't block the others.
- Yahoo does correct old prices sometimes. Smaller changes are accepted and logged. `argus refresh --accept ASSET` takes a rejected one after Kyle has looked.
- Each accepted set is a dated copy with a fingerprint. Keep the latest 10.

**The test.** For every strategy on every asset:
- Pick settings (or train) on the past two years, trade the next three months, roll forward. Up to 300 earlier days are also passed in when they exist, only to warm up the averages. Setting choice is by return for risk after costs. A setting that never traded in those two years scores zero, so it beats any that lost money.
- Fitting is handed only rows up to that day. Deciding on day N may use only rows up to N.
- Decide at the close, trade at the next open. Position is 0 to 1. Changes under 5 points are skipped, except going to zero.
- Cash earns nothing. The app says so.
- One-way costs are guesses, in one file: SPY and QQQ 2 basis points; IWM, EFA, TLT, GLD 3; EEM 4; SLV and USO 6; DBC 8; Bitcoin 15.
- Funds have 252 days a year, Bitcoin 365.

**Luck check.** Shift the strategy's positions to 1,000 random starting points, keep costs, and report the share it beat on return for risk. Buy and hold has no timing, so it shows none. The app words it as "beat 64% of random timings", never as proof.

**Results.** One file per asset: dates, prices, holding, and for each strategy its balance, positions, reasons and settings used. Each names the price fingerprint, engine version and run time. Written to a temporary name, then swapped in, so the app never reads half a file.

**Where things live.** `~/Library/Application Support/Argus/` holds prices and results. Tests use their own folder. No price data goes in the repo.

## A strategy file

One file in `strategies/`, found automatically. It gives:

- `id`, number, name, type, description
- a short list of settings to choose from (may be one)
- a function from past prices and a setting to a position for each day
- one sentence for "why it's holding" and one for "why it's in cash"

A strategy that learns, like the forest, supplies its own training step instead of the settings list. A broken file is reported by name and skipped; the rest still run.

| No. | Strategy | Rule | Settings |
|---|---|---|---|
| 001 | Buy and hold | Always in. Also the dashed line everywhere | none |
| 002 | Moving average cross | In while the short average is above the long | 10/50, 20/100, 50/200 days |
| 003 | Momentum | In while the price is above its price N days ago | 21, 63, 126, 252 |
| 004 | Breakout | In when it closes above every close of the N days before, out when it closes below every close of the M days before | 20/10, 55/20, 100/50 |
| 005 | Buy the dip | In when 14-day RSI falls below N, out above 55 | 25, 30, 35 |
| 006 | Steady risk | Holds less when prices get wild: target / 20-day volatility, at most 1 | 10%, 15%, 20% a year |
| 007 | Argus forest | In when the forest's odds of a win beat the training average | trains itself |

**The forest** keeps Argus's nine signals and win/lose labels (win at +2 sigma before losing 1 sigma, within 10 days; both on one day is a loss). Seed 42, 200 trees, depth 8, at least 50 days a leaf. The on-chain stand-ins, regime detector, LightGBM and tuner go. So does Argus's position sizing: in the prototype it kept only 0.4% to 3.6% of the money invested.

## The app

Starts from the prototype's screens, rewritten with tests rather than copied.

- **On opening:** show saved results at once. If the last refresh wasn't today, start `argus refresh` then `argus run` as a child process, with progress. Quitting stops it safely.
- **Always visible:** the date prices run to, plus any warning. A "Refresh now" button.
- **If the engine is missing or fails:** say what failed in one plain sentence, keep the last results, and offer "Show log".
- **Finding the engine:** the build script records the repo's path in the app. It runs on Kyle's Mac only.
- **Partly invested days** (steady risk) are drawn in a paler version of the strategy's colour, and "time in the market" becomes the average amount invested.
- **Remembers** the asset, period, ranking and ticked strategies.
- **Strong in, weak in:** average difference from holding, per quarter, in rising (over +5%), falling (under -5%) and flat quarters.

## Build order

Stop for Kyle's check after each.

1. **Engine:** prices, checks, walk-forward core, buy and hold, moving average cross, all four commands.
2. **Strategies:** the other five, and the luck check.
3. **App:** compare screen on real files, refresh on opening, then the catalogue.

The old code comes out in step 1. The last commit before it is tagged `v3.3-bitcoin` so it isn't lost. The README is rewritten at the end, in Kyle's voice, with the new results.

## Done means

- [ ] The same prices give byte-identical results twice, apart from the run time.
- [ ] Scrambling prices after a day changes no decision up to that day, for every strategy, on SPY, SLV and Bitcoin. A planted leak is caught.
- [ ] Buy and hold with no costs equals last open / first open on all 11 assets.
- [ ] Each kind of bad download is refused by its own test, and the last good copy is still used.
- [ ] A new strategy appears in the app from one new file, with `git status` showing only that file.
- [ ] A full refresh and run takes under 2 minutes on Kyle's Mac.
- [ ] The app's sums match the engine's to within 0.001.
- [ ] With the network off, the app opens, shows the last results and says how old they are.
- [ ] Every screen looked at on screen, wide and tall.
- [ ] Prices compared once with a second source, chosen with Kyle.
- [ ] Kyle: a week of opening it.

## Left to the builder

File format details, module names, chart drawing, icon, progress wording, and how much of the prototype to reuse.

## Faults in the old engine this replaces

Found by reading the code. Tuning used the full history it was later tested on (`src/optimizer.py`). Daily returns were divided by that day's balance, not the day before's (`src/backtest.py`). After a 20% loss it could never trade again (`src/risk.py`). The regime detector judged each day without the days before it (`src/regime.py`). Bitcoin's dollar volume was multiplied by price again (`src/execution.py`).
