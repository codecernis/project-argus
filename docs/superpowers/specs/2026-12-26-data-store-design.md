# One source of truth for Argus's data

Status: **approved by Kyle on 26 December 2026.** Part of the [development strategy](2026-12-26-hunter-design.md), and built first. Built on 26 and 27 December, but not yet run on Kyle's Mac or with the real Yahoo. The [plan](../plans/2026-12-26-data-store.md) settles some details: the `ticker` and `figure` tables wait, and company replies are fetched weekly.

Kyle, 26 December: "collect the data for you in one single source of truth that you believe is sound without any excuses".

## The decision

**One file, `argus.db`, on Kyle's Mac, holds every figure Argus collects.** The app, the agents and every test read from it. One piece of code writes to it. Nothing in it is ever changed or deleted, only added to.

It uses SQLite, which comes with Python, so there's nothing to install or run.

**What "truth" means here:** exactly what each source said, and when it said it. If Yahoo is wrong, Argus keeps what Yahoo sent, and the cleaning rules deal with it in the open.

## Today's problem

- Prices are in a folder per ticker, exchange rates in another, company figures in a third kind of file.
- New downloads replace old ones, so an old result can't be repeated once Yahoo changes its history. Company figures lose their past completely.
- The first strategy gave agents a separate copy of the data. That's two truths, and it's dropped.

## Seven rules

1. **One owner for each fact.** Prices, dividends, splits and exchange rates: Yahoo. US company accounts: the SEC, once added. Other company figures: Yahoo. US economic figures: ALFRED. Known effects: Kenneth French. Two sources are never blended or averaged.
2. **Only added to.** A changed figure is a new row beside the old one. The database itself refuses edits and deletions.
3. **Two dates on everything:** the day it's about, and when it became known. Also when Argus fetched it. If the known date isn't certain, it's marked, and no strategy can be tested on it.
4. **One way in.** Only `store.py` writes. The app, agents and tests go through it.
5. **Raw is kept, clean is worked out.** Today's rules for bad prices run on reading, so fixing a rule never needs a new download, and there's no second, cleaned copy to go stale.
6. **Every result names its version of the data.** It can be repeated exactly, years later.
7. **All or nothing.** A download is saved whole or not at all.

## What's in it

| Table | One row is |
|---|---|
| `source` | Who, what it owns, terms, how far to trust it |
| `ticker` | Name, kind, exchange, currency, time zone |
| `fetch` | One download: what, when, how it went, versions of Argus and yfinance |
| `price` | One ticker's day from one fetch: open, high, low, close, volume, dividend, split |
| `figure` | One company or economic figure: what, value, unit, the period it covers, when known |
| `reply` | A company reply as sent, compressed, so new fields can be read from old replies |
| `job` | What's waiting, done or failed, so collecting carries on after a stop |

A day that a source drops is marked gone, not removed. Asking for the data "as of" any fetch gives exactly what was held then.

**Results aren't in it.** Kyle's results and watchlists stay where they are, and agents' results stay in the hunt library. They're made from the truth. They aren't the truth.

## Collecting

- One ticker at a time, a pause between each, and only what's out of date. If Yahoo says slow down, it stops, waits longer each time, and carries on.
- About 200 tickers to start: the 48 in the basket, everything Kyle has tested, and a varied rest.
- **Once a day on the Mac,** switched on with one command and off with another. Prices can be fetched later, but a company figure nobody saved is lost, so this has to be regular.
- Each download is checked before it's saved: right ticker and currency, whole days only, no sudden loss of history. A failed one is logged with the reason, and the last good data stays in use.
- `argus data` shows what's held, how fresh it is, what failed and why.

## Agents

`catalogue` says what exists and what each field means. `collect` asks for more. `read_data` gives exact fields and dates, with an "as of" date if wanted. `describe_data` gives gaps, odd prices and swings. The 16 reserved tickers are collected but refused to agents.

## The app

The app only reads results, the ticker list and watchlists, never the price files, so its code doesn't change. `data.get` keeps its name and its answers, and reads the store instead.

Two things get better:
- Sliders use the exact data the result was tested on, so they stop asking for a new test when prices have moved on.
- Removing a ticker removes its result and keeps its prices. Testing it again is faster, and may mention that Yahoo changed old prices.

**Moving over:** existing prices, rates and company figures are copied in as the first fetch, with their real dates. Every ticker is then read back and compared with its old files. The old files are left alone for Kyle to delete.

## One truth, one place

- The Mac's file is the truth. It mustn't sit in iCloud, Dropbox or git.
- A cloud session gets a read-only copy, marked with its date. Nothing is merged back from it. If a cloud agent wants more data, it asks, and the Mac collects it.
- `argus backup` makes a checked copy, and the daily run keeps the last seven. A backup is only used to restore.

## Tested before promising

A throwaway version with made-up prices, 200 tickers and 25 years each ([script](../../research/2026-12-26-agent-native/store/bench.py)), on Linux:

| Test | Result |
|---|---|
| Size | 90 MB |
| Reading one ticker | 18 ms, against 10 ms for today's file |
| What went in comes out | Exactly |
| Yahoo changes one price and drops a day | 2 rows added. Old and new versions both read back exactly |
| The same download again | Nothing added |
| Trying to edit or delete a price | Refused |
| Killed halfway through saving | Nothing half-saved |
| Four programs writing at once, 100 saves | All 100 kept, file sound |
| Backup | 0.15 s |

Not tested yet: real Yahoo data, because this session's network blocks it, and Kyle's Mac.

## Approaches

| | Why or why not |
|---|---|
| **SQLite (picked)** | One file, safe with several programs, nothing to install |
| Keep separate files, add history | Many small files, no all-or-nothing across them, hard to ask questions of |
| Parquet with DuckDB | Faster for huge data, but this isn't huge. Two more things to install, and adding small changes is awkward |
| A database server, or online | Something to run, pay for or be locked out of |

## Build order

| Step | Finished when |
|---|---|
| **1. Safety net** | Today's answers are saved. The app's commands match them exactly |
| **2. The store** | Every row of the table above is an automatic test |
| **3. Moving over** | Every ticker on the Mac reads back identical to its old files, and the saved answers still match |
| **4. Collecting** | 200 tickers from real Yahoo. Stopped halfway and restarted, it finishes with none missing or fetched twice. A forced "slow down" is obeyed |
| **5. Agent door** | A fresh agent answers ten questions from the data, each checked against the store. Reserved tickers are refused |
| **6. Daily run** | Seven days in a row on the Mac, with one backup restored and checked |

The SEC, Kenneth French and ALFRED come later, one at a time. They add rows and an owner, not a new store.

**It's a failure if** any figure Argus shows can't be traced to one fetch, or a repeated result differs by a digit.

## What it needs from Kyle

A yes, his Mac for steps 3, 4 and 6, and leaving the daily run on.

## Left to the builder

Exact columns and indexes, the length of pauses, and the varied rest of the 200.
