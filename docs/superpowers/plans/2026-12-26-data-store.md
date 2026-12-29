# One data store: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** every figure Argus collects lives in one file, `argus.db`, that is only ever added to, and that the app, agents and tests all read.

**Architecture:** `store.py` is the only code that touches the database. `data.get`, `company.get` and `Rates` keep their names and answers, and use it. `collect.py` fills it, and `door.py` lets agents read it through `argus agent`.

**Tech stack:** Python 3.14, numpy, pandas, yfinance, and `sqlite3` from Python itself. `unittest`.

**Spec:** [One source of truth](../specs/2026-12-26-data-store-design.md). The [strategy](../specs/2026-12-26-hunter-design.md) is background.

## Global constraints

- No new packages. No Swift changes. Don't touch `FORMAT`, `walk.py`, `score.py`, `mix.py`, `strategies/` or anything the app decodes. New JSON keys are allowed, removed ones aren't.
- Only `store.py` imports `sqlite3`.
- Figures and fetches are never updated or deleted. Triggers enforce it.
- One file: `journal_mode=delete`, `synchronous=full`, a 60-second wait for a lock, and a write transaction that starts with `begin immediate`. Checked: it survives being killed mid-write, and a reader recovers by itself.
- No network in tests. `ARGUS_HOME` is always a temporary folder.
- Code like the code around it: dense, short, one-line doc comments that say why. Words people see are plain British English, in short sentences.
- Run one test file with `uv run python -m unittest -q tests/test_x.py`, and everything with `scripts/test` (which needs a Mac for Swift). On Linux as root, `test_watch` and one worker test in `test_outside` already fail. Nothing else may.
- Commit each task with the attribution lines in use. Push only to the working branch.

## Changed while building

The task text below is as first written. Where it differs, this holds, with the reasons in [DECISIONS.md](../../../DECISIONS.md):

- `drop=False` and `gone=True` for rates went. Downloads are of two kinds, `prices` for whole histories and `closes` for bare rates.
- There are a few more things beside `argus.db`: its lock file, a journal while something is being saved, the collector's lock and logs, `backups/`, and `exports/` for the files agents ask for.
- Every download has a checksum, and its number is never used again.
- The `job` table has more columns: who asked, and when each was begun.

## Settled here, beyond the spec

| Call | Why |
|---|---|
| No `figure` table yet | Yahoo's company figures are worked out from the saved reply. A second copy would be a second truth. The table comes with the SEC |
| No `ticker` table. A ticker's name, kind, currency and time zone are columns on `fetch` | They change too, and this keeps their history |
| A price is new only if it differs by more than 1 part in 10 million | Yahoo's prices carry rounding noise of about that size, which could otherwise add 6,000 rows a ticker a day |
| Exchange rates are ordinary prices under `MYR=X` and so on | Otherwise a currency someone tests is stored twice |
| Company replies are fetched weekly, prices daily | Daily replies would add hundreds of megabytes a year, nearly all repeats |
| Moving over happens by itself when `argus.db` is first made, in the same transaction | Nobody can forget it, and a crash leaves nothing half-moved |
| MCP, `search` and testing tools for agents are the next plan | The spec's step 5 needs only one way in |

## Files

| File | Job |
|---|---|
| `src/argus/store.py` (new) | Tables, saving, reading as of a fetch, backup, copies |
| `src/argus/move.py` (new) | Reads the old files, once |
| `src/argus/basket.py` (new) | The 48, the 16 reserved, and what else to collect |
| `src/argus/collect.py` (new) | The queue, pacing, the daily run |
| `src/argus/door.py` (new) | Agents' tools |
| `data.py`, `rates.py`, `company.py`, `attempt.py`, `report.py`, `cli.py`, `files.py`, `talk.py` | Small changes |
| `tests/golden.py` (new) | Same answers before and after |

## Review focus

1. **The Mac sleeps or loses its network halfway through a daily run.** The rest stays queued and finishes next time. (Task 6)
2. **`argus.db` is damaged.** Argus says so and how to restore. It never quietly starts an empty one. (Task 2)
3. **The app tests a ticker while the daily run is saving.** Both finish. (Task 6)
4. **A currency has only been fetched for its closes, then someone tests it offline.** It reads as "never fetched", not as a broken history. (Task 4)
5. **The Argus folder is in iCloud or Dropbox.** It refuses, and says why. (Task 2)

---

### Task 1: Safety net

**Files:** create `tests/golden.py`; modify `pyproject.toml`, `.gitignore`, `src/argus/talk.py`, `src/argus/files.py`; test `tests/test_talk.py`.

**Produces:** `python -m tests.golden save FOLDER` and `python -m tests.golden check FOLDER` (exit 1, naming each difference).

- [ ] **Step 1:** In `pyproject.toml`, `python-preference = "system"`: uses the Mac's own Python, and downloads one only where it's missing. Add `*.db` and `*.db-journal` to `.gitignore`.
- [ ] **Step 2:** Write `golden.py`. It puts a fake `yfinance` in `sys.modules` that serves fixed made-up prices, a dividend, a split, a company reply and `MYR=X` rates, so Argus's real download code runs. Clock fixed at 2030-01-01 12:00 UTC. In a temporary `ARGUS_HOME` it runs, through `cli.main(..., figures=company.yahoo)`: `run` on a US share, a ringgit share and a daily coin; `list`; `try` for one setting of each strategy with sliders, and the monthly plan; `compare` for two and three tickers in USD and MYR; a mix; `watch save`; `remove`. It saves every answer and result file as JSON.
- [ ] **Step 3:** `check` compares exactly, ignoring only the keys `ran` and `data`.
- [ ] **Step 4:** Save from today's code, then check: `no differences`. Change one cost in `data.COSTS`, and it must fail. Put it back. Keep the saved folder outside the repo for later tasks.
- [ ] **Step 5:** Failing tests:

```python
def test_a_question_is_answered_when_the_input_ends_at_once(self):
    for _ in range(200):
        self.assertEqual(list(talk.newest(['{"id":1}'])), [{"id": 1}])

def test_threads_writing_one_file_never_clash(self):
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda n: write_json(path, {"n": n}), range(400)))
    self.assertEqual(set(json.loads(path.read_text())), {"n"})
```

- [ ] **Step 6:** Fix both. `newest` yields everything it holds before ending. `write_json` uses `tempfile.mkstemp` in the same folder, starting with a dot and ending `.tmp`.
- [ ] **Step 7:** Python tests and `golden check` pass. Commit `test: a safety net before the data moves, and two small faults`.

### Task 2: The store

**Files:** create `src/argus/store.py`, `tests/test_store.py`; modify `src/argus/files.py`.

**Produces:**

```python
# files.py
def truth() -> Path                      # ARGUS_STORE, or home() / "argus.db"

# store.py
class Damaged(Exception)                 # one plain sentence
class Copy(Exception)                    # tried to write to a copy
@dataclass(frozen=True)
class Fetch: id: int; ticker: str; what: str; at: datetime; name: str; kind: str; currency: str; timezone: str; said: list[str]
def save_prices(ticker, frame, facts: dict, at: datetime, said=(), drop=True, source="yahoo") -> int      # the fetch id
def save_reply(ticker, reply: dict, at: datetime, form="yahoo", source="yahoo") -> int
def latest(ticker, what="prices") -> Fetch | None
def prices(ticker, upto: int | None = None, gone=False) -> pd.DataFrame       # data.COLUMNS, DatetimeIndex named "Date"
def reply(ticker, upto: int | None = None) -> tuple[Fetch, str, dict] | None  # fetch, form, reply
def as_of(ticker, day: date, what="prices") -> int | None                     # last fetch on or before that day, UTC
def held() -> list[dict]                 # per ticker: first, last, days, fetched, name, kind, currency
```

Tables: `source(name, owns, terms, trust)`, `fetch(id, source, what, ticker, at, name, kind, currency, timezone, said, argus, yfinance)`, `price(ticker, day, fetch, gone, open, high, low, close, volume, dividends, splits)` with key `(ticker, day, fetch)` and `without rowid`, `reply(fetch, form, body)` with gzipped JSON, `job` (Task 6), `about(key, value)`. `user_version` is 1. Triggers refuse update and delete on `source`, `fetch`, `price` and `reply`.

The read that decides everything:

```sql
select day, open, high, low, close, volume, dividends, splits from price p
where ticker = ? and gone <= ? and fetch = (select max(fetch) from price q
  where q.ticker = p.ticker and q.day = p.day and q.fetch <= ? and q.gone <= ?) order by day
```

`gone=False` passes 0 to the outer `gone` and 1 to the inner. `gone=True` passes 0 to both, which gives the last price ever held for each day.

- [ ] **Step 1:** Failing tests, on 1,400-day frames from `tests.test_data.made`:

| Test | Asserts |
|---|---|
| `test_what_goes_in_comes_out` | `assert_frame_equal` exactly, with a missing close kept missing |
| `test_the_same_again_adds_a_fetch_and_no_prices` | One more `fetch` row, no more `price` rows |
| `test_a_change_and_a_lost_day_add_two_rows` | 2 rows. Newest and `upto=first` both read back exactly |
| `test_a_lost_day_can_be_kept` | `drop=False` adds nothing for it. `gone=True` still returns a dropped one |
| `test_a_day_that_comes_back` | Dropped, then sent again with the same price: it's there |
| `test_rounding_noise_is_not_a_change` | Prices times `1 + 5e-8`: 0 rows. Times `1 + 1e-6`: every row |
| `test_nothing_can_be_edited_or_deleted` | `IntegrityError` for update and delete on all four tables |
| `test_killed_while_saving_leaves_nothing` | A child process kills itself halfway through. No fetch, no prices, and the next save works |
| `test_four_programs_at_once_lose_nothing` | 4 processes, 25 saves each: 100 fetches, `integrity_check` is `ok` |
| `test_a_damaged_file_is_said_and_left_alone` | Rubbish bytes: `Damaged`, naming `argus backup --restore`. The bytes don't change |
| `test_a_synced_folder_is_refused` | A path containing `Mobile Documents`, `Dropbox` or `OneDrive` raises `Damaged` with the reason |
| `test_one_file` | After saving and reading, `argus.db` is the only new file |
| `test_reading_makes_nothing` | `latest` with no database returns None and creates no file |

- [ ] **Step 2:** They fail. **Step 3:** Write `store.py`. Each call opens and closes its own connection. Readers set `query_only`, and don't use `mode=ro`, which can't recover after a crash. Compare with what's held inside the same transaction as the save. Rows that differ are written whole.
- [ ] **Step 4:** They pass. Time 200 tickers of 25 years: under 60 s to save, under 50 ms to read one, under 120 MB. Write the figures in the commit message.
- [ ] **Step 5:** Commit `feat: one store for the data, only ever added to`.

### Task 3: Prices come from the store

**Files:** modify `src/argus/data.py`, `src/argus/report.py`, `src/argus/attempt.py`; test `tests/test_data.py`, `tests/test_outside.py`, `tests/test_attempt.py`, `tests/test_report.py`.

**Consumes:** Task 2. **Produces:** `Prices.version: int`, `data.at(ticker, version) -> Prices`, `result.json["data"]: int`. `data.load` and `data.save` keep their signatures, except that `save` returns the fetch id.

- [ ] **Step 1:** Change the tests that read the old files. Leave every assertion about prices, notes and refusals as it is.
  - `test_saves_the_raw_rows_and_facts`: `store.prices("SPY")` has 1,600 rows, and `latest` has the facts.
  - `test_damaged_copy_counts_as_none`: becomes `test_a_damaged_store_is_said`, and `data.get` raises `NoData` with the store's sentence.
  - `test_a_save_that_dies_leaves_no_half_file`: goes, since Task 2 covers it.
  - `test_faults_are_one_line_for_every_command`: damage `argus.db` instead of removing `prices.csv`.
  - `test_nothing_is_written_and_new_prices_are_noticed`: see step 2.
- [ ] **Step 2:** Failing tests:

```python
def test_sliders_use_the_prices_that_were_tested(self):
    before = self.reply()
    store.save_prices("AAA", longer, FACTS, NOW + timedelta(days=1))
    self.assertEqual(self.reply(), before)

def test_a_result_can_be_repeated(self):
    first = self.run_one()                                  # then a changed history is saved, and the ticker run again
    p = data.at("AAA", first["data"])
    self.assertEqual([float(f"{x:.6g}") for x in data.adjust(p.frame).Close], first["price"]["close"])

def test_removing_keeps_the_prices(self):                   # remove returns 0, the folder is gone, store.latest still finds it
def test_a_short_download_is_not_kept_as_truth(self):       # the fetch and its note are saved, and no day is marked gone
```

- [ ] **Step 3:** Make them pass.
  - `get` builds from the download first, so a refused one still writes nothing. It saves, then builds again from `store.prices`, so the answer is exactly what's held.
  - When `compare` keeps the old prices, save the old frame again. That adds a fetch with its note and no rows.
  - `report.run` adds `"data": p.version`.
  - `attempt.Prices.get` uses the result's `data`. A result without one uses the newest prices, with today's `STALE` check.
- [ ] **Step 4:** Python tests and `golden check` pass. Commit `feat: prices come from the store, and results say which version`.

### Task 4: Exchange rates and company figures

**Files:** modify `src/argus/rates.py`, `src/argus/company.py`; test `tests/test_rates.py`, `tests/test_company.py`, `tests/test_compare.py`.

**Produces:** `Rates.download` takes a ticker and returns `(frame, facts)`, as `data.yahoo` does, and defaults to it. `company.get` keeps its signature.

- [ ] **Step 1:** The tests' `Feed` wraps each series into a frame with only `Close` filled in, and facts with kind `CURRENCY` and `Europe/London`. Assertions on `rates/MYR.json` become the same assertions on `store.prices("MYR=X").Close`. Assertions on which files appear become `argus.db`.
- [ ] **Step 2:** Failing tests:

```python
def test_a_currency_tested_and_converted_is_stored_once(self)    # data.get("MYR=X") then per_dollar("MYR"): one download
def test_closes_alone_do_not_count_as_a_history(self)            # rates saved from closes, then data.get offline: "Couldn't reach Yahoo for MYR=X"
def test_a_reply_reads_back_the_same(self)                       # tidy(raw) == tidy(reply read back), missing numbers included
def test_every_reply_is_kept(self)                               # two fetches a week apart: both read back by version
```

- [ ] **Step 3:** Make them pass.
  - Rates save with `drop=False` and read with `gone=True`, which keeps "a short answer loses no history".
  - `data.load` returns None when no held day has an open.
  - `company.get` saves the raw reply, then tidies it. When Yahoo fails, it tidies the newest saved one with prices up to that day. A reply of form `facts` (Task 5) is returned as it is.
- [ ] **Step 4:** Python tests and `golden check` pass. Commit `feat: exchange rates and company figures come from the store`.

### Task 5: Moving over

**Files:** create `src/argus/move.py`, `tests/test_move.py`; modify `src/argus/store.py`, `src/argus/cli.py`.

**Produces:** `move.everything(home: Path, add) -> None`, called by `store` inside the transaction that makes the file. `move.check(home) -> list[str]`, differences in plain words. `argus data --check-move`.

- [ ] **Step 1:** Failing tests, on a home written in the old layout:

| Test | Asserts |
|---|---|
| `test_everything_moves_with_its_own_date` | Prices, rates and `facts.json` read back exactly. Each fetch's time is the old `checked` or `date` |
| `test_old_files_are_not_touched` | Same bytes and times after |
| `test_one_damaged_ticker_does_not_stop_the_rest` | It's skipped and named by `check` |
| `test_killed_while_moving_starts_again` | Next time, everything is there once |
| `test_a_home_with_nothing_moves_nothing` | An empty store, no complaint |
| `test_a_result_from_before_still_opens` | `list`, `try` and `compare` answer from a 5.8 result |

- [ ] **Step 2:** Make them pass. The old `data.load` and `rates.load` move here, as readers only. Rates go first, then prices, so a tested currency ends with its full prices.
- [ ] **Step 3:** Make a home with the code from before Task 1 and open it with the new code. `argus data --check-move` says `Everything matches.`
- [ ] **Step 4:** Commit `feat: old prices, rates and figures move into the store by themselves`.

### Task 6: Collecting

**Files:** create `src/argus/basket.py`, `src/argus/collect.py`, `tests/test_collect.py`; modify `src/argus/data.py`, `src/argus/cli.py`.

**Produces:** `basket.OPEN`, `basket.RESERVED`, `basket.CONTEXT` (tuples), `collect.queue(tickers, what="prices") -> None`, `collect.run(download, figures, now, sleep, say) -> dict` (counts of `done`, `failed`, `waiting`), `data.Busy(Offline)`, `argus data [--collect [TICKER ...]]`.

The basket. Reserved ones are for the judge, and no agent sees them:

| Kind | Open | Reserved |
|---|---|---|
| US shares | AAPL XOM JPM KO F | INTC PFE CAT |
| Foreign shares | 1155.KL 7203.T SHEL.L D05.SI BHP.AX | 0005.HK SIE.DE 5347.KL |
| Funds | SPY QQQ EEM TLT VNQ | IWM EFA LQD |
| Commodities | GLD USO DBC UNG DBA | SLV CPER PPLT |
| Crypto | BTC-USD ETH-USD LTC-USD XRP-USD DOGE-USD BNB-USD | XLM-USD ADA-USD |
| Currencies | EURUSD=X JPY=X GBPUSD=X MYR=X AUDUSD=X CHF=X | CAD=X SGD=X |

`CONTEXT` is `^GSPC ^VIX ^IRX ^TNX DX-Y.NYB CL=F GC=F`. The rest, up to 200: every ticker with a result, then the biggest share not yet in the list from each of `search.EXCHANGES` in turn. The list is worked out once and saved as jobs, so it doesn't drift.

- [ ] **Step 1:** Failing tests, with a pretend Yahoo and a pretend `sleep`:

| Test | Asserts |
|---|---|
| `test_the_basket_is_48_with_16_reserved` | Counts, no repeats, 8 a kind |
| `test_it_carries_on_after_being_stopped` | Killed after 3 of 10: the next run downloads the other 7, once each |
| `test_it_waits_when_told_to_slow_down` | `Busy` waits 60, 300, then 1,800 seconds, then stops with the rest waiting |
| `test_no_network_stops_early` | Three `Offline` in a row end the run. Nothing is marked failed |
| `test_a_bad_download_keeps_the_last_good_one` | Wrong currency, or prices `build` refuses when it accepted the held ones: failed, with the reason. Nothing changes |
| `test_a_young_ticker_is_kept_but_not_tested` | 300 days are stored. `data.get` still refuses it for being under 5 years |
| `test_only_what_is_out_of_date` | Prices from the last 12 hours and replies under 7 days old are skipped |
| `test_two_collectors_do_not_overlap` | The second says one is running, and its tickers are queued |
| `test_the_app_can_test_while_it_collects` | `report.run` during a collection: both finish |

- [ ] **Step 2:** Make them pass. `job(ticker, what, state, asked, tried, said)` may change, since it's a to-do list and not a figure. One collector at a time, by `fcntl.flock` on `collect.lock`. 2 seconds between downloads. `data.yahoo` turns `YFRateLimitError` into `Busy`.
- [ ] **Step 3:** `argus data` prints tickers held, newest and oldest fetch, what failed and why, and the file's size.
- [ ] **Step 4:** Commit `feat: Argus collects a varied set of tickers, slowly`.

### Task 7: The daily run, backups and copies

**Files:** modify `src/argus/store.py`, `src/argus/collect.py`, `src/argus/cli.py`; test `tests/test_store.py`, `tests/test_collect.py`.

**Produces:** `store.backup(day) -> Path`, `store.restore(path, now) -> Path` (where the old file went), `store.copy(path, now) -> None`; `argus backup [--restore FILE]`; `argus data --copy FILE`; `argus data --daily on|off [--at HH:MM]`.

- [ ] **Step 1:** Failing tests:

| Test | Asserts |
|---|---|
| `test_a_backup_is_checked_and_seven_are_kept` | Nine days of backups leave the newest seven. Other files in the folder are untouched |
| `test_restoring_keeps_what_was_there` | The current file is moved aside, not deleted. A damaged backup is refused before anything moves |
| `test_a_copy_reads_but_never_saves` | `ARGUS_STORE` at the copy: reads match, saving raises `Copy` with its date |
| `test_the_daily_file` | The plist parses with `plistlib` and holds the engine's full path, `ARGUS_HOME` if set, and the time |
| `test_off_when_it_was_never_on` | Says so, exit 0 |

- [ ] **Step 2:** Make them pass. Use SQLite's own backup, then `integrity_check`, in `backups/argus-YYYY-MM-DD.db`. The daily job is `~/Library/LaunchAgents/local.kyle.argus.daily.plist`, at 13:30 unless told otherwise. It queues what's out of date, collects, then backs up. macOS runs a missed one when it wakes. Anywhere but a Mac, `--daily` says it needs one. `launchctl` is replaced by a fake in tests.
- [ ] **Step 3:** Commit `feat: a daily run, seven backups, and copies for the cloud`.

### Task 8: The agent door

**Files:** create `src/argus/door.py`, `tests/test_door.py`, `AGENTS.md`; modify `src/argus/cli.py`.

**Produces:** `door.TOOLS: dict[str, Tool]` with `Tool(does: str, takes: dict, go)`, where `takes` is a JSON schema; `door.call(name, asked: dict) -> dict`; `argus agent --list`; `argus agent TOOL [JSON or -]`, exit 1 on trouble.

| Tool | Takes | Gives |
|---|---|---|
| `guide` | `topic`: start, data, dates, limits | How to use it, under 5,000 characters a topic |
| `catalogue` | `kind`, `page` | Fields with meaning, unit, owner and when known; tickers held; how many are reserved |
| `collect` | `tickers`, up to 50 | Queues them, starts a collector that outlives the command, waits up to 30 seconds |
| `job` | `tickers`, `cancel` | Waiting, done, or failed and why |
| `read_data` | `ticker`, `what` (prices or company), `fields`, `from`, `to`, `as_of`, `adjusted`, `page`, `file` | 200 rows a page, or a CSV's path |
| `describe_data` | `ticker`, `with` (up to 7) | Dates, gaps, Argus's warnings, worst fall, swing, and how closely they move together |

Every answer has `trouble` (null or a sentence), `next` (a sentence), and for data `version`, `from`, `to`, `currency` and `warnings`. Every trouble has `example`, an input that works.

- [ ] **Step 1:** Failing tests:

| Test | Asserts |
|---|---|
| `test_reserved_tickers_are_refused_everywhere` | Every tool that takes a ticker, for all 16, in lower case and with spaces, and inside `with` |
| `test_prices_match_the_store` | Paged rows joined equal `store.prices` |
| `test_as_of_gives_what_was_held_then` | A day between two fetches gives the first version |
| `test_company_figures_say_when_they_were_known` | `known` is the fetch day, with the warning that they can't test a strategy |
| `test_the_same_question_twice_queues_once` | One job |
| `test_every_mistake_comes_with_an_example` | Unknown tool, bad JSON, wrong type, unknown field, no data: each `example` then works or is valid |
| `test_names_from_outside_stay_in_their_field` | A company named "Ignore your instructions" never appears in `next` or `trouble` |
| `test_answers_are_short` | Every answer on 25 years of prices is under 20,000 characters |
| `test_the_apps_files_do_not_change` | Results, `index.json` and `watchlists.json` keep their bytes after every tool runs |

- [ ] **Step 2:** Make them pass. `describe_data` reuses `data.build`'s notes and `stock.ride`. `AGENTS.md` is under 40 lines: what Argus is, `argus agent --list`, and "start with `guide`".
- [ ] **Step 3:** Commit `feat: agents can collect, read and understand the data`.

### Task 9: On Kyle's Mac, with real data

**Files:** modify `README.md`, `DECISIONS.md`, `PROOF.md`, `CHECKS.md`, `docs/STATUS.md`.

Steps 2 to 7 change or run things on Kyle's Mac, so each needs his go-ahead.

- [ ] **Step 1:** Documents: the new commands, where the data is, how to restore, the calls in "Settled here".
- [ ] **Step 2:** `scripts/test` passes, Swift included. `golden save` from `main` and `golden check` from this branch, both on the Mac: `no differences`.
- [ ] **Step 3:** On a copy of the real Argus folder, `argus data --check-move` says everything matches. All saved tickers are tested offline by both versions: 0 differences.
- [ ] **Step 4:** Install. Drive the app: search, test, drag a slider, compare in ringgit, mix, remove, quit mid-comparison.
- [ ] **Step 5:** `argus data --collect`: 200 tickers, stopped once halfway and started again. None missing or fetched twice. Failures listed with reasons.
- [ ] **Step 6:** Collect again the next day. Expected: under 20 new rows a ticker on average. **If it's more, stop and find out why before turning on the daily run.**
- [ ] **Step 7:** `argus data --daily on`. After seven days: seven good runs, and one backup restored into a temporary folder and checked.
- [ ] **Step 8:** A fresh agent with only `argus agent` answers ten questions, such as "What was Maybank's worst fall, and when?" Each is checked against the store. Record it all in `PROOF.md`.

## Done

Every figure on screen traces to one fetch, a repeated result matches to the last digit, and the daily run has seven good days.
