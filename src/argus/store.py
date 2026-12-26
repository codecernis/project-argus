"""The one file that holds every figure Argus collects. Rows are only ever added."""
import errno
import gzip
import json
import sqlite3
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import cache, partial
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from argus.files import home, truth

COLUMNS = ["Open", "High", "Low", "Close", "Volume", "Dividends", "Splits"]
VERSION = 1
NOISE = np.array([1e-7] * 4 + [0] * 3)      # the four prices carry rounding noise of about this size, the rest don't
FACTS = ("name", "kind", "currency", "timezone")
NEWEST = 2**63 - 1      # later than any fetch
UNSAID = object()       # None already means none held
SYNCED = {"Mobile Documents": "iCloud", "Dropbox": "Dropbox", "OneDrive": "OneDrive"}      # how each one's folder starts
WAIT = 60               # seconds, for another program to finish
SLOWEST = timedelta(minutes=5)      # a download begun longer ago than this was stopped partway
BUSY = (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
BARRED = (sqlite3.SQLITE_PERM, sqlite3.SQLITE_READONLY, sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_AUTH)
BROKEN = (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB)
UNFIT = (sqlite3.IntegrityError, sqlite3.DataError, sqlite3.ProgrammingError, sqlite3.InterfaceError)      # one ticker's own fault, not the file's or the disk's
KEYS = {"source": ("name",), "fetch": ("id",), "price": ("ticker", "day", "fetch"), "reply": ("fetch",)}

TABLES = """
create table source(name text primary key, owns text not null, terms text not null, trust text not null) without rowid;
create table fetch(id integer primary key, source text not null references source, what text not null, ticker text not null,
    at text not null, name text not null, kind text not null, currency text not null, timezone text not null,
    said text not null, argus text not null, yfinance text not null);
create index fetch_of on fetch(ticker, what);
create table price(ticker text not null, day text not null, fetch integer not null references fetch, gone integer not null,
    open real, high real, low real, close real, volume real, dividends real, splits real,
    primary key(ticker, day, fetch)) without rowid;
create table reply(fetch integer primary key references fetch, form text not null, body blob not null);
create table job(ticker text not null, what text not null, state text not null, asked text not null, named text, daily integer not null, begun text, tried text, said text,
    primary key(ticker, what)) without rowid;
create table about(key text primary key, value text not null);
""" + "".join(f"""
create trigger {table}_no_{change} before {change} on {table} begin select raise(abort, 'rows are only ever added'); end;"""
              for table in KEYS for change in ("update", "delete")) + "".join(f"""
create trigger {table}_no_replace before insert on {table} when exists (select 1 from {table} where {" and ".join(f"{key} = new.{key}" for key in keys)})
begin select raise(abort, 'rows are only ever added'); end;""" for table, keys in KEYS.items())      # "replace into" skips the delete triggers

SOURCES = [("yahoo", "Prices, dividends, splits, exchange rates and company figures", "For personal use",
            "Unofficial. Old figures can change, and days can go missing")]

# A fetch is of "prices", a whole history, or of "closes" by themselves, or a "reply". A history never sees the closes.
# Each day's newest row as of fetch ?2. A day that's gone hides its price, unless ?3 is 0 and gone rows are passed over.
# The + stops SQLite looking up every fetch for every day.
PRICES = """
select day, open, high, low, close, volume, dividends, splits from price p
where ticker = ?1 and gone = 0 and fetch = (select max(fetch) from price q
  where q.ticker = p.ticker and q.day = p.day and q.fetch <= ?2 and q.gone <= ?3
  and +q.fetch in (select id from fetch where ticker = ?1 and what = 'prices')) order by day"""

# Each day's newest close as of fetch ?2, whichever kind sent it. A day that's gone has none, so it keeps its last.
CLOSES = """
select day, close from price p
where ticker = ?1 and fetch = (select max(fetch) from price q
  where q.ticker = p.ticker and q.day = p.day and q.fetch <= ?2 and q.close > 0) order by day"""

# SQLite takes a plain column, here gone, from the row with the max.
HELD = """
select ticker, min(day), max(day), count(*), at, name, kind, currency
from (select ticker, day, gone, max(fetch) from price
  where fetch not in (select id from fetch where what = 'closes') group by ticker, day)
join (select ticker, at, name, kind, currency, max(id) from fetch where what = 'prices' group by ticker) using (ticker)
where gone = 0 group by ticker order by ticker"""


class Damaged(Exception):
    """The file can't be used, now or at all. Its text is one plain sentence for Kyle."""


class Late(Exception):
    """A newer download is already saved. Its text is one plain sentence for Kyle."""


class Moved(Exception):
    """Another program saved since the caller looked, so what it worked out may be wrong."""


class Copy(Exception):
    """Tried to save to a copy, which only the real file may be."""


@dataclass(frozen=True)
class Fetch:
    id: int
    ticker: str
    what: str
    at: datetime
    name: str
    kind: str
    currency: str
    timezone: str
    said: list[str]


def place() -> Path:
    """Where the file is, if it's somewhere safe."""
    path = truth()
    folders = {*path.parent.parts, *path.resolve().parent.parts}
    names = [name for start, name in SYNCED.items() if any(folder.startswith(start) for folder in folders)]
    if names or "CloudStorage" in folders:          # where macOS puts Google Drive and others
        raise Damaged(f"Argus can't keep its data in {names[0] if names else 'a synced folder'}, because syncing can damage it.")
    return path


def trouble(error: Exception) -> str:
    """What went wrong with the file, in plain words."""
    if isinstance(error, MemoryError):
        return "Argus ran out of memory, so try again soon."
    kind = getattr(error, "sqlite_errorcode", 0) & 0xff         # the low byte is the kind, the rest is detail
    if kind in BROKEN:
        return f"The data file {truth()} is damaged, so put a backup back with argus backup --restore FILE."
    if kind in BUSY:
        return "Another program has kept Argus's data busy for over a minute, so try again soon."
    if kind == sqlite3.SQLITE_FULL or getattr(error, "errno", None) == errno.ENOSPC:
        return "The disk is full, so nothing was saved."
    if kind in BARRED or isinstance(error, PermissionError):
        return f"Argus couldn't open or save to {truth()}, so check the permissions of the file and its folder."
    return f"The data file {truth()} couldn't be used ({error})."


@contextmanager
def plainly():
    try:
        yield
    except (sqlite3.Error, OSError) as error:
        raise Damaged(trouble(error)) from error


@contextmanager
def opened(path: Path, mode: str):
    """The file, for one call. Mode is SQLite's: rw, or rwc to make it if it isn't there."""
    con = sqlite3.connect(f"{path.absolute().as_uri()}?mode={mode}", uri=True, timeout=WAIT, autocommit=True)
    try:
        yield con
    finally:
        con.close()         # undoes anything not committed


def begun(con) -> bool:
    """Whether the file has its tables. A first save that was stopped leaves an empty file."""
    filled = con.execute("select 1 from sqlite_master").fetchone()       # before the version, or a first save in between would look like tables without one
    version = con.execute("pragma user_version").fetchone()[0]
    if version == 0 and filled:
        raise Damaged(f"{truth()} isn't a data file Argus made, so it was left alone.")
    if version > VERSION:
        raise Damaged("The data was saved by a newer Argus, so update Argus to use it.")
    return version == VERSION


def begin(con) -> None:
    """Fill a new file, inside the caller's transaction."""
    con.executescript(TABLES)
    con.executemany("insert into source values(?, ?, ?, ?)", SOURCES)
    con.execute(f"pragma user_version={VERSION}")


def own(path: Path) -> bool:
    """Whether this is the home's own file. Only that takes in the old files, never a copy or a test's."""
    return path.resolve() == (home() / "argus.db").resolve()


def move_in(con) -> None:
    """Bring in what Argus kept before the store, and note the last fetch that came from it."""
    from argus import move          # it needs this module first

    def add(what: str, ticker: str, sent, facts: dict, at: datetime, said: list[str]) -> None:
        con.execute("savepoint ticker")
        try:
            KEEP[what](con, ticker, sent, facts, stamp(at), said)
        except Exception as error:
            if isinstance(error, (sqlite3.Error, MemoryError)) and not isinstance(error, UNFIT):
                raise Damaged(trouble(error)) from error        # the whole move has to stop
            con.execute("rollback to ticker")
            con.execute("release ticker")
            raise
        con.execute("release ticker")
    move.everything(home(), add)
    con.execute("insert into about select 'moved_upto', coalesce(max(id), 0) from fetch")


@contextmanager
def saving():
    """One transaction, kept whole or not at all. The first ever also makes the file, with the old files in it."""
    with plainly():
        path = place()
        path.parent.mkdir(parents=True, exist_ok=True)
    with plainly(), opened(path, "rwc") as con:
        begun(con)          # refuses a file that isn't ours before a setting can change it
        for setting in ("journal_mode=delete", "synchronous=full", "foreign_keys=on"):
            con.execute(f"pragma {setting}")
        con.execute("begin immediate")          # the others wait here, so what's held can't change under a save
        if not begun(con):
            begin(con)
            if own(path):
                move_in(con)
            con.execute("commit")           # by itself, so a save that's refused can't undo it
            con.execute("begin immediate")
        copied = con.execute("select value from about where key = 'copied_at'").fetchone()
        if copied:
            when = datetime.fromisoformat(copied[0])
            raise Copy(f"This is a copy of the data from {when.day} {when:%B %Y}, so nothing can be saved to it.")
        yield con
        con.execute("commit")


def answers(path: Path, question: str, values: tuple) -> list[tuple] | None:
    """The answer, or None if there's no file or nothing was ever kept in it."""
    try:
        path.stat()             # exists() would call a folder Argus can't look in empty
    except FileNotFoundError:
        return None
    with opened(path, "rw") as con:
        con.execute("pragma query_only=on")     # not mode=ro, which can't put right a save that was killed
        return con.execute(question, values).fetchall() if begun(con) else None


@plainly()
def ask(question: str, *values) -> list[tuple]:
    """Read rows. No file is the same as no rows, and none is made unless there are old files to move into it."""
    from argus import move          # it needs this module first
    path = place()
    got = answers(path, question, values)
    if got is None and own(path) and move.found(home()):
        with saving():
            pass
        got = answers(path, question, values)
    return got or []


def moved_upto() -> int | None:
    """The last fetch that came from the old files, or 0 if none did. None if this file never took them in."""
    found = ask("select value from about where key = 'moved_upto'")
    return int(found[0][0]) if found else None


@cache
def versions() -> tuple[str, str]:
    return metadata.version("argus"), metadata.version("yfinance")


def stamp(at: datetime) -> str:
    """UTC, always the same length, so text sorts by time."""
    if at.tzinfo is None:
        raise ValueError("a fetch's time needs a time zone")
    return at.astimezone(timezone.utc).isoformat(timespec="microseconds")


def table(rows: list[tuple]) -> pd.DataFrame:
    days = pd.to_datetime([row[0] for row in rows], format="%Y-%m-%d").as_unit("us").rename("Date")     # no rows would be seconds
    return pd.DataFrame(np.array([row[1:] for row in rows], float).reshape(-1, len(COLUMNS)), days, COLUMNS)


def line(rows: list[tuple]) -> pd.Series:
    """Closes by day."""
    return table([(day, *[None] * 3, close, *[None] * 3) for day, close in rows]).Close


def add_rows(con, ticker: str, fetch: int, frame: pd.DataFrame) -> None:
    con.executemany("insert into price values(?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?)",
                    [(ticker, day, fetch, *values) for day, values in zip(frame.index.strftime("%Y-%m-%d"), frame.to_numpy().tolist())])


def add_fetch(con, source: str, what: str, ticker: str, at: str, facts: dict, said) -> int:
    """Fetches go in by date, or an older download would pass for the newest."""
    last = con.execute("select max(at) from fetch where ticker = ? and what = ?", (ticker, what)).fetchone()[0]
    if last and at < last:
        when = datetime.fromisoformat(last)
        raise Late(f"Argus already has a newer download for {ticker}, from {when.day} {when:%B %Y}, so this one wasn't saved.")
    return con.execute(
        "insert into fetch(source, what, ticker, at, name, kind, currency, timezone, said, argus, yfinance) values(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (source, what, ticker, at, *(facts[key] for key in FACTS),
         json.dumps(list(said), ensure_ascii=False), *versions())).lastrowid


def check(sent: pd.DataFrame | pd.Series | None, facts: dict) -> None:
    """Mistakes in the code that's saving, caught before the file is opened."""
    if sent is not None:
        days = sent.index
        if sent.empty:
            raise ValueError("an empty download would mark every day gone")
        if not isinstance(days, pd.DatetimeIndex) or days.tz or days.hasnans or not days.is_unique or (days != days.normalize()).any():
            raise ValueError("days must be dates at midnight, each there once, with no time zone")
    if not all(isinstance(facts.get(key), str) for key in FACTS):
        raise ValueError(f"facts must have text for {', '.join(FACTS)}")


def moved(new: pd.Series, old: pd.Series, noise=NOISE[0]) -> np.ndarray:
    """Which closes aren't the ones held, rounding noise aside."""
    return ~np.isclose(new, old.reindex(new.index), rtol=noise, atol=0)


def keep_prices(con, ticker: str, frame: pd.DataFrame | None, facts: dict, at: str, said, source="yahoo") -> int:
    fetch = add_fetch(con, source, "prices", ticker, at, facts, said)
    if frame is None:
        return fetch
    new, old = frame[COLUMNS].astype(float), table(con.execute(PRICES, (ticker, NEWEST, 1)).fetchall())
    same = np.isclose(new, old.reindex(new.index), rtol=NOISE, atol=0, equal_nan=True).all(axis=1) & new.index.isin(old.index)
    beaten = (new.Close > 0) & moved(new.Close, line(con.execute(CLOSES, (ticker, NEWEST)).fetchall()))       # by a close since, so it's sent again
    add_rows(con, ticker, fetch, new[~same | beaten])
    con.executemany("insert into price(ticker, day, fetch, gone) values(?, ?, ?, 1)",
                    [(ticker, day, fetch) for day in old.index.difference(new.index).strftime("%Y-%m-%d")])
    return fetch


def keep_closes(con, ticker: str, close: pd.Series, facts: dict, at: str, said, source="yahoo", noise=NOISE[0]) -> int:
    fetch = add_fetch(con, source, "closes", ticker, at, facts, said)
    new = close[moved(close, line(con.execute(CLOSES, (ticker, NEWEST)).fetchall()), noise)]
    add_rows(con, ticker, fetch, new.astype(float).to_frame("Close").reindex(columns=COLUMNS))
    return fetch


def packed(reply: dict) -> bytes:
    return gzip.compress(json.dumps(reply, ensure_ascii=False, separators=(",", ":")).encode())


def keep_reply(con, ticker: str, body: bytes, facts: dict, at: str, said, source="yahoo", form="yahoo") -> int:
    fetch = add_fetch(con, source, "reply", ticker, at, facts, said)
    con.execute("insert into reply values(?, ?, ?)", (fetch, form, body))
    return fetch


# How the old files go in, to the last digit.
KEEP = {"prices": keep_prices, "closes": partial(keep_closes, noise=0),
        "reply": lambda con, ticker, figures, *rest: keep_reply(con, ticker, packed(figures), *rest, form="facts")}


def save_prices(ticker: str, frame: pd.DataFrame | None, facts: dict, at: datetime, said=(), source="yahoo", seen=UNSAID) -> int:
    """Keep a whole history, writing only the days that changed. Days it lacks are marked gone. None is a download that wasn't kept, only what was said of it.

    `seen` is the newest history the caller compared it with, or None. If that's no longer the newest, nothing is saved."""
    check(frame, facts)
    at = stamp(at)
    with saving() as con:
        if seen is not UNSAID and seen != con.execute("select max(id) from fetch where ticker = ? and what = 'prices'", (ticker,)).fetchone()[0]:
            raise Moved(f"Another program has saved prices for {ticker}.")
        return keep_prices(con, ticker, frame, facts, at, said, source)


def save_closes(ticker: str, close: pd.Series, facts: dict, at: datetime, source="yahoo") -> int:
    """Keep closing prices that aren't a whole history, writing only those that changed."""
    check(close, facts)
    at = stamp(at)
    with saving() as con:
        return keep_closes(con, ticker, close, facts, at, (), source)


def save_reply(ticker: str, reply: dict, at: datetime, form="yahoo", source="yahoo") -> int:
    """Keep a company reply as it was sent, except that JSON turns every key into text."""
    at, body = stamp(at), packed(reply)
    with saving() as con:
        return keep_reply(con, ticker, body, dict.fromkeys(FACTS, ""), at, (), source, form)


def newest(ticker: str, what: str, upto: int | None = None) -> Fetch | None:
    rows = ask("select id, ticker, what, at, name, kind, currency, timezone, said from fetch"
               " where ticker = ? and what = ? and id <= ? order by id desc limit 1", ticker, what, NEWEST if upto is None else upto)
    return next((Fetch(*row[:3], datetime.fromisoformat(row[3]), *row[4:8], json.loads(row[8])) for row in rows), None)


def latest(ticker: str, what="prices") -> Fetch | None:
    return newest(ticker, what)


def prices(ticker: str, upto: int | None = None, gone=False) -> pd.DataFrame:
    """The whole history held as of a fetch. With gone, days since dropped are there too, at their last price."""
    return table(ask(PRICES, ticker, NEWEST if upto is None else upto, 0 if gone else 1))


def closes(ticker: str, upto: int | None = None) -> pd.Series:
    """The newest close sent for every day there's been one, in a whole history or not, as of a fetch."""
    return line(ask(CLOSES, ticker, NEWEST if upto is None else upto))


def reply(ticker: str, upto: int | None = None) -> tuple[Fetch, str, dict] | None:
    """The newest company reply as of a fetch, and its form."""
    fetch = newest(ticker, "reply", upto)
    if fetch is None:
        return None
    form, body = ask("select form, body from reply where fetch = ?", fetch.id)[0]
    try:
        return fetch, form, json.loads(gzip.decompress(body))
    except (OSError, EOFError, ValueError, zlib.error) as error:
        raise Damaged(f"The company reply saved for {ticker} is damaged, so put a backup back with argus backup --restore FILE.") from error


def form(fetch: int) -> str | None:
    """What kind of company reply a fetch gave: `yahoo` for a whole one, or `facts` for the figures kept before the store."""
    found = ask("select form from reply where fetch = ?", fetch)
    return found[0][0] if found else None


def as_of(ticker: str, day: date, what="prices") -> int | None:
    """The last fetch on or before a day, in UTC."""
    rows = ask("select id from fetch where ticker = ? and what = ? and substr(at, 1, 10) <= ? order by id desc limit 1",
               ticker, what, f"{day:%Y-%m-%d}")
    return rows[0][0] if rows else None


def held() -> list[dict]:
    """Every ticker with prices, what it is, and when it was last fetched."""
    return [{"ticker": ticker, "first": date.fromisoformat(first), "last": date.fromisoformat(last), "days": days,
             "fetched": datetime.fromisoformat(at), "name": name, "kind": kind, "currency": currency}
            for ticker, first, last, days, at, name, kind, currency in ask(HELD)]


# What's waiting to be collected. It's a to-do list and not a figure, so these rows do change.

@dataclass(frozen=True)
class Job:
    ticker: str
    what: str
    state: str              # waiting, done or failed
    asked: datetime
    tried: datetime | None
    said: str | None        # why it failed, or if it's waiting, that the last try couldn't reach Yahoo
    named: bool             # asked for by name since its last try
    daily: bool             # on Argus's own list
    begun: datetime | None = None       # when its download started. Still there with nothing collecting, it stopped the collector


def queue(tickers: list[str], what: str, at: datetime, named=False, listed=False, daily: bool | None = None) -> None:
    """Add to what's waiting. One already tried waits again. One that stopped the collector stays last, until the daily list counts that as its last try. Those not named are on the daily list, unless told otherwise. Listed says these finish that list, which happens once."""
    old, at = stamp(at - SLOWEST), stamp(at)
    stuck = "coalesce(begun < ?6 and excluded.named is null and excluded.daily, 0)"
    with saving() as con:
        if listed and not con.execute("insert or ignore into about values('listed_at', ?)", (at,)).rowcount:
            return
        con.executemany("insert into job(ticker, what, state, asked, named, daily) values(?1, ?2, 'waiting', ?3, ?4, ?5) on conflict(ticker, what)"
                        f" do update set asked = iif(state = 'waiting' and tried is null and not {stuck}, asked, excluded.asked),"
                        f" tried = iif({stuck}, begun, tried), begun = iif({stuck}, null, begun), named = iif({stuck}, null, coalesce(named, excluded.named)), daily = max(daily, excluded.daily), said = iif(state = 'waiting', said, null), state = 'waiting'",
                        [(ticker, what, at, at if named else None, not named if daily is None else daily, old) for ticker in tickers])


def listed() -> bool:
    return bool(ask("select 1 from about where key = 'listed_at'"))


def note(key: str, value: str | None) -> None:
    """Keep one of the collector's own notes, or drop it."""
    with saving() as con:
        con.execute("insert or replace into about values(?, ?)" if value else "delete from about where key = ?", (key, value) if value else (key,))


def noted(key: str) -> str | None:
    found = ask("select value from about where key = ?", key)
    return found[0][0] if found else None


def begin_job(ticker: str, what: str, at: datetime | None, named=False) -> bool:
    """Say it's being done, or with no time that it has let go for now. False if it was cancelled. Whose turn it was is noted, as the next run may be another program."""
    with saving() as con:
        found = con.execute("update job set begun = ? where ticker = ? and what = ? and state = 'waiting'", (at and stamp(at), ticker, what)).rowcount > 0
        if found and at:
            con.execute("insert or replace into about values('turn', ?)", ("named" if named else "daily",))
        return found


def cancel(tickers: list[str], at: datetime) -> list[tuple[str, str, str]]:
    """Take what was asked for by name off what's waiting, and say how it went for each job there is.

    It's `cancelled`, or `listed` if it only loses its turn as Argus collects it anyway, or `late` if it's over or being downloaded."""
    recent, got = stamp(at - SLOWEST), []
    with saving() as con:
        for ticker in tickers:
            for what, state, begun, daily in con.execute("select what, state, begun, daily from job where ticker = ? order by what", (ticker,)).fetchall():
                how = "late" if state != "waiting" or begun and begun > recent else "listed" if daily else "cancelled"
                if how != "late":
                    con.execute("update job set named = null where ticker = ? and what = ?" if daily else "delete from job where ticker = ? and what = ?", (ticker, what))
                got.append((ticker, what, how))
    return got


def finish(ticker: str, what: str, state: str, said: str | None, at: datetime) -> None:
    """Say how a try went. Still waiting means it couldn't be made."""
    with saving() as con:
        con.execute("update job set state = ?, said = ?, tried = ?, named = null, begun = null where ticker = ? and what = ?", (state, said, stamp(at), ticker, what))


def jobs(state: str | None = None) -> list[Job]:
    """In the order they're done, though named ones take turns with the rest, and any that stopped the collector go last: named ones, ones never tried, ones that couldn't be reached, then by the last try. So all take turns, however early runs end."""
    return [Job(ticker, what, now, datetime.fromisoformat(asked), tried and datetime.fromisoformat(tried), said, named is not None, bool(daily), begun and datetime.fromisoformat(begun))
            for ticker, what, now, asked, tried, said, named, daily, begun in ask("select ticker, what, state, asked, tried, said, named, daily, begun from job"
                                                             " where ?1 is null or state = ?1 order by named nulls last, tried is not null,"
                                                             " state = 'waiting' and said is not null desc, tried, asked, what, ticker", state)]


def fetched() -> list[tuple[str, datetime]]:
    """Every ticker with prices, and when they were last fetched, oldest first."""
    return [(ticker, datetime.fromisoformat(at)) for ticker, at in
            ask("select ticker, max(at) from fetch where what = 'prices' group by ticker order by 2, 1")]
