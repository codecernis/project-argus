"""The one file that holds every figure Argus collects. Rows are only ever added."""
import errno
import gzip
import json
import sqlite3
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import cache
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from argus.files import truth

COLUMNS = ["Open", "High", "Low", "Close", "Volume", "Dividends", "Splits"]
VERSION = 1
NOISE = np.array([1e-7] * 4 + [0] * 3)      # the four prices carry rounding noise of about this size, the rest don't
FACTS = ("name", "kind", "currency", "timezone")
NEWEST = 2**63 - 1      # later than any fetch
UNSAID = object()       # None already means none held
SYNCED = {"Mobile Documents": "iCloud", "Dropbox": "Dropbox", "OneDrive": "OneDrive"}      # how each one's folder starts
WAIT = 60               # seconds, for another program to finish
BUSY = (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
BARRED = (sqlite3.SQLITE_PERM, sqlite3.SQLITE_READONLY, sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_AUTH)
BROKEN = (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB)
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
create table job(ticker text not null, what text not null, state text not null, asked text not null, tried text, said text,
    primary key(ticker, what)) without rowid;
create table about(key text primary key, value text not null);
""" + "".join(f"""
create trigger {table}_no_{change} before {change} on {table} begin select raise(abort, 'rows are only ever added'); end;"""
              for table in KEYS for change in ("update", "delete")) + "".join(f"""
create trigger {table}_no_replace before insert on {table} when exists (select 1 from {table} where {" and ".join(f"{key} = new.{key}" for key in keys)})
begin select raise(abort, 'rows are only ever added'); end;""" for table, keys in KEYS.items())      # "replace into" skips the delete triggers

SOURCES = [("yahoo", "Prices, dividends, splits, exchange rates and company figures", "For personal use",
            "Unofficial. Old figures can change, and days can go missing")]

# Each day's newest row. A day that's gone hides its price, unless gone rows are passed over.
PRICES = """
select day, open, high, low, close, volume, dividends, splits from price p
where ticker = ? and gone <= ? and fetch = (select max(fetch) from price q
  where q.ticker = p.ticker and q.day = p.day and q.fetch <= ? and q.gone <= ?) order by day"""

# SQLite takes a plain column, here gone, from the row with the max.
HELD = """
select ticker, min(day), max(day), count(*), at, name, kind, currency
from (select ticker, day, gone, max(fetch) from price group by ticker, day)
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


@contextmanager
def saving():
    """One transaction, kept whole or not at all. The first ever also makes the file."""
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
        copied = con.execute("select value from about where key = 'copied_at'").fetchone()
        if copied:
            when = datetime.fromisoformat(copied[0])
            raise Copy(f"This is a copy of the data from {when.day} {when:%B %Y}, so nothing can be saved to it.")
        yield con
        con.execute("commit")


@plainly()
def ask(question: str, *values) -> list[tuple]:
    """Read rows. No file is the same as no rows, and none is made."""
    path = place()
    try:
        path.stat()             # exists() would call a folder Argus can't look in empty
    except FileNotFoundError:
        return []
    with opened(path, "rw") as con:
        con.execute("pragma query_only=on")     # not mode=ro, which can't put right a save that was killed
        return con.execute(question, values).fetchall() if begun(con) else []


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


def check(frame: pd.DataFrame, facts: dict) -> None:
    """Mistakes in the code that's saving, caught before the file is opened."""
    days = frame.index
    if frame.empty:
        raise ValueError("an empty download would mark every day gone")
    if not isinstance(days, pd.DatetimeIndex) or days.tz or days.hasnans or not days.is_unique or (days != days.normalize()).any():
        raise ValueError("days must be dates at midnight, each there once, with no time zone")
    if not all(isinstance(facts.get(key), str) for key in FACTS):
        raise ValueError(f"facts must have text for {', '.join(FACTS)}")


def save_prices(ticker: str, frame: pd.DataFrame, facts: dict, at: datetime, said=(), drop=True, source="yahoo", seen=UNSAID) -> int:
    """Keep a download, writing only the days that changed. Days it lacks are marked gone, unless drop is off.

    `seen` is the newest fetch the caller compared it with, or None. If that's no longer the newest, nothing is saved."""
    check(frame, facts)
    at, new = stamp(at), frame[COLUMNS].astype(float)
    with saving() as con:
        if seen is not UNSAID and seen != con.execute("select max(id) from fetch where ticker = ? and what = 'prices'", (ticker,)).fetchone()[0]:
            raise Moved(f"Another program has saved prices for {ticker}.")
        old = table(con.execute(PRICES, (ticker, 0, NEWEST, 1)).fetchall())
        same = np.isclose(new, old.reindex(new.index), rtol=NOISE, atol=0, equal_nan=True).all(axis=1) & new.index.isin(old.index)
        fetch, changed = add_fetch(con, source, "prices", ticker, at, facts, said), new[~same]
        rows = [(ticker, day, fetch, 0, *values) for day, values in zip(changed.index.strftime("%Y-%m-%d"), changed.to_numpy().tolist())]
        if drop:
            rows += [(ticker, day, fetch, 1, *[None] * len(COLUMNS)) for day in old.index.difference(new.index).strftime("%Y-%m-%d")]
        con.executemany("insert into price values(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return fetch


def save_reply(ticker: str, reply: dict, at: datetime, form="yahoo", source="yahoo") -> int:
    """Keep a company reply as it was sent, except that JSON turns every key into text."""
    at, body = stamp(at), gzip.compress(json.dumps(reply, ensure_ascii=False, separators=(",", ":")).encode())
    with saving() as con:
        fetch = add_fetch(con, source, "reply", ticker, at, dict.fromkeys(FACTS, ""), ())
        con.execute("insert into reply values(?, ?, ?)", (fetch, form, body))
    return fetch


def newest(ticker: str, what: str, upto: int | None = None) -> Fetch | None:
    rows = ask("select id, ticker, what, at, name, kind, currency, timezone, said from fetch"
               " where ticker = ? and what = ? and id <= ? order by id desc limit 1", ticker, what, NEWEST if upto is None else upto)
    return next((Fetch(*row[:3], datetime.fromisoformat(row[3]), *row[4:8], json.loads(row[8])) for row in rows), None)


def latest(ticker: str, what="prices") -> Fetch | None:
    return newest(ticker, what)


def prices(ticker: str, upto: int | None = None, gone=False) -> pd.DataFrame:
    """Every day held as of a fetch. With gone, days since dropped are there too, at their last price."""
    return table(ask(PRICES, ticker, 0, NEWEST if upto is None else upto, 0 if gone else 1))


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
