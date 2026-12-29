"""The one file that holds every figure Argus collects. Rows are only ever added."""
import errno
import fcntl
import gzip
import json
import os
import re
import sqlite3
import tempfile
import time
import zlib
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import astuple, dataclass, replace
from datetime import date, datetime, timedelta, timezone
from functools import cache, partial
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from argus.files import command, home, truth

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
MOST = 10**12           # no download was ever given a number this high, so one read anywhere is damage
KEPT = 7                # daily backups
DAY = r"-\d{4}-\d{2}-\d{2}"           # what a daily backup's name adds to the file's
ASIDE = DAY + r"\.kept-[\d-]+"         # and one that's been set aside
REPLACED = r"\.replaced-[\d-]+"        # and a data file that a restore moved aside
ENGAGED = "Another program has kept Argus's data busy for over a minute, so try again soon."
FULL = "The disk is full, so nothing was saved."
SWAPPED = "The data file was replaced just now, so nothing was changed. Try again."
UNFINISHED = r"\.argus\.[a-z0-9_]{8}\.tmp(-journal)?"
COPIED = "select value from about where key = 'copied_at'"
REACHED = "select max(coalesce((select max(id) from fetch), 0), coalesce((select cast(value as integer) from about where key = 'numbered_upto'), 0))"      # the highest number given here, or before a restore
KEYS = {"source": ("name",), "fetch": ("id",), "price": ("ticker", "day", "fetch"), "reply": ("fetch",), "seal": ("ticker", "what", "fetch")}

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
create table seal(ticker text not null, what text not null, fetch integer not null references fetch, at text not null,
    first text, last text, days integer, body integer, closes integer, whole integer not null, primary key(ticker, what, fetch)) without rowid;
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

# Each fetch has a seal, so that damage SQLite can't see is never taken for a figure. It holds checksums of what a reader should get
# at that fetch, and `whole` is one of the fetch's own row and the seal's. It repeats the ticker, kind and time, as a fetch
# that's damaged there can't be looked up, and only the seal then shows it's missing.

# A fetch is of "prices", a whole history, or of "closes" by themselves, or a "reply". A history never sees the closes.
# Each day's newest row as of fetch ?2. A day that's gone hides its price.
# The + stops SQLite looking up every fetch for every day.
PRICES = """
select day, open, high, low, close, volume, dividends, splits from price p
where ticker = ?1 and gone = 0 and fetch = (select max(fetch) from price q
  where q.ticker = p.ticker and q.day = p.day and q.fetch <= ?2
  and +q.fetch in (select id from fetch where ticker = ?1 and what = 'prices')) order by day"""

# Each day's newest close as of fetch ?2, whichever kind sent it. A day that's gone has none, so it keeps its last.
CLOSES = """
select day, close from price p
where ticker = ?1 and fetch = (select max(fetch) from price q
  where q.ticker = p.ticker and q.day = p.day and q.fetch <= ?2 and q.close > 0) order by day"""

# A ticker's newest fetch of a kind and its newest seal, up to ?3. They're for the same one, or something is damaged.
SAID, SEALED = "id, ticker, what, at, name, kind, currency, timezone, said", "first, last, days, body, closes"
SEAL = f"""
select {SAID}, sealed, {SEALED}, whole
from (select {SAID} from fetch where ticker = ?1 and what = ?2 and id <= ?3 order by id desc limit 1)
full join (select at as sealed, {SEALED}, whole from seal where ticker = ?1 and what = ?2 and fetch <= ?3 order by fetch desc limit 1) on true"""

# The same for the prices of every ticker. SQLite takes the plain columns from the row with the max.
HELD = f"""
select {SAID}, sealed, {SEALED}, whole
from (select {SAID}, max(id) from fetch where what = 'prices' group by ticker)
full join (select ticker as whose, max(fetch), at as sealed, {SEALED}, whole from seal where what = 'prices' group by ticker) on ticker = whose
order by ticker"""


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


@dataclass(frozen=True)
class Seal:
    """What reading at a fetch should give: a history's first day, last day and length, and checksums of it or a reply, and of the closes."""
    first: str | None = None
    last: str | None = None
    days: int | None = None
    body: int = 0           # what `crc` gives for nothing
    closes: int = 0


def place() -> Path:
    """Where the file is, if it's somewhere safe."""
    path = truth()
    folders = {*path.parent.parts, *path.resolve().parent.parts}
    names = [name for start, name in SYNCED.items() if any(folder.startswith(start) for folder in folders)]
    if names or "CloudStorage" in folders:          # where macOS puts Google Drive and others
        raise Damaged(f"Argus can't keep its data in {names[0] if names else 'a synced folder'}, because syncing can damage it. Move the Argus folder somewhere else.")
    return path


def kind(error: Exception) -> int:
    """SQLite's kind of error. The low byte is the kind, the rest is detail."""
    return getattr(error, "sqlite_errorcode", 0) & 0xff


def hurt() -> str:
    """How every sentence about a damaged data file starts."""
    return f"The data file {truth()} is damaged"


def broken(path: Path, detail="") -> str:
    if path.resolve() == truth().resolve():
        return f"{hurt()}{detail}. {cure(truth())}"
    return f"{path} is damaged, so it wasn't used."


def trouble(error: Exception, path: Path | None = None) -> str:
    """What went wrong with a file, the data file unless told otherwise, in plain words."""
    if isinstance(error, MemoryError):
        return "Argus ran out of memory, so try again soon."
    path = path or truth()
    if kind(error) in BROKEN or "Could not decode" in str(error):          # Python's words for text that isn't
        return broken(path)
    if re.search("no such (column|table)|has no column", str(error)):          # a damaged name, or Argus's own mistake, so what it was is said too
        return broken(path, f" (SQLite said: {error})")
    if getattr(error, "sqlite_errorcode", 0) == sqlite3.SQLITE_READONLY_DBMOVED:
        return SWAPPED
    if kind(error) in BUSY:
        return ENGAGED
    if kind(error) == sqlite3.SQLITE_FULL or getattr(error, "errno", None) == errno.ENOSPC:
        return FULL
    if kind(error) in BARRED or isinstance(error, PermissionError):
        return f"Argus couldn't open or save to {path}, so check the permissions of the file and its folder."
    return f"The data file {path} couldn't be used ({error})."


@contextmanager
def plainly(path: Path | None = None):
    try:
        yield
    except (sqlite3.Error, OSError) as error:
        raise Damaged(trouble(error, path)) from error


@contextmanager
def sense():
    """For turning what the data file gave into figures, and nothing else, or what a caller gave would be called damage. SQLite can't see every kind, such as a month 91."""
    try:
        yield
    except (ValueError, TypeError, OverflowError) as error:
        raise Damaged(broken(truth())) from error


def text(sent: str) -> str:
    """As it can be saved. Yahoo can send half an emoji."""
    return sent.encode(errors="replace").decode()


def lock(path: Path) -> Path:
    path = path.resolve()
    return path.with_name(f"{path.name}.lock")


def barred(file: Path, error: OSError, what="open") -> Damaged:
    if error.errno == errno.ENOSPC:
        return Damaged(FULL)
    return Damaged(f"Argus couldn't {what} its lock file {file} ({error.strerror}), so check its permissions and its folder's.")


def handle(file: Path, alone: bool, make: bool) -> int | None:
    """A lock file, opened. None if it isn't there, and either isn't wanted or can't be made for a read. Nothing can be restored there either."""
    try:
        try:
            return os.open(file, os.O_RDONLY)
        except FileNotFoundError:
            if not make:
                return None
        try:
            return os.open(file, os.O_RDONLY | os.O_CREAT, 0o644)
        except OSError as error:
            if not alone and error.errno in (errno.EROFS, errno.EACCES, errno.EPERM):
                return None
            raise
    except OSError as error:
        raise barred(file, error) from error


@contextmanager
def turn(file: Path, alone=True, make=True):
    """Hold a lock file, with others or alone. Everyone who uses the data file holds its lock, and a restore holds it alone.

    SQLite's own lock can't do this. A program that opened the file just before a restore swapped it
    would take the new file's journal for its own, play it into the old file and delete it."""
    got = handle(file, alone, make)
    try:
        until = time.monotonic() + WAIT
        while got is not None:
            try:
                fcntl.flock(got, (fcntl.LOCK_EX if alone else fcntl.LOCK_SH) | fcntl.LOCK_NB)       # let go when it's closed, or the program is killed
                break
            except BlockingIOError:
                if time.monotonic() > until:
                    raise Damaged(ENGAGED) from None
                time.sleep(0.02)
        yield
    finally:
        if got is not None:
            fcntl.flock(got, fcntl.LOCK_UN)         # closing isn't enough if a child was forked meanwhile
            os.close(got)


@contextmanager
def opened(path: Path, mode: str, alone=False, of: Path | None = None):
    """The file, for one call. Mode is SQLite's: rw, or rwc to make it if it isn't there. `alone` is for a caller that already has it to itself, and `of` for a copy of another file, which is the one to name."""
    with nullcontext() if alone else turn(lock(path), alone=False, make=path.resolve() == truth().resolve()):      # no lock files beside backups and copies
        con = sqlite3.connect(f"{path.absolute().as_uri()}?mode={mode}", uri=True, timeout=WAIT, autocommit=True)
        try:
            yield con
        except UnicodeDecodeError as error:         # damage to a table's name or making. It isn't SQLite's error, but Python's in trying to say it
            raise Damaged(broken(of or path)) from error
        finally:
            con.close()         # undoes anything not committed


def begun(con) -> bool:
    """Whether the file has its tables. A first save that was stopped leaves an empty file."""
    filled = {name for name, in con.execute("select name from sqlite_master").fetchall()}       # before the version, or a first save in between would look like tables without one
    version = con.execute("pragma user_version").fetchone()[0]
    if filled and (version == 0 or "fetch" not in filled):
        raise Damaged(f"{con.execute('pragma database_list').fetchone()[2]} isn't a data file Argus made, so it was left alone.")
    if version > VERSION:
        raise Damaged("The data was saved by a newer Argus, so update Argus to use it.")
    return version == VERSION


def backups(path: Path, name=DAY) -> list[Path]:
    """A data file's daily backups, oldest first, or those set aside. Never another file's, or anything else in the folder."""
    path = path.resolve()
    folder = path.parent / "backups"
    try:
        names = os.listdir(folder)          # glob() would call a folder Argus can't look in empty
    except (FileNotFoundError, NotADirectoryError):
        if folder.is_symlink() or folder.exists():
            raise Damaged(f"{folder} should be a folder, but it's a file or a link that leads nowhere, so put that right first.")
        return []
    return [folder / each for each in sorted(names) if re.fullmatch(re.escape(path.stem) + name + r"\.db", each, re.ASCII)]


def fetches(path: Path) -> int | None:
    """How many downloads a file holds, or None if it can't be read."""
    return glance(path)[0]


def glance(path: Path) -> tuple[int | None, str | None]:
    """How many downloads a file holds, and when it was copied if it's a copy."""
    try:
        rows = answers(path, f"select count(*), ({COPIED}) from fetch", ())
    except (sqlite3.Error, OSError, Damaged):
        rows = None
    return rows[0] if rows else (None, None)


def sound(path: Path) -> dict[Path, int]:
    """The daily backups that can be read and aren't copies, with how many downloads each holds, fullest last. A wrong clock can give any of them the latest name."""
    seen = {file: glance(file) for file in backups(path)}
    return dict(sorted(((file, n) for file, (n, copied) in seen.items() if n is not None and not copied), key=lambda each: each[1]))


def fullest(path: Path) -> Path | None:
    """The daily backup with the most downloads, or failing that the same of those set aside. It waits for nobody."""
    def count(con) -> int | None:
        rows = con.execute(f"select count(*), ({COPIED}) from fetch").fetchall() if begun(con) else [(None, None)]
        return None if rows[0][1] else rows[0][0]
    for name in (DAY, ASIDE):
        if held := [(n, file) for file in backups(path, name) if (n := still(file, count)) is not None]:
            return max(held)[1]
    return None


def cure(path: Path, it="it") -> str:
    """What to do about a data file that's damaged or lost, which `it` names, or nothing if only its backups are in the way. This is said when something has already failed, so it never fails itself."""
    from argus import move          # it needs this module first
    folder = path.resolve().parent / "backups"
    try:
        if best := fullest(path):
            return f"Put the fullest backup back with: {command('backup', '--restore', str(best))}"
        spoiled = bool(backups(path) or backups(path, ASIDE))       # check_lost won't start afresh beside these
        then = "starts a new one from the old files and fetches the rest again" if own(path) and move.found(home()) else "starts afresh"
    except Damaged as error:
        return str(error)
    except Exception as error:
        return f"Argus couldn't look in {folder} for a backup ({error})."
    why = "None of its backups can be put back." if spoiled else "There's no backup."
    return f"{why if it else ''} Rename {' and '.join([it] * bool(it) + [f'the folder {folder}'] * spoiled)}, and Argus {then}.".strip()


def check_lost(path: Path) -> None:
    """For a file that's missing or empty. If it has backups, something destroyed it, and starting afresh would push them out."""
    if not (backups(path) or backups(path, ASIDE)):
        return
    raise Damaged(f"The data file {path} is missing or empty, {'but it has backups' if fullest(path) else 'and none of its backups can be put back'}. {cure(path, '')}")


def refuse_copy(marks: list[tuple], what: str, so: str) -> None:
    """Refuse a file with the mark that `copy` leaves."""
    if marks:
        when = datetime.fromisoformat(marks[0][0])
        raise Copy(f"{what} is a copy of the data from {when.day} {when:%B %Y}, so {so}.")


def seconds() -> int:
    """The clock, which numbers go on from when what was lost can't be told. Downloads are far fewer than one a second."""
    return int(time.time())


def believed(number) -> int | None:
    return number if isinstance(number, int) and 0 <= number < MOST else None


def reached(con, whole=False) -> int | None:
    """The highest number a file has given a download, or None if it can't be read. With `whole`, any damage counts, as it can lower the number and still be read."""
    try:
        if whole and con.execute("pragma integrity_check(1)").fetchall() != [("ok",)]:
            return None
        return believed(con.execute(REACHED).fetchone()[0]) if begun(con) else None
    except (sqlite3.Error, Damaged, ValueError, TypeError):         # damage can turn anything into anything
        return None


def still(path: Path, use):
    """What `use` gives with a file that nobody saves to, without waiting or playing a journal left beside it. None if it can't be read."""
    try:
        con = sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro&immutable=1", uri=True, autocommit=True)
    except sqlite3.Error:
        return None
    try:
        return use(con)
    except (sqlite3.Error, Damaged, ValueError, TypeError):         # damage can turn anything into anything
        return None
    finally:
        con.close()


def peek(path: Path) -> int:
    """The highest number such a file has given a download, or 0 if it can't be read."""
    return still(path, reached) or 0


def marked(file: Path) -> int:
    """The number in a lock file, or 0 if it has none to believe. It's there twice, so one that's spoiled or half written shows."""
    try:
        first, second = map(int, file.read_bytes().split())
        return (believed(first) or 0) if first == second else 0
    except (ValueError, FileNotFoundError):
        return 0


def jot(file: Path, number: int) -> None:
    """Note the highest number given in the lock file, which outlives a data file that's lost with no backup. The clock alone wouldn't do, as it can be set back.

    Written in place, as others hold the lock on this very file. Whoever writes has the data file to themselves."""
    try:
        with file.open("r+") as out:
            out.write(f"{number} {number}")
            out.truncate()
    except OSError as error:
        raise barred(file, error, "save to") from error


def mark(con, path: Path) -> None:
    """The same at the end of each save, before it's kept, so the note is never behind."""
    if (now := reached(con) or 0) > marked(lock(path)):
        jot(lock(path), now)


def signs(real: Path) -> list[int]:
    """The highest number told by each thing that shows there was a data file here: its note, its backups, the ones moved aside, and results. 0 if it tells none."""
    replaced = [file for file in real.parent.iterdir() if re.fullmatch(re.escape(real.stem) + REPLACED + r"\.db", file.name, re.ASCII)]
    told = [*map(peek, [*backups(real), *backups(real, ASIDE), *replaced])]
    told += [0] * (real.parent / "backups").exists()
    told += [upto] if (upto := marked(lock(real))) else []
    for result in (home() / "tickers").glob("*/result.json"):
        with suppress(OSError):
            told += [believed(int(number)) or 0 for number in re.findall(rb'"data": ?([0-9]{1,15})\b', result.read_bytes())]      # far quicker than reading it all as JSON
    return told


def number(new: Path, real: Path, had: int | None) -> None:
    """Have the file about to be put back number its downloads from above any ever given, as results and agents name them by number. `had` is what the one it replaces had reached.

    That's not enough if it can't be read, or is below what something else tells, as when it was itself copied there by hand. Then the clock counts too."""
    known = max(signs(real), default=0)
    floor = max(known, peek(new), had or 0, seconds() if had is None or had < known else 0)
    jot(lock(real), floor)
    with opened(new, "rw") as con:
        con.execute("insert or replace into about values('numbered_upto', ?)", (str(floor),))


def begin(con, floor: int) -> None:
    """Fill a new file, inside the caller's transaction. Its downloads are numbered from above `floor`."""
    con.executescript(TABLES)
    con.executemany("insert into source values(?, ?, ?, ?)", SOURCES)
    if floor:
        con.execute("insert into about values('numbered_upto', ?)", (str(floor),))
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
        if not path.exists():
            check_lost(path)        # before opening makes an empty one
        trace = path.exists() or lock(path).exists()        # and its lock file
    with plainly(), opened(path, "rwc") as con:
        begun(con)          # refuses a file that isn't ours before a setting can change it
        for setting in ("journal_mode=delete", "synchronous=full", "fullfsync=on", "foreign_keys=on"):       # the third as a Mac's ordinary sync can lose a save in a power cut
            con.execute(f"pragma {setting}")
        con.execute("begin immediate")          # the others wait here, so what's held can't change under a save
        if not begun(con):
            check_lost(path)
            before = signs(path.resolve())
            begin(con, max([*before, seconds()]) if before or trace else 0)
            if own(path):
                move_in(con)
            mark(con, path)
            con.execute("commit")           # by itself, so a save that's refused can't undo it
            con.execute("begin immediate")
        refuse_copy(con.execute(COPIED).fetchall(), "This", "nothing can be saved to it")
        yield con
        mark(con, path)
        con.execute("commit")


def look(path: Path, use):
    """What `use` gives with the file open to read, all of it as of one moment. None if there's no file or nothing was ever kept in it."""
    try:
        path.stat()             # exists() would call a folder Argus can't look in empty
        with opened(path, "rw") as con:
            con.execute("pragma query_only=on")     # not mode=ro, which can't put right a save that was killed
            con.execute("begin")
            if begun(con):
                return use(con)
    except FileNotFoundError:
        pass
    check_lost(path)
    return None


def answers(path: Path, question: str, values: tuple) -> list[tuple] | None:
    return look(path, lambda con: con.execute(question, values).fetchall())


@plainly()
def see(use):
    """The same for the data file. None is made unless there are old files to move into it."""
    from argus import move          # it needs this module first
    path = place()
    got = look(path, use)
    if got is None and own(path) and move.found(home()):
        with saving():
            pass
        got = look(path, use)
    return got


def ask(question: str, *values) -> list[tuple]:
    """Read rows. No file is the same as no rows."""
    return see(lambda con: con.execute(question, values).fetchall()) or []


def moved_upto() -> int | None:
    """The last fetch that came from the old files, or 0 if none did. None if this file never took them in."""
    found = ask("select value from about where key = 'moved_upto'")
    with sense():
        return int(found[0][0]) if found else None


@cache
def versions() -> tuple[str, str]:
    return metadata.version("argus"), metadata.version("yfinance")


def stamp(at: datetime) -> str:
    """UTC, always the same length, so text sorts by time."""
    if at.tzinfo is None:
        raise ValueError("a fetch's time needs a time zone")
    return at.astimezone(timezone.utc).isoformat(timespec="microseconds")


def calendar(rows: list[tuple]) -> pd.DatetimeIndex:
    days = pd.to_datetime([row[0] for row in rows], format="%Y-%m-%d").as_unit("us").rename("Date")     # no rows would be seconds
    if not days.is_unique:
        raise ValueError("a day is there twice")
    return days


@sense()
def table(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(np.array([row[1:] for row in rows], float).reshape(-1, len(COLUMNS)), calendar(rows), COLUMNS)


@sense()
def line(rows: list[tuple]) -> pd.Series:
    """Closes by day."""
    return pd.Series(np.array([close for _, close in rows], float), calendar(rows), name="Close")


def crc(held: pd.DataFrame | pd.Series) -> int:
    """A checksum of the days and values, the same whether they were sent or read back."""
    values = held.to_numpy(float)
    return zlib.crc32(np.where(np.isnan(values), np.nan, values + 0.0).tobytes(), zlib.crc32(held.index.as_unit("us").asi8.tobytes()))       # SQLite keeps no minus zero, and only one kind of nothing


def whole(said: tuple, seal: tuple) -> int:
    """Of JSON in plain ASCII, as what repr gives for a character depends on the Python."""
    return zlib.crc32(json.dumps((*said, *seal)).encode())


def proved(row: tuple) -> tuple[Fetch, Seal]:
    """A fetch and its seal, if both are as they were saved."""
    said, (at, *seal, total) = row[:9], row[9:]
    if (at, total) != (said[3], whole(said, seal)):         # the last has the fetch's number in it
        raise ValueError("not as it was saved")
    return Fetch(*said[:3], datetime.fromisoformat(at), *said[4:8], json.loads(said[8])), Seal(*seal)


def proof(con, ticker: str, what: str, upto: int = NEWEST) -> tuple[Fetch, Seal] | None:
    """A ticker's newest fetch of a kind and its seal."""
    rows = con.execute(SEAL, (ticker, what, upto)).fetchall()
    with sense():
        return proved(rows[0]) if rows else None


def matched(held, sum: int):
    with sense():
        if crc(held) != sum:
            raise ValueError("not as it was saved")
    return held


def due(con, ticker: str, upto: int = NEWEST) -> Seal:
    """What reading a ticker's history and closes should give as of a fetch. The closes come with a history and by themselves."""
    prices, closes = (proof(con, ticker, what, upto) for what in ("prices", "closes"))
    seal = prices[1] if prices else Seal(days=0)
    return replace(seal, closes=closes[1].closes) if closes and (not prices or closes[0].id > prices[0].id) else seal


def history(con, ticker: str, upto: int = NEWEST) -> pd.DataFrame:
    """The whole history as of a fetch, checked against its seal."""
    return matched(table(con.execute(PRICES, (ticker, upto)).fetchall()), due(con, ticker, upto).body)


def ends(con, ticker: str, upto: int = NEWEST) -> pd.Series:
    """The same for the closes."""
    return matched(line(con.execute(CLOSES, (ticker, upto)).fetchall()), due(con, ticker, upto).closes)


def over(old, new):
    """What's held once the new days are in place."""
    return pd.concat([old[~old.index.isin(new.index)], new]).sort_index()


def add_rows(con, ticker: str, fetch: int, frame: pd.DataFrame) -> None:
    con.executemany("insert into price values(?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?)",
                    [(ticker, day, fetch, *values) for day, values in zip(frame.index.strftime("%Y-%m-%d"), frame.to_numpy().tolist())])


def add_fetch(con, source: str, what: str, ticker: str, at: str, facts: dict, said, seal: Seal) -> int:
    """Fetches go in by date, or an older download would pass for the newest. The seal goes in with it."""
    last = con.execute("select max(at) from fetch where ticker = ? and what = ?", (ticker, what)).fetchone()[0]
    with sense():
        when = datetime.fromisoformat(last) if last and at < last else None
    if when:
        raise Late(f"Argus already has a newer download for {ticker}, from {when.day} {when:%B %Y}, so this one wasn't saved.")
    said = json.dumps(list(said), ensure_ascii=False)
    fetch = con.execute(         # numbered here, as SQLite would give a number lost in a restore to another download
        f"insert into fetch(id, source, what, ticker, at, name, kind, currency, timezone, said, argus, yfinance) values(({REACHED}) + 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (source, what, ticker, at, *(facts[key] for key in FACTS), said, *versions())).lastrowid
    con.execute("insert into seal values(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (ticker, what, fetch, at, *astuple(seal), whole((fetch, ticker, what, at, *(facts[key] for key in FACTS), said), astuple(seal))))
    return fetch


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
    if frame is None:
        return add_fetch(con, source, "prices", ticker, at, facts, said, due(con, ticker))
    new, old, closes = frame[COLUMNS].astype(float), history(con, ticker), ends(con, ticker)        # checked, or damage would be sealed as if it were sent
    same = np.isclose(new, old.reindex(new.index), rtol=NOISE, atol=0, equal_nan=True).all(axis=1) & new.index.isin(old.index)
    beaten = (new.Close > 0) & moved(new.Close, closes)       # by a close since, so it's sent again
    rows = new[~same | beaten]
    held, days = over(old[old.index.isin(new.index)], rows), sorted(new.index.strftime("%Y-%m-%d"))
    fetch = add_fetch(con, source, "prices", ticker, at, facts, said, Seal(days[0], days[-1], len(days), crc(held), crc(over(closes, rows.Close[rows.Close > 0]))))
    add_rows(con, ticker, fetch, rows)
    con.executemany("insert into price(ticker, day, fetch, gone) values(?, ?, ?, 1)",
                    [(ticker, day, fetch) for day in old.index.difference(new.index).strftime("%Y-%m-%d")])
    return fetch


def keep_closes(con, ticker: str, close: pd.Series, facts: dict, at: str, said, source="yahoo", noise=NOISE[0]) -> int:
    held = ends(con, ticker)
    new = close[moved(close, held, noise)].astype(float)
    fetch = add_fetch(con, source, "closes", ticker, at, facts, said, Seal(closes=crc(over(held, new[new > 0]))))
    add_rows(con, ticker, fetch, new.to_frame("Close").reindex(columns=COLUMNS))
    return fetch


def packed(reply: dict) -> bytes:
    return gzip.compress(json.dumps(reply, ensure_ascii=False, separators=(",", ":")).encode())


def checksum(form: str, body: bytes) -> int:
    return zlib.crc32(body, zlib.crc32(form.encode()))


def keep_reply(con, ticker: str, body: bytes, facts: dict, at: str, said, source="yahoo", form="yahoo") -> int:
    fetch = add_fetch(con, source, "reply", ticker, at, facts, said, Seal(body=checksum(form, body)))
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


def upto_(version: int | None) -> int:
    """The last fetch to look at. A result's own version can be spoiled, and SQLite takes no number past NEWEST."""
    return NEWEST if version is None else min(max(version, 0), NEWEST)


def newest(ticker: str, what: str, upto: int | None = None) -> Fetch | None:
    got = see(lambda con: proof(con, ticker, what, upto_(upto)))
    return got and got[0]


def latest(ticker: str, what="prices") -> Fetch | None:
    return newest(ticker, what)


def prices(ticker: str, upto: int | None = None, gone=False) -> pd.DataFrame:
    """The whole history held as of a fetch. With gone, days since dropped are there too, at their last price."""
    def use(con):
        held = history(con, ticker, upto_(upto))
        for fetch, in con.execute("select distinct fetch from price where ticker = ? and fetch <= ? and gone <> 0 order by fetch desc", (ticker, upto_(upto))).fetchall() if gone else ():
            held = over(history(con, ticker, fetch - 1), held)          # from before each drop, as that can be checked
        return held
    got = see(use)
    return table([]) if got is None else got


def closes(ticker: str, upto: int | None = None) -> pd.Series:
    """The newest close sent for every day there's been one, in a whole history or not, as of a fetch."""
    got = see(lambda con: ends(con, ticker, upto_(upto)))
    return line([]) if got is None else got


def answer(con, ticker: str, upto: int = NEWEST) -> tuple[Fetch, str, dict] | None:
    if not (got := proof(con, ticker, "reply", upto)):
        return None
    fetch, seal = got
    try:
        form, body = con.execute("select form, body from reply where fetch = ?", (fetch.id,)).fetchall()[0]
        if checksum(form, body) != seal.body:
            raise ValueError("not as it was saved")
        return fetch, form, json.loads(gzip.decompress(body))
    except (IndexError, TypeError, AttributeError, OSError, EOFError, ValueError, zlib.error) as error:
        raise Damaged(f"The company reply saved for {ticker} is damaged. {cure(truth(), str(truth()))}") from error


def reply(ticker: str, upto: int | None = None) -> tuple[Fetch, str, dict] | None:
    """The newest company reply as of a fetch, and its form."""
    return see(lambda con: answer(con, ticker, upto_(upto)))


def form(fetch: int) -> str | None:
    """What kind of company reply a fetch gave: `yahoo` for a whole one, or `facts` for the figures kept before the store."""
    found = ask("select form from reply where fetch = ?", fetch)
    return found[0][0] if found else None


def as_of(ticker: str, day: date, what="prices") -> int | None:
    """The last fetch on or before a day, in UTC."""
    rows = ask("select (select max(id) from fetch where ticker = ?1 and what = ?2 and substr(at, 1, 10) <= ?3),"
               " (select max(fetch) from seal where ticker = ?1 and what = ?2 and substr(at, 1, 10) <= ?3)", ticker, what, f"{day:%Y-%m-%d}")
    fetch, sealed = rows[0] if rows else (None, None)
    if fetch != sealed:
        raise Damaged(broken(truth()))
    return fetch


def lost_before(ticker: str, what: str) -> bool:
    """Whether any download before the ticker's first was lost, and so could have been the ticker's."""
    first = "(select min(id) from fetch where ticker = ?1 and what = ?2)"
    return bool(ask(f"select {first} - 1 > (select count(*) from fetch where id < {first})", ticker, what)[0][0])


def lost_after(fetch: Fetch) -> bool:
    """Whether any download between this one and the ticker's next was lost in a restore, and so could have been the ticker's. Every number was given once, so a gap shows it."""
    after = f"coalesce((select min(id) from fetch where ticker = ?2 and what = ?3 and id > ?1), ({REACHED}) + 1)"
    return bool(ask(f"select {after} - ?1 - 1 > (select count(*) from fetch where id > ?1 and id < {after})", fetch.id, fetch.ticker, fetch.what)[0][0])


def every() -> list[tuple[Fetch, Seal]]:
    """Every ticker's newest prices fetch, and its seal."""
    rows = ask(HELD)
    with sense():
        return [proved(row) for row in rows]


def held() -> list[dict]:
    """Every ticker with prices, what it is, and when it was last fetched."""
    return [{"ticker": fetch.ticker, "first": date.fromisoformat(seal.first), "last": date.fromisoformat(seal.last), "days": seal.days,
             "fetched": fetch.at, "name": fetch.name, "kind": fetch.kind, "currency": fetch.currency} for fetch, seal in every() if seal.days]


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
    """Add to what's waiting. One already tried waits again. Those not named are on the daily list, unless told otherwise. Listed says these finish that list, which happens once."""
    at = stamp(at)
    with saving() as con:
        if listed and not con.execute("insert or ignore into about values('listed_at', ?)", (at,)).rowcount:
            return
        con.executemany("insert into job(ticker, what, state, asked, named, daily) values(?, ?, 'waiting', ?, ?, ?) on conflict(ticker, what)"
                        " do update set asked = iif(state = 'waiting' and tried is null, asked, excluded.asked),"
                        " named = coalesce(named, excluded.named), daily = max(daily, excluded.daily), said = iif(state = 'waiting', said, null), state = 'waiting'",
                        [(ticker, what, at, at if named else None, not named if daily is None else daily) for ticker in tickers])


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
            con.execute("insert or replace into about values('turn', ?), ('doing', ?)", ("named" if named else "daily", ticker))
        else:
            con.execute("delete from about where key = 'doing'")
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
        con.execute("delete from about where key = 'doing'")


def jobs(state: str | None = None) -> list[Job]:
    """In the order they're done, though named ones take turns with the rest, and any that stopped the collector wait behind them: named ones, ones never tried, ones that couldn't be reached, then by the last try. So all take turns, however early runs end."""
    rows = ask("select ticker, what, state, asked, tried, said, named, daily, begun from job where ?1 is null or state = ?1"
               " order by named nulls last, tried is not null, state = 'waiting' and said is not null desc, tried, asked, what, ticker", state)
    with sense():
        return [Job(ticker, what, now, datetime.fromisoformat(asked), tried and datetime.fromisoformat(tried), said, named is not None, bool(daily), begun and datetime.fromisoformat(begun))
                for ticker, what, now, asked, tried, said, named, daily, begun in rows]


def fetched() -> list[tuple[str, datetime]]:
    """Every ticker with prices, and when they were last fetched, oldest first."""
    return sorted(((fetch.ticker, fetch.at) for fetch, _ in every()), key=lambda each: each[::-1])


def existing(use: str) -> Path:
    """The file, by its real name, once there's something in it."""
    if not ask("select 1 from source"):
        raise Damaged(f"Argus has no data yet, so there's nothing to {use}.")
    return place().resolve()


@contextmanager
def duplicate(path: Path, folder: Path):
    """A checked copy of a data file under a temporary name, to be renamed once the caller is happy with it too."""
    with plainly(folder):
        handle, name = tempfile.mkstemp(dir=folder, prefix=".argus.", suffix=".tmp")
        os.close(handle)
    try:
        with plainly(path), opened(path, "rw") as old, opened(Path(name), "rw", of=path) as new:
            old.execute("pragma query_only=on")
            old.execute("begin")
            if not begun(old):          # its first look takes the lock, which backup() would wait for without end
                raise Damaged(f"{path} is empty, so it wasn't used.")
            old.backup(new)
        with plainly(path), opened(Path(name), "rw", of=path) as new:        # after letting go of the old one, so nobody waits for this
            if new.execute("pragma integrity_check(1)").fetchall() != [("ok",)]:
                raise Damaged(broken(path))
            for question, count in ((PRICES, 2), (CLOSES, 2), (REACHED, 0), ("select * from reply", 0), ("select * from job", 0)):
                new.execute(f"explain {question}", (0,) * count)          # the check above doesn't see damage to a table's or column's name
            try:
                for ticker, what in new.execute("select ticker, what from fetch union select ticker, what from seal").fetchall():
                    if what == "reply":
                        answer(new, ticker)
                    else:
                        proof(new, ticker, what), what == "prices" and history(new, ticker), ends(new, ticker)
            except Damaged as error:
                raise Damaged(broken(path)) from error
        yield Path(name)
    finally:
        Path(name).unlink(missing_ok=True)


def spare(path: Path, why: str, now: datetime) -> Path:
    """A name to move a data file to that no other has, nor its journal."""
    stem, n = f"{path.stem}.{why}-{now.astimezone():%Y-%m-%d-%H%M%S}", 1
    other = path.with_name(f"{stem}.db")
    while other.exists() or Path(f"{other}-journal").exists():
        n += 1
        other = path.with_name(f"{stem}-{n}.db")
    return other


def tidy(folder: Path) -> None:
    """Clear what a backup left when it was killed, once no backup can still be using it."""
    for file in folder.iterdir():
        if re.fullmatch(UNFINISHED, file.name) and time.time() - file.stat().st_mtime > 24 * 60 * 60:
            file.unlink()


def refusal(path: Path) -> Path:
    """Where it's noted that a data file was too damaged to back up, as nothing can be saved in the file itself."""
    return path.parent / "backups" / f".{path.name}.refused"


def refused() -> str | None:
    """When and why the last backup was refused for damage, if it was and that data file is still the one in use."""
    path = place().resolve()
    try:
        file, _, why = refusal(path).read_text(errors="replace").partition(" ")
        return why if file == str(path.stat().st_ino) else None
    except OSError:
        return None


def unsaved() -> bool:
    """Whether there are downloads that no daily backup has."""
    path = place().resolve()
    held, copied = glance(path) if path.exists() else (0, None)
    return not copied and (held or 0) > max(sound(path).values(), default=0)


def backup(day: date) -> Path:
    """Keep a checked copy of the whole file, named for the day, and the newest seven of them. A damaged file is refused, and every backup stays."""
    try:
        return keep_backup(existing("back up"), day)
    except Damaged as error:
        path = place().resolve()
        if not str(error).startswith(hurt()):
            raise
        why = f"{hurt()}, so it wasn't backed up. {cure(path)}"
        with suppress(OSError):
            refusal(path).write_text(f"{path.stat().st_ino} The backup on {day.day} {day:%B %Y} was refused. {why}")
        raise Damaged(why) from error


def keep_backup(path: Path, day: date) -> Path:
    folder = path.parent / "backups"
    target = folder / f"{path.stem}-{day:%Y-%m-%d}.db"
    with plainly(folder):
        backups(path)           # says so if the folder isn't one
        folder.mkdir(exist_ok=True)
    # With the first, nothing is restored meanwhile, though others can read and save. The second is for one backup at a time.
    with plainly(folder), turn(lock(path), alone=False), turn(folder / ".lock"):
        tidy(folder)
        held = sound(path)
        with duplicate(path, folder) as new:
            holds, copied = glance(new)
            refuse_copy([(copied,)] if copied else [], "This", "it isn't backed up")
            last, most = [*held.items()][-1] if held else (None, 0)
            if holds < most:            # rows are only ever added. It also means a backup removed below never holds more than this one
                raise Damaged(f"The data file holds {holds} download{'s' * (holds != 1)}, but {last.name} has {most}, so some were lost and it wasn't backed up."
                              f" {cure(path)}")
            os.replace(new, target)
        with suppress(OSError):
            refusal(path).unlink()
        for old in [file for file in backups(path) if file != target][:1 - KEPT]:
            old.unlink(missing_ok=True)
    return target


def unwritable(path: Path) -> bool:
    """Whether the byte that says which SQLite may save to a file is damaged. SQLite then calls it read-only, not damaged."""
    with path.open("rb") as file:
        return file.read(19)[18:] not in (b"\1", b"\2")


def restore(path: Path, now: datetime, say=lambda text: None) -> Path | None:
    """Put a backup back. What was there is moved aside, and this returns where, or None if nothing was. `say` hears of any backups set aside."""
    with plainly():
        real = place().resolve()
        real.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            raise Damaged(f"There's no file {path}.")
        if real.exists() and path.samefile(real):
            raise Damaged(f"{path} is the data file itself, so there's nothing to put back.")
    with duplicate(path, real.parent) as new, plainly():        # checked before taking the lock, as that can take several seconds
        refuse_copy(answers(new, COPIED, ()), str(path), "it can't be restored, or nothing could be saved afterwards")
        with turn(lock(real)):
            if not real.exists():
                number(new, real, None)
                old, aside = None, swap(new, real, None, now)
            else:
                was = real.stat()
                with opened(real, "rw", alone=True) as con:
                    try:
                        con.execute("begin exclusive")          # puts right a save that was killed, and keeps out programs that aren't Argus
                    except sqlite3.Error as error:
                        if kind(error) not in BROKEN and not unwritable(real):
                            raise           # nobody can be saving to a damaged one
                    if not os.path.samestat(was, real.stat()):
                        raise Damaged(SWAPPED)          # the lock is on a file that's no longer the one in use
                    number(new, real, reached(con, whole=True))
                    old = spare(real, "replaced", now)
                    aside = swap(new, real, old, now)
        with suppress(OSError):
            refusal(real).unlink()
    for file, to in aside.items():
        say(f"{file.name} has more downloads than {path.name}, so it's now called {to.name}, and is never cleared away.")
    return old


def swap(new: Path, real: Path, old: Path | None, now: datetime) -> dict[Path, Path]:
    """Put `new` in place of the file, which gets the name `old` if there is one. Killed anywhere in here, the file is still the old one or already the new one, whole.

    Backups with more in them than `new` would stop new ones, and fall out of the seven with what only they hold, so they get another name. This says which."""
    holds, journal, moved, aside = fetches(new), Path(f"{real}-journal"), {}, {}
    if old:
        os.link(real, old)          # a second name, so there's never a moment without a file
    try:
        for file, n in sound(real).items():
            if n > holds:
                aside[file] = file.rename(spare(file, "kept", now))
        if journal.exists() and (old or not real.exists()):
            moved[journal] = journal.rename(f"{old or spare(real, 'replaced', now)}-journal")       # or SQLite would play it into the new file
        if old:
            os.replace(new, real)
        else:
            try:
                os.link(new, real)          # fails if another program has just made one
            except FileExistsError:
                raise
            except OSError:         # some disks have no hard links
                os.replace(new, real)
    except Exception as error:
        for file, to in (moved | aside).items():
            to.rename(file)
        if old:
            old.unlink()
        raise Damaged(SWAPPED) if isinstance(error, FileExistsError) else error
    return aside


def copy(path: Path, now: datetime) -> None:
    """A copy to read elsewhere, marked with its date so that nothing is ever saved to it."""
    real, taken = existing("copy"), Damaged(f"{path} already exists, so nothing was copied.")
    if path.exists() or path.is_symlink():
        raise taken
    if not path.parent.is_dir():
        raise Damaged(f"There's no folder {path.parent}, so nothing was copied.")
    with duplicate(real, path.parent) as new, plainly(path):
        with opened(new, "rw") as con:
            con.execute("insert or ignore into about values('copied_at', ?)", (stamp(now),))        # a copy of a copy keeps the first date
        try:
            try:
                os.link(new, path)          # unlike a rename, never lands on a file made meanwhile
            except FileExistsError:
                raise
            except OSError:         # some USB sticks have no hard links
                open(path, "x").close()
                os.replace(new, path)
        except FileExistsError as error:
            raise taken from error
