"""Moves what Argus kept before the store into it, once, and checks that it arrived. The old files are only ever read."""
import errno
import json
import os
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from argus import data, rates, store
from argus.files import truth

NAMES = {"closes": "rates", "prices": "prices", "reply": "company figures"}
FILES = {"prices": ("info.json", "prices.csv"), "reply": ("facts.json",)}       # in a ticker's folder
ITS_OWN = (errno.ENOENT, errno.EISDIR, errno.ENOTDIR, errno.ELOOP, errno.EIO)        # faults of one file, not ones that can pass. EIO is a bad spot on the disk


@dataclass(frozen=True)
class Old:
    """Something kept before the store: what it is there, whose, and the folder or file it's in."""
    what: str
    ticker: str
    path: Path

    def __str__(self) -> str:
        whose = self.ticker.removesuffix("=X") if self.what == "closes" else self.ticker
        return f"{whose}'s old {NAMES[self.what]}"


def stopped(error: OSError, path: Path) -> store.Damaged:
    """A skipped file is never tried again, so a fault that can be put right or can pass stops everything."""
    path = error.filename or path
    if isinstance(error, PermissionError):
        return store.Damaged(f"Argus couldn't open {path}, so check its permissions and try again.")
    return store.Damaged(f"Argus couldn't read {path} ({error.strerror}), so try again soon.")


def names(folder: Path, instead: list[str] | None = None) -> list[str]:
    """What's in a folder, hidden files aside. `instead` is what to say of one that can't ever be listed."""
    try:
        return sorted(name for name in os.listdir(folder) if not name.startswith("."))
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError as error:
        if instead is not None and error.errno in ITS_OWN:
            return instead
        raise stopped(error, folder) from error


def found(home: Path) -> list[Old]:
    """Everything kept before the store: rates, then prices, then figures."""
    closes = [Old("closes", rates.pair(name.removesuffix(".json")), home / "rates" / name) for name in names(home / "rates") if name.endswith(".json")]
    every = [name for files in FILES.values() for name in files]        # so a folder that can't be listed is named, not passed over
    folders = {ticker: (home / "tickers" / ticker, names(home / "tickers" / ticker, every)) for ticker in names(home / "tickers")}
    prices = [Old("prices", ticker, folder) for ticker, (folder, inside) in folders.items() if {*FILES["prices"]} & {*inside}]
    return closes + prices + [Old("reply", ticker, folder / "facts.json") for ticker, (folder, inside) in folders.items() if "facts.json" in inside]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def moment(text: str) -> datetime:
    """Argus always wrote UTC, so that's what a time without a zone is."""
    at = datetime.fromisoformat(text)
    return (at if at.tzinfo else at.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def old_rates(path: Path) -> tuple[pd.Series, dict, datetime, list[str]]:
    saved = load(path)
    close = pd.Series(saved["close"], index=pd.to_datetime(saved["dates"], format="%Y-%m-%d"), dtype=float)
    return close, dict.fromkeys(store.FACTS, ""), moment(saved["checked"]), []


def old_prices(folder: Path) -> tuple[pd.DataFrame, dict, datetime, list[str]]:
    info = load(folder / "info.json")
    frame = pd.read_csv(folder / "prices.csv", index_col=0)
    if not (folder / "prices.csv").read_bytes().endswith(b"\n"):
        raise ValueError("cut short, as Argus always ended the last line")
    frame.index = pd.to_datetime(frame.index, format="%Y-%m-%d")
    said = list(info["said"])
    if list(frame.columns) != store.COLUMNS or not all(isinstance(note, str) for note in said):
        raise ValueError("not prices Argus saved")
    return frame.astype(float), {key: store.text(info[key]) for key in store.FACTS}, moment(info["checked"]), [store.text(note) for note in said]


def old_figures(path: Path) -> tuple[dict, dict, datetime, list[str]]:
    """They have only a date, which is in UTC."""
    saved = load(path)
    if "years" not in saved:
        raise ValueError("not figures Argus saved")
    return saved, dict.fromkeys(store.FACTS, ""), datetime.combine(date.fromisoformat(saved["date"]), time(), timezone.utc), []


READERS = {"closes": old_rates, "prices": old_prices, "reply": old_figures}


def read(old: Old) -> tuple[pd.Series | pd.DataFrame | dict, dict, datetime, list[str]] | None:
    """What was sent, the facts, when, and what was said of it. None if it's damaged, whatever way.

    A fault that can pass raises, as that says nothing about the file."""
    try:
        sent, facts, at, said = READERS[old.what](old.path)
        if data.clean(old.ticker) != old.ticker:
            return None         # a folder someone copied by hand
        store.check(None if old.what == "reply" else sent, facts)
        return sent, facts, at, said
    except MemoryError as error:
        raise store.Damaged(store.trouble(error)) from error
    except OSError as error:
        if error.errno in ITS_OWN:
            return None
        raise stopped(error, old.path) from error
    except Exception:
        return None


def by_age(files: list[Old]) -> list[Old]:
    """A tested currency's rates go last if they're newer than its prices, so the newest close Yahoo sent stays the newest."""
    prices = {old.ticker: old for old in files if old.what == "prices"}
    newer = [old for old in files if old.what == "closes" and old.ticker in prices
             and (mine := read(old)) and (tested := read(prices[old.ticker])) and mine[2] > tested[2]]
    return [old for old in files if old not in newer] + newer


def everything(home: Path, add) -> None:
    """Hand each old download to `add`, at its own time. One that can't go in is left for `check` to name."""
    now = datetime.now(timezone.utc)
    for old in by_age(found(home)):
        if got := read(old):
            sent, facts, at, said = got
            try:
                add(old.what, old.ticker, sent, facts, min(at, now), said)      # a time in the future would have every new download refused
            except store.Damaged:
                raise
            except Exception:
                continue


def apart(sent: pd.Series | pd.DataFrame, held: pd.Series | pd.DataFrame) -> int:
    """How many days aren't the same in both, to the last digit."""
    days = sent.index.union(held.index)
    a, b = (np.asarray(x.reindex(days), float).reshape(len(days), -1) for x in (sent, held))
    same = ((a == b) | np.isnan(a) & np.isnan(b)).all(axis=1) & (days.isin(sent.index) == days.isin(held.index))
    return int((~same).sum())


def unlike(old: Old, got: tuple, fetch: store.Fetch):
    """A sentence for each way an old file's contents, its time aside, aren't what one fetch gave."""
    sent, facts, _, said = got
    if old.what == "reply":
        if store.reply(old.ticker, fetch.id)[2] != sent:
            yield f"{old} differ from those held."
    else:
        held = store.prices(old.ticker, fetch.id) if old.what == "prices" else store.closes(old.ticker, fetch.id)
        if old.what == "closes":
            held = held[held.index.isin(sent.index)]        # the others came with prices moved before them
        if days := apart(sent, held):
            yield f"{old} differ from those held on {days} {'day' if days == 1 else 'days'}."
    if (facts, said) != ({key: getattr(fetch, key) for key in store.FACTS}, fetch.said):
        yield f"{old.ticker}'s old name, kind, currency, time zone or notes differ from those held."


def differences(old: Old, upto: int):
    """A sentence for each way an old file isn't what the store held once everything had moved, by fetch `upto`."""
    got, fetch = read(old), store.newest(old.ticker, old.what, upto)
    if got is None:
        yield f"{old} can't be read any more, so they weren't compared." if fetch else f"{old} couldn't be read, so they weren't moved."
    elif fetch is None:
        yield f"{old} weren't moved."
    else:
        yield from unlike(old, got, fetch)
        at = got[2]
        if at != fetch.at:
            yield f"{old} are dated {data.day(at)} {at:%H:%M} UTC, but are held as from {data.day(fetch.at)} {fetch.at:%H:%M} UTC."


def check(home: Path) -> list[str]:
    """Every old file against what the store held from the move, whatever has been downloaded since."""
    files = found(home)
    upto = store.moved_upto()
    if files and upto is None:
        return [f"The old files weren't moved into {truth()}, so there's nothing to compare."]
    return [line for old in files for line in differences(old, upto)]


def stored(old: Old, upto: int) -> bool:
    """Whether the store holds just what an old file has now. An older Argus may have written it since the move."""
    fetch, got = store.newest(old.ticker, old.what, upto), read(old)
    return bool(fetch and got) and not any(unlike(old, got, fetch))


def unmoved(home: Path, ticker: str) -> list[str]:
    """The files in a ticker's folder that the store doesn't hold, so nobody deletes the only copy. Moves them first if that's still to come."""
    files = [old for old in found(home) if old.ticker.upper() == ticker and old.what in FILES]      # a Mac's disk may ignore case
    if files and not store.own(store.place()):
        raise store.Damaged(f"{ticker}'s old files haven't been moved into {truth()}, so it wasn't removed.")
    upto = store.moved_upto() or 0
    lost = [name for old in files if not stored(old, upto) for name in FILES[old.what]]
    return [name for name in names(data.folder(ticker)) if name in lost]
