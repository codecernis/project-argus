"""Watchlists: the sets of tickers Kyle keeps. Only what was chosen is saved, never results."""
import json
import secrets
from datetime import datetime

from argus import data
from argus.compare import CURRENCIES, FULL, MOST
from argus.files import home, write_json

LONGEST = 40
UNREAD = "Argus couldn't read that watchlist."


class Refused(Exception):
    """Its text is one plain sentence for Kyle."""


def title(name) -> str:
    if not isinstance(name, str):
        raise Refused(UNREAD)
    name = name.strip()
    try:
        name.encode()      # half an emoji would save, and then the app couldn't read the file
    except UnicodeError:
        raise Refused(UNREAD) from None
    if not name:
        raise Refused("A watchlist needs a name.")
    if len(name.splitlines()) > 1:
        raise Refused("A name has to fit on one line.")
    if len(name) > LONGEST:
        raise Refused(f"A name can have {LONGEST} characters at most.")
    return name


def sound(mix, count: int) -> bool:
    if not isinstance(mix, dict) or set(mix) != {"weights", "strategy", "reset"} or not 2 <= count <= FULL:
        return False
    weights = mix["weights"]
    return (isinstance(weights, list) and len(weights) == count
            and all(type(w) is int and 0 <= w <= 100 and w % 5 == 0 for w in weights) and sum(weights) == 100
            and isinstance(mix["strategy"], str) and mix["strategy"] != "" and type(mix["reset"]) is bool)


def chosen(asked: dict) -> dict:
    """A list's name, tickers, currency and mix, tidied, or why it can't be kept."""
    name, tickers, currency, mix = title(asked.get("name")), asked.get("tickers"), asked.get("currency"), asked.get("mix")
    if not isinstance(tickers, list) or len(tickers) < 2:
        raise Refused("A watchlist needs two tickers or more.")
    if len(tickers) > MOST:
        raise Refused("Eight tickers is the most.")
    if not all(isinstance(t, str) for t in tickers):
        raise Refused(UNREAD)
    tickers = [data.clean(t) for t in tickers]
    if len(set(tickers)) < len(tickers):
        raise Refused("The same ticker is in the list twice.")
    if currency not in CURRENCIES:
        raise Refused("Argus can't compare in that currency.")
    if mix is not None and not sound(mix, len(tickers)):
        raise Refused("A mix needs two to four tickers, with a weight for each in steps of 5 that add up to 100.")
    return {"name": name, "tickers": tickers, "currency": currency, "mix": mix}


def whole(entry) -> dict | None:
    """One list from the file as it should be, or None if it isn't sound."""
    try:
        ident, kept = entry["id"], chosen(entry)
        ident.encode()
    except (Refused, data.NoData, AttributeError, KeyError, TypeError, UnicodeError):
        return None
    if not isinstance(ident, str) or not ident or any(entry.get(k) != v for k, v in kept.items()):
        return None
    return {"id": ident} | kept


def not_a_number(word):
    raise ValueError(word)      # the app can't read NaN or Infinity


def read(path) -> tuple[list[dict], bool]:
    """The sound lists, and whether the file is damaged."""
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return [], False
    except OSError:
        raise Refused("Argus couldn't open your watchlists file, so nothing has changed.") from None
    try:
        entries = json.loads(content.decode(), parse_constant=not_a_number)["lists"]
        if not isinstance(entries, list):
            return [], True
    except (ValueError, KeyError, TypeError, RecursionError):
        return [], True
    kept = {}
    for one in map(whole, entries):
        if one:
            kept.setdefault(one["id"], one)
    return list(kept.values()), len(kept) < len(entries)


def spare(path, now: datetime):
    """A name for a damaged file that no earlier one has."""
    stem = f"watchlists.damaged-{now:%Y-%m-%d-%H%M%S}"
    other, n = path.with_name(f"{stem}.json"), 1
    while other.exists():
        n += 1
        other = path.with_name(f"{stem}-{n}.json")
    return other


def write(path, lists: list[dict], aside) -> None:
    """With `aside`, the damaged file is moved there first, and moved back if the new one can't be written."""
    try:
        if aside:
            path.rename(aside)
        try:
            write_json(path, {"lists": lists})
        except OSError:
            if aside:
                aside.rename(path)
            raise
    except OSError:
        raise Refused("Argus couldn't write your watchlists file, so nothing has changed.") from None


def position(lists: list[dict], ident) -> int:
    if not isinstance(ident, str):
        raise Refused(UNREAD)
    for i, one in enumerate(lists):
        if one["id"] == ident:
            return i
    raise Refused("That watchlist has gone.")


def unused(lists: list[dict], name: str, ident) -> None:
    for one in lists:
        if one["id"] != ident and one["name"].casefold() == name.casefold():
            raise Refused(f'You already have a watchlist called "{one["name"]}".')


def change(what: str, asked: dict, lists: list[dict]) -> str:
    """Does it to `lists` and says what was done."""
    if what == "save":
        new, ident = chosen(asked), asked.get("id")
        at = None if ident is None else position(lists, ident)
        unused(lists, new["name"], ident)
        if at is None:
            lists.insert(0, {"id": secrets.token_hex(4)} | new)
        else:
            lists[at] = {"id": ident} | new
        return f'Saved "{new["name"]}"'
    at = position(lists, asked.get("id"))
    old = lists[at]["name"]
    if what == "delete":
        del lists[at]
        return f'Deleted "{old}"'
    name = title(asked.get("name"))
    unused(lists, name, lists[at]["id"])
    lists[at]["name"] = name
    return f'Renamed "{old}" to "{name}"'


def run(what: str, text: str, now: datetime | None = None) -> str:
    """One command from the app or the command line. Returns the sentence to print."""
    try:
        asked = json.loads(text)
    except (ValueError, RecursionError):
        raise Refused(UNREAD) from None
    if not isinstance(asked, dict):
        raise Refused(UNREAD)
    path = home() / "watchlists.json"
    lists, damaged = read(path)
    count = len(lists)
    try:
        done = None if what == "check" else change(what, asked, lists)
    except data.NoData as error:
        raise Refused(str(error)) from None
    if not damaged and done is None:
        return "Your watchlists are fine."
    aside = spare(path, now or datetime.now()) if damaged else None
    write(path, lists, aside)
    if not damaged:
        return f"{done}."
    found = f"with the {count} {'list' if count == 1 else 'lists'} it could still read" if count else "but couldn't read any lists in it"
    said = f"your watchlists file was damaged, so Argus kept it as {aside.name} and started a new one{' ' if count else ', '}{found}."
    return f"{done}, and {said}" if done else said[0].upper() + said[1:]
