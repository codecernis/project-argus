"""One ticker's prices: download, check, save, and read as of a version."""
import logging
import re
import socket
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from argus import store
from argus.files import home
from argus.market import Market, days_in_year

PRICES = ["Open", "High", "Low", "Close"]
COLUMNS = store.COLUMNS
COSTS = {"ETF": 3.0, "MUTUALFUND": 3.0, "EQUITY": 5.0, "CRYPTOCURRENCY": 15.0,
         "FUTURE": 3.0, "CURRENCY": 3.0, "INDEX": 3.0}
STOPPED = pd.Timedelta(days=15)     # longer than any holiday
ENDED = "The newest price is from {}, so the latest decision is out of date."
INDEX = "{} is an index, which can't be bought, so treat these results as a guide."
FUTURE = "{} is a future, whose price jumps between contracts, so treat these results with care."
SHAKY = "Only {} years of prices, so these results are shaky."
SETTLING = 5              # the newest days, which Yahoo may still correct
TRIES = 5                 # at saving, when another program keeps saving first


class NoData(Exception):
    """Its text is one plain sentence for Kyle."""


class Offline(Exception):
    """Yahoo couldn't be reached, which says nothing about the ticker. `came` is what arrived before that, if anything."""
    came = None


class Busy(Offline):
    """Yahoo asked for fewer downloads, so the next one has to wait."""


class Garbled(Offline):
    """Yahoo answered, but not with anything usable. To the app that's no better than no answer."""


class Young(NoData):
    """Too few days to test, with no wrong prices to blame, so time will mend it."""


@dataclass(frozen=True)
class Prices:
    ticker: str
    name: str
    kind: str
    currency: str
    frame: pd.DataFrame
    notes: list[str]
    market: Market
    jump: pd.Timestamp | None = None        # a day whose price may be a mistake
    version: int | None = None              # the fetch these are as of. None only while a download is being checked

    @property
    def years(self) -> float:
        return years(self.frame, self.market.days)

    @property
    def short(self) -> bool:
        return self.years < 10


def years(frame: pd.DataFrame, days: int) -> float:
    """Rounded down, so nothing says "10.0" of a history that is under ten."""
    return 10 * len(frame) // days / 10


def clean(ticker: str) -> str:
    """The ticker as Yahoo writes it, and safe to use as a folder name."""
    got = ticker.strip().upper()
    if (not re.fullmatch(r"[A-Z0-9^][A-Z0-9.^=&_-]{0,19}", got) or not re.search(r"[A-Z0-9]", got)
            or ".." in got or got == "INDEX.JSON"):     # that one is the list of tickers
        raise NoData(f"{ticker.strip()!r} isn't a ticker Argus can look up.")
    return got


def folder(ticker: str) -> Path:
    return home() / "tickers" / ticker


def unknown(ticker: str) -> NoData:
    dash = f" Try {ticker.replace('.', '-')}." if re.fullmatch(r"[A-Z]+\.[AB]", ticker) else ""
    return NoData(f"Yahoo has no daily prices for {ticker}. Check the spelling, or it may have stopped trading.{dash}")


def quiet_yahoo():
    """The yfinance package, set up not to print."""
    import yfinance
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    yfinance.set_tz_cache_location(str(home() / "cache"))
    yfinance.config.debug.hide_exceptions = False      # or no network looks like no such ticker
    return yfinance


def trouble(error: Exception) -> Offline:
    """What went wrong at yfinance: told to slow down, the connection failed, or the answer was no use."""
    from curl_cffi.requests import exceptions as curl       # what yfinance downloads with, or requests if it can't
    from requests import exceptions as plain
    from yfinance.exceptions import YFRateLimitError
    if isinstance(error, YFRateLimitError):
        return Busy(str(error))
    lost = (ConnectionError, TimeoutError, socket.gaierror, curl.ConnectionError, curl.Timeout, curl.ProxyError,
            plain.ConnectionError, plain.Timeout, plain.ChunkedEncodingError)
    if isinstance(error, lost) or isinstance(error, curl.HTTPError) and error.code:     # curl's own code, for a stream that broke. A 404 has none
        return Offline(str(error))
    return Garbled(f"{type(error).__name__}: {error}")


def yahoo(ticker: str) -> tuple[pd.DataFrame, dict]:
    yfinance = quiet_yahoo()
    from yfinance.exceptions import YFTickerMissingError
    try:
        found = yfinance.Ticker(ticker)
        frame = found.history(period="max", interval="1d", auto_adjust=False, actions=True)
        meta = found.history_metadata
    except YFTickerMissingError as error:
        raise unknown(ticker) from error
    except Exception as error:
        raise trouble(error) from error
    frame = frame.rename(columns={"Stock Splits": "Splits"}).reindex(columns=COLUMNS)
    frame = frame.fillna({"Volume": 0, "Dividends": 0, "Splits": 0})
    frame.index = frame.index.tz_localize(None).normalize()
    frame.index.name = "Date"
    return frame, {"name": meta.get("longName") or meta.get("shortName") or ticker,
                   "kind": str(meta.get("instrumentType") or "").upper(),
                   "currency": meta.get("currency") or "",
                   "timezone": meta.get("exchangeTimezoneName") or "UTC"}


def saved_only(ticker: str):
    """A download that never happens, for when the saved copy is what's wanted."""
    raise Offline("not asked for")


def without(frame: pd.DataFrame, gone: pd.Series) -> pd.DataFrame:
    """Leave days out, but pay their dividends on the next day kept."""
    kept, column = frame[~gone].copy(), frame.columns.get_loc("Dividends")
    for date, paid in frame.Dividends[gone & (frame.Dividends > 0)].items():
        after = kept.index.searchsorted(date)
        if after < len(kept) and kept.index[after] != date:     # the same date twice is one dividend
            kept.iloc[after, column] += paid
    return kept


def finished(frame: pd.DataFrame, zone: str, now: datetime) -> pd.DataFrame:
    """One row for each day that is over at the exchange and has a price."""
    frame = frame[frame.index < pd.Timestamp(today(zone, now))].sort_index(kind="stable")
    frame = without(frame, frame[PRICES].isna().all(axis=1))
    frame = frame[~frame.index.duplicated(keep="last")].astype(float)
    whole = np.flatnonzero(frame[PRICES].notna().all(axis=1))       # Yahoo can take a day to fill in the newest close
    return frame.iloc[:whole[-1] + 1] if len(whole) else frame.iloc[:0]


def closed(frame: pd.DataFrame, zone: str, now: datetime) -> pd.Series:
    """The closing price of each day that is over, even where that's all there is."""
    close = frame.Close[(frame.Close > 0) & (frame.index < pd.Timestamp(today(zone, now)))]
    return close[~close.index.duplicated(keep="last")].sort_index()


def day(date) -> str:
    return f"{date.day} {date:%B %Y}"


def usable(frame: pd.DataFrame) -> tuple[pd.DataFrame, str | None, bool]:
    """Everything after the last unusable day, the note saying why it starts there, and whether any price is wrong, not only missing."""
    prices = frame[PRICES]
    close = frame.Close.where(frame.Close > 0)
    paid = frame.Dividends
    ratio = close / close.shift()
    gap = frame.index.to_series().diff().dt.days
    # each fault: which days have it, how many days after it history starts, and what to say
    faults = [
        ((prices <= 0).any(axis=1), 1, "on {} the price was zero or below"),
        ((paid < 0) | (paid > 0.5 * close.shift().fillna(close)), 1,
         "on {} a dividend was negative or over half the price"),
        (((ratio > 10) | (ratio < 0.1)) & (frame.Splits == 0), 0,
         "on {} the price moved more than 10 times in a day with no split"),
        (gap > 15, 0, "there were no prices for over 15 days before it"),
    ]
    start, why, wrong = 0, None, any(bad.any() for bad, _, _ in faults[:-1])        # the last is a gap
    for bad, after, words in faults:
        found = np.flatnonzero(bad.to_numpy())
        if len(found) and found[-1] + after > start:
            start, why = found[-1] + after, words.format(day(frame.index[found[-1]]))
    if start >= len(frame):
        return frame.iloc[:0], None, wrong
    return frame.iloc[start:], why and f"Uses prices from {day(frame.index[start])}: {why}.", wrong


def filled(frame: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Only days with all four prices."""
    whole = without(frame, frame[PRICES].isna().any(axis=1))
    count = len(frame) - len(whole)
    return whole, f"Left out {count} {'day' if count == 1 else 'days'} with a missing price." if count else None


def untraded(frame: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Without the days nobody traded but the price leapt from the last trade, such as Yahoo's doubled holidays."""
    traded = frame.Volume > 0
    if traded.mean() < 0.5:         # indexes, currencies and mutual funds have no volume to go by
        return frame, None
    ratio = frame.Close / frame.Close.where(traded).ffill()
    fake = ((ratio > 1.5) | (ratio < 1 / 1.5)) & ~traded & (frame.Splits == 0)
    count = int(fake.sum())
    days = "1 day" if count == 1 else f"{count} days"
    return without(frame, fake), f"Left out {days} when nobody traded but the price jumped." if count else None


def jump(frame: pd.DataFrame, kind: str) -> pd.Timestamp | None:
    """The day of the biggest one-day move, if it's big enough to be a mistake."""
    size = np.log((frame.Close / frame.Close.shift()).where(frame.Splits == 0)).abs()
    return size.idxmax() if size.max() > np.log(1.1 if kind == "CURRENCY" else 2) else None


def huge(frame: pd.DataFrame, when: pd.Timestamp | None) -> str | None:
    if when is None:
        return None
    move = f"{(frame.Close / frame.Close.shift())[when] - 1:+.0%}".replace("-", "−")
    return f"The price moved {move} in one day on {day(when)}. That may be real, or a mistake at Yahoo."


def repeated(frame: pd.DataFrame) -> str | None:
    """Whether many opens are only the last close again, as in old indexes."""
    share = np.isclose(frame.Open, frame.Close.shift(), rtol=1e-9).mean()
    if share < 0.2:
        return None
    return f"On {share:.0%} of days the open only repeats the last close, so trades may look better than they were."


def widen(frame: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Stretch each high and low to fit the open and close."""
    out = frame.copy()
    out["High"], out["Low"] = frame[PRICES].max(axis=1), frame[PRICES].min(axis=1)
    count = int(((out.High > frame.High * 1.0001) | (out.Low < frame.Low * 0.9999)).sum())
    days = "1 day" if count == 1 else f"{count} days"
    return out, f"Widened the high or low on {days} to fit the open and close." if count else None


def build(ticker: str, raw: pd.DataFrame, info: dict, now: datetime, least: int = 5) -> Prices:
    """The prices cleaned, and what to say about them. Refused if they're under `least` years."""
    whole, missing = filled(raw)
    real, fakes = untraded(whole)
    frame, cut, wrong = usable(real)
    frame, widened = widen(frame)
    days = days_in_year(frame.index)
    if frame.empty or len(frame) < least * days:
        wrong = wrong or (raw[PRICES] <= 0).any(axis=None)         # on a day left out, too
        raise (NoData if wrong else Young)(f"{ticker} needs 5 years of daily prices, and has {years(frame, days)}.")
    kind = info["kind"]
    leap = jump(frame, kind)
    got = Prices(ticker, info["name"], kind, info["currency"], frame,
                 [note for note in (cut, missing, fakes, huge(frame, leap), widened, repeated(frame)) if note], Market(days, COSTS.get(kind, 5.0)), leap, info.get("version"))
    if got.short:
        got.notes.append(SHAKY.format(got.years))
    if pd.Timestamp(now.date()) - frame.index[-1] > STOPPED:
        got.notes.append(ENDED.format(day(frame.index[-1])))
    if kind == "INDEX":
        got.notes.append(INDEX.format(ticker))
    if kind == "FUTURE":
        got.notes.append(FUTURE.format(ticker))
    got.notes.extend(info["said"])
    return got


def rescaling(frame: pd.DataFrame) -> pd.Series:
    """How much later splits should have shrunk each day's price."""
    ratio = frame.Splits.where(frame.Splits > 0, 1.0)
    return ratio[::-1].cumprod()[::-1].shift(-1).fillna(1.0)


def changes(new: pd.DataFrame, old: pd.DataFrame) -> pd.Series:
    """How far each old closing price has moved, once new splits are allowed for."""
    both = new.index.intersection(old.index)
    expected = old.Close[both] * rescaling(old)[both] / rescaling(new)[both]
    moved = (new.Close[both] / expected - 1).abs()
    return moved[moved > 0.005]


def compare(new: pd.DataFrame, old: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Which prices to use, the download or the saved copy, and what to say about it."""
    before = int((new.index <= old.index[-1]).sum())
    if before < len(old):
        # Usually a hiccup at Yahoo, so wait it out. After a while it's here to stay, and old prices are worse.
        if new.empty or new.index[-1] - old.index[-1] <= STOPPED:
            return old, [f"Yahoo sent fewer days than before ({before}, not {len(old)}), so the saved prices are used, up to {day(old.index[-1])}."]
        return new, [f"Yahoo has dropped {len(old) - before} old days, so this has less history than before."]
    moved = len(changes(new, old.iloc[:-SETTLING]))
    prices = "price" if moved == 1 else "prices"
    return new, [f"Yahoo has changed {moved} old closing {prices}, and the new ones are used."] if moved else []


@contextmanager
def plainly():
    """The store's troubles, said the way a refused ticker is."""
    try:
        yield
    except store.Damaged as error:
        raise NoData(str(error)) from error


def held(fetch: store.Fetch) -> tuple[pd.DataFrame, dict]:
    return store.prices(fetch.ticker, fetch.id), {key: getattr(fetch, key) for key in store.FACTS} | {
        "checked": fetch.at, "said": fetch.said, "version": fetch.id}


@plainly()
def newest(ticker: str) -> int | None:
    """The newest fetch of a ticker's prices."""
    fetch = store.latest(ticker)
    return fetch and fetch.id


@plainly()
def before(ticker: str) -> int | None:
    """The prices of a result from before the store, which names none: the ones that were moved in, or else the newest."""
    fetch = store.newest(ticker, "prices", store.moved_upto()) or store.latest(ticker)
    return fetch and fetch.id


@contextmanager
def pinned(ticker: str, version: int | None):
    """If the only damage is to the older prices a result names, say to test again. A backup may have it too, and a test needs only the newest."""
    try:
        yield
    except store.Damaged as error:
        if version is None or not str(error).startswith(store.hurt()):
            raise
        try:
            store.prices(ticker), store.closes(ticker)
        except store.Damaged:
            raise error
        raise NoData(f"The prices {ticker} was tested with are damaged. Test it again.") from error


@plainly()
def holds(ticker: str, version: int) -> bool:
    """Whether it still has the prices a result names. A restore can lose them."""
    with pinned(ticker, version):
        fetch = store.newest(ticker, "prices", version)
    return fetch is not None and fetch.id == version


@plainly()
def load(ticker: str) -> tuple[pd.DataFrame, dict] | None:
    """The newest prices held."""
    fetch = store.latest(ticker)
    return held(fetch) if fetch else None


@plainly()
def save(ticker: str, frame: pd.DataFrame | None, info: dict, seen: int | None) -> int:
    """Keep a download that was compared with fetch `seen`, or only its note, and give its version."""
    return store.save_prices(ticker, frame, info, info["checked"], info["said"], seen=seen)


@plainly()
def save_closes(ticker: str, close: pd.Series, facts: dict, now: datetime) -> None:
    """Keep the closes sent that the history lacks, for rates. If newer ones are held, those do."""
    if len(close):
        try:
            store.save_closes(ticker, close, facts, now)
        except (store.Late, store.Copy):
            pass


@plainly()
def at(ticker: str, version: int | None = None) -> Prices:
    """The prices exactly as one fetch left them, or the newest ones. Never downloads."""
    ticker = clean(ticker)
    with pinned(ticker, version):
        fetch = store.newest(ticker, "prices", version)
        if fetch is None or version not in (None, fetch.id):        # never the one before it
            raise NoData(f"Argus doesn't have the prices this needs for {ticker}. Test it again.")
        saved = held(fetch)
    return build(ticker, *saved, fetch.at)


def today(zone: str, now: datetime):
    """The date at the exchange."""
    try:
        return now.astimezone(ZoneInfo(zone)).date()
    except (KeyError, ValueError):
        return now.astimezone(timezone.utc).date()


def fallback(ticker: str, saved: tuple[pd.DataFrame, dict], why: str, now: datetime) -> Prices:
    """The newest prices held, and why they had to do."""
    frame, info = saved
    return build(ticker, frame, info | {"said": info["said"] + [why]}, now)


def compared(ticker: str, sent: pd.DataFrame, facts: dict, saved: tuple[pd.DataFrame, dict] | None, now: datetime) -> tuple[pd.DataFrame, dict]:
    """The history to keep after a download, the one sent or the one held."""
    frame, said = compare(sent, saved[0]) if saved else (sent, [])
    if frame.empty:
        raise unknown(ticker)
    return frame, facts | {"checked": now, "said": said}


def choose(ticker: str, sent: pd.DataFrame, facts: dict, saved: tuple[pd.DataFrame, dict] | None, now: datetime) -> tuple[pd.DataFrame, dict]:
    """The history to keep, if it can be tested. A ticker that's refused raises."""
    frame, info = compared(ticker, sent, facts, saved, now)
    build(ticker, frame, info, now)
    return frame, info


def keep(ticker: str, raw: pd.DataFrame, facts: dict, now: datetime, choose=choose) -> int:
    """Check a download against what's held, save it, and give its version. A refused one raises before anything is written."""
    sent, facts = finished(raw, facts["timezone"], now), {key: store.text(value) for key, value in facts.items()}
    for _ in range(TRIES):
        seen, saved = newest(ticker), load(ticker)      # in this order, so a save in between is noticed
        frame, info = choose(ticker, sent, facts, saved, now)
        try:
            version = save(ticker, frame if frame is sent else None, info, seen)       # Yahoo didn't send the old prices again
        except store.Moved:
            continue
        if ticker.endswith("=X"):       # rates read these too, and won't ask again today
            close = closed(raw, facts["timezone"], now)
            save_closes(ticker, close[~close.index.isin(sent.index)] if frame is sent else close, facts, now)
        return version
    raise NoData(f"Another program keeps saving prices for {ticker}, so try again soon.")


def get(ticker: str, download=yahoo, now: datetime | None = None) -> Prices:
    ticker = clean(ticker)
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    saved = load(ticker)
    if saved:
        checked, zone = saved[1]["checked"], saved[1]["timezone"]
        if today(zone, checked) == today(zone, now) and timedelta(0) <= now - checked < timedelta(hours=12):
            return build(ticker, *saved, now)
    try:
        raw, facts = download(ticker)
    except (NoData, Offline) as error:
        if not saved:
            if isinstance(error, NoData):
                raise
            if isinstance(error, Busy):
                raise NoData(f"Yahoo asked Argus to slow down, so try {ticker} again in a few minutes.") from error
            raise NoData(f"Couldn't reach Yahoo for {ticker}; is the network on?") from error
        why = ("Yahoo asked Argus to slow down" if isinstance(error, Busy) else
               "Couldn't reach Yahoo" if isinstance(error, Offline) else "Yahoo sent nothing this time")
        return fallback(ticker, saved, f"{why}, so this uses the prices saved on {day(saved[1]['checked'])}.", now)
    try:
        return at(ticker, keep(ticker, raw, facts, now))        # what's held, which passes over rounding noise, so the version gives this answer again
    except (store.Late, store.Copy) as error:
        saved = load(ticker)        # again, as another program may have just saved it
        if not saved:
            raise NoData(str(error)) from error
        return fallback(ticker, saved, str(error), now)


def adjust(frame: pd.DataFrame) -> pd.DataFrame:
    """Lower earlier prices by each dividend, so growth includes them. Yahoo's own version jitters."""
    factor = (1 - frame.Dividends / frame.Close.shift()).fillna(1.0)
    factor = factor[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    out = frame[PRICES].mul(factor, axis=0)
    out["Volume"] = frame.Volume.astype(float)
    return out
