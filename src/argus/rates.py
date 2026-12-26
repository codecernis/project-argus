"""Exchange rates from Yahoo, saved so comparing works without the network.

Everything goes through US dollars, because some of Yahoo's direct pairs are badly wrong."""
import json
import threading
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from argus import data, store
from argus.files import home

WHOLE = {"GBp": ("GBP", 100), "ZAc": ("ZAR", 100), "USX": ("USD", 100), "ILA": ("ILS", 100)}      # quoted in hundredths
NAMES = {"MYR": "ringgit", "USD": "US dollar", "SGD": "Singapore dollar", "EUR": "euro", "GBP": "pound", "JPY": "yen",
         "AUD": "Australian dollar", "HKD": "Hong Kong dollar", "CNY": "yuan", "ZAR": "rand", "ILS": "shekel"}
OLD = timedelta(hours=12)         # fetched again after this
AGAIN = timedelta(minutes=5)      # how long a failure is remembered, so no network isn't waited for twice
LEAP = 0.1
HOP = 0.05                        # a smaller mistake: only when the next day is back almost exactly
SOON = 5                          # days a mistake has to come back in
CARRY = pd.Timedelta(days=7)


def whole(currency: str) -> tuple[str, int]:
    """The whole currency, and how many of the quoted units make one."""
    return WHOLE.get(currency, (currency, 1))


def tidy(series: pd.Series) -> pd.Series:
    """Without mistakes: leaps over 10% that mostly reverse within days, and over 5% that wholly reverse the next day.

    The newest days wait until that can be told."""
    values = series.to_numpy(dtype=float)
    kept, n, i = [0] if len(values) else [], len(values), 1
    while i < n:
        leap = values[i] / values[kept[-1]] - 1
        if abs(leap) > LEAP:
            back = np.flatnonzero(np.abs(values[i + 1:i + 1 + SOON] / values[kept[-1]] - 1) <= abs(leap) / 2)
            if len(back):
                i += 1 + int(back[0])
                continue        # that day has to pass too, or a mistake of two sizes keeps its smaller one
            if i + SOON >= n:
                break
        elif abs(leap) > HOP:
            if i + 1 >= n:
                break
            if abs(values[i + 1] / values[kept[-1]] - 1) <= abs(leap) / 10:
                i += 1
                continue
        kept.append(i)
        i += 1
    return series.iloc[kept]


def clock() -> datetime:
    return datetime.now(timezone.utc)


class Rates:
    """Each currency's rate per US dollar, fetched when old and kept in the store with the prices."""
    def __init__(self, download=data.yahoo, clock=clock, limit: float = 10):
        self.download, self.clock, self.limit = download, clock, limit
        self.held, self.failed = {}, {}      # currency -> (when fetched, tidied series), and -> when it last failed

    def unreached(self, currency: str) -> bool:
        """Whether the newest try failed, so what's given is the saved copy."""
        return currency in self.failed

    def per_dollar(self, currency: str, now: datetime) -> pd.Series:
        """Units of the currency per dollar. Empty when none can be had."""
        def old():
            checked = self.held.get(currency, (None,))[0]
            return checked is None or not timedelta(0) <= now - checked < OLD
        if old() and not (currency in self.failed and now - self.failed[currency] < AGAIN):
            self.held[currency] = load(currency)        # a test may have fetched it since
            if old():
                try:
                    got = self.fetch(currency, now)
                except data.Offline:
                    self.failed[currency] = now
                    return self.held[currency][1]
                save(currency, *got, now)
                self.held[currency] = now, load(currency)[1]
            self.failed.pop(currency, None)
        return self.held[currency][1]

    def fetch(self, currency: str, now: datetime) -> tuple[pd.Series, pd.DataFrame, dict]:
        """The finished days' rates and the whole download, or Offline after `limit` seconds."""
        got = []

        def ask():
            try:
                got.append(self.download(pair(currency)))
            except Exception as error:
                got.append(error)
        thread = threading.Thread(target=ask, daemon=True)
        thread.start()
        thread.join(self.limit)
        if not got or isinstance(got[0], Exception):
            raise data.Offline("no rates")
        frame, facts = got[0]
        close = frame.Close[(frame.Close > 0) & (frame.index < pd.Timestamp(data.today("Europe/London", now)))]
        if close.empty:
            raise data.Offline("no rates")
        return close[~close.index.duplicated(keep="last")].sort_index(), frame, facts

    def between(self, a: str, b: str) -> pd.Series:
        """Units of b per one a, on the days of either leg that both have a rate from the last 7 days."""
        now = self.clock()
        legs = {c: self.per_dollar(c, now) for c in (a, b) if c != "USD"}
        if not legs or any(s.empty for s in legs.values()):
            return pd.Series(dtype=float)
        days = pd.DatetimeIndex(np.unique(np.concatenate([s.index.values for s in legs.values()])))
        at = {c: s.reindex(days, method="ffill", tolerance=CARRY) for c, s in legs.items()}
        return (at.get(b, 1.0) / at.get(a, 1.0)).dropna()


def pair(currency: str) -> str:
    """The ticker Yahoo has its rate per dollar under."""
    return f"{currency}=X"


@data.plainly()
def load(currency: str) -> tuple[datetime | None, pd.Series]:
    """The rates held: when fetched, and tidied. Days dropped since still count, so a short answer from Yahoo loses no history."""
    fetch = store.latest(pair(currency))
    if fetch is None:
        return None, pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    close = store.prices(fetch.ticker, fetch.id, gone=True).Close
    return fetch.at, tidy(close[close > 0])


def history(ticker: str, sent: pd.DataFrame, facts: dict, saved, now: datetime) -> dict | None:
    """What to save a download with if it can be the ticker's full history, by the check a test makes. None if it can't."""
    if not saved:
        return None if sent.empty else {"drop": False}
    try:
        frame, info = data.choose(ticker, sent, facts, saved, now)
    except data.NoData:
        return None
    return {"said": info["said"]} if frame is sent else None


@data.plainly()
def save(currency: str, close: pd.Series, frame: pd.DataFrame, facts: dict, now: datetime) -> None:
    """Keep a download whole if it can be the full history. Rates that aren't held after that are kept as closes, which leave the history alone."""
    ticker, sent = pair(currency), data.finished(frame, facts["timezone"], now)
    for _ in range(data.TRIES):
        seen, saved = data.newest(ticker), data.load(ticker)
        how = history(ticker, sent, facts, saved, now)
        try:
            if how:
                seen = store.save_prices(ticker, sent, facts, now, seen=seen, **how)
            held = store.prices(ticker, gone=True).Close.reindex(close.index)
            new = close[~np.isclose(close, held, rtol=1e-7, atol=0)]
            if len(new) or not how:         # with nothing new, one day still shows that Yahoo answered
                rest = (new if len(new) else close[-1:]).to_frame().reindex(columns=data.COLUMNS)
                store.save_prices(ticker, rest, facts, now, [data.CLOSES], drop=False, seen=seen)
            return
        except store.Moved:
            continue
        except (store.Late, store.Copy):
            return        # what's held has to do


def _old_files(currency: str) -> tuple[datetime | None, pd.Series, pd.Series]:       # move.py will take this
    """What was saved before the store: when fetched, tidied and as sent. A damaged one is as good as none."""
    try:
        saved = json.loads((home() / "rates" / f"{currency}.json").read_text(encoding="utf-8"))
        raw = pd.Series(saved["close"], index=pd.to_datetime(saved["dates"], format="%Y-%m-%d"), dtype=float)
        return datetime.fromisoformat(saved["checked"]), tidy(raw), raw
    except (OSError, ValueError, KeyError, TypeError):
        none = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        return None, none, none
