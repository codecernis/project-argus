"""Exchange rates from Yahoo, saved so comparing works without the network.

Everything goes through US dollars, because some of Yahoo's direct pairs are badly wrong."""
import json
import threading
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from argus import data
from argus.files import home, write_json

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


def yahoo(ticker: str) -> pd.Series:
    """Daily closes, by London's dates."""
    try:
        frame = data.quiet_yahoo().Ticker(ticker).history(period="max", interval="1d", auto_adjust=False)
        close = frame["Close"]
        close.index = close.index.tz_localize(None).normalize()
    except Exception as error:
        raise data.Offline(str(error)) from error
    return close


def clock() -> datetime:
    return datetime.now(timezone.utc)


class Rates:
    """Each currency's rate per US dollar, fetched when old and kept in rates/."""
    def __init__(self, download=yahoo, clock=clock, limit: float = 10):
        self.download, self.clock, self.limit = download, clock, limit
        self.held, self.failed = {}, {}      # currency -> (when fetched, tidied series), and -> when it last failed

    def unreached(self, currency: str) -> bool:
        """Whether the newest try failed, so what's given is the saved copy."""
        return currency in self.failed

    def per_dollar(self, currency: str, now: datetime) -> pd.Series:
        """Units of the currency per dollar. Empty when none can be had."""
        if currency not in self.held:
            self.held[currency] = load(currency)
        checked, series, raw = self.held[currency]
        if (checked is None or not timedelta(0) <= now - checked < OLD) and not (
                currency in self.failed and now - self.failed[currency] < AGAIN):
            try:
                new = self.fetch(currency, now)
            except data.Offline:
                self.failed[currency] = now
            else:
                self.failed.pop(currency, None)
                raw = new.combine_first(raw)      # a short answer from Yahoo loses no history
                write_json(path(currency), {"checked": now.isoformat(), "dates": [str(d.date()) for d in raw.index], "close": raw.tolist()})
                series = tidy(raw)
                self.held[currency] = now, series, raw
        return series

    def fetch(self, currency: str, now: datetime) -> pd.Series:
        """The finished days, or Offline after `limit` seconds."""
        got = []

        def ask():
            try:
                got.append(self.download(f"{currency}=X"))
            except Exception as error:
                got.append(error)
        thread = threading.Thread(target=ask, daemon=True)
        thread.start()
        thread.join(self.limit)
        if not got or isinstance(got[0], Exception):
            raise data.Offline("no rates")
        series = got[0].astype(float)
        series = series[(series > 0) & (series.index < pd.Timestamp(data.today("Europe/London", now)))]
        if series.empty:
            raise data.Offline("no rates")
        return series[~series.index.duplicated(keep="last")].sort_index()

    def between(self, a: str, b: str) -> pd.Series:
        """Units of b per one a, on the days of either leg that both have a rate from the last 7 days."""
        now = self.clock()
        legs = {c: self.per_dollar(c, now) for c in (a, b) if c != "USD"}
        if not legs or any(s.empty for s in legs.values()):
            return pd.Series(dtype=float)
        days = pd.DatetimeIndex(np.unique(np.concatenate([s.index.values for s in legs.values()])))
        at = {c: s.reindex(days, method="ffill", tolerance=CARRY) for c, s in legs.items()}
        return (at.get(b, 1.0) / at.get(a, 1.0)).dropna()


def path(currency: str):
    return home() / "rates" / f"{currency}.json"


def load(currency: str) -> tuple[datetime | None, pd.Series, pd.Series]:
    """The saved copy: when fetched, tidied and as sent. A damaged one is as good as none."""
    try:
        saved = json.loads(path(currency).read_text(encoding="utf-8"))
        raw = pd.Series(saved["close"], index=pd.to_datetime(saved["dates"], format="%Y-%m-%d"), dtype=float)
        return datetime.fromisoformat(saved["checked"]), tidy(raw), raw
    except (OSError, ValueError, KeyError, TypeError):
        none = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        return None, none, none
