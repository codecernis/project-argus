"""Prices: download, drop unfinished days, refuse bad data, keep the last good copy."""
import hashlib
import json
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from argus.assets import ASSETS, Asset
from argus.files import home, write_json

PRICES = ["Open", "High", "Low", "Close"]
COLUMNS = PRICES + ["Volume", "Dividends", "Splits"]
NEW_YORK = ZoneInfo("America/New_York")
SETTLED = time(17, 0)       # an hour after New York closes
KEEP = 10
OFFLINE = "couldn't download anything from Yahoo; is the network on?"


def yahoo(ticker: str) -> pd.DataFrame:
    import yfinance
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)      # it guesses "delisted" when the network is off
    yfinance.set_tz_cache_location(str(home() / "cache"))
    df = yfinance.Ticker(ticker).history(period="max", interval="1d", auto_adjust=False, actions=True, raise_errors=True)
    df.index = df.index.tz_localize(None).normalize()
    df.index.name = "Date"
    return df.rename(columns={"Stock Splits": "Splits"})[COLUMNS]


def closed(df: pd.DataFrame, asset: Asset, now: datetime) -> pd.DataFrame:
    """Only days that have finished."""
    if asset.always_open:
        last = now.astimezone(timezone.utc).date() - timedelta(days=1)
    else:
        local = now.astimezone(NEW_YORK)
        last = local.date() if local.time() >= SETTLED else local.date() - timedelta(days=1)
    return df[df.index <= pd.Timestamp(last)]


def broken(df: pd.DataFrame) -> list[str]:
    """Faults in the prices themselves."""
    if df.empty:
        return ["no prices came back"]
    p, found = df[PRICES], []
    if df.index.has_duplicates:
        found.append(f"{df.index[df.index.duplicated()][0].date()} appears twice")
    if not np.isfinite(p.to_numpy()).all():
        found.append("a price is missing")
    elif (p <= 0).any(axis=None):
        found.append("a price is zero or below")
    else:
        slack = 1e-4
        wrong = (df.High * (1 + slack) < p.max(axis=1)) | (df.Low * (1 - slack) > p.min(axis=1))
        if wrong.any():
            found.append(f"the high or low doesn't fit the open and close on {df.index[wrong][0].date()}")
    gaps = df.index.to_series().diff() > pd.Timedelta(days=7)
    if gaps.any():
        found.append(f"a gap of over 7 days before {df.index[gaps][0].date()}")
    return found


def suspicious(new: pd.DataFrame, old: pd.DataFrame) -> list[str]:
    """Differences from the last good copy that Yahoo shouldn't make without a reason."""
    if len(new) < len(old):
        return [f"fewer days than last time ({len(new)}, was {len(old)})"]
    def splits(df):
        return df.Splits[df.Splits > 0].to_dict()
    if splits(new) != splits(old):
        return []
    both = new.index.intersection(old.index)
    changed = int(((new.Close[both] / old.Close[both] - 1).abs() > 0.005).sum())
    return [f"{changed} old closing prices changed, with no split to explain it"] if changed > 5 else []


def problems(new: pd.DataFrame, old: pd.DataFrame | None, accept: bool = False) -> list[str]:
    found = broken(new)
    return found if found or old is None or accept else suspicious(new, old)


def adjust(df: pd.DataFrame) -> pd.DataFrame:
    """Lower earlier prices by each dividend, so growth includes them. Yahoo's own version jitters."""
    factor = (1 - df.Dividends / df.Close.shift()).fillna(1.0)
    factor = factor[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    out = df[PRICES].mul(factor, axis=0)
    out["Volume"] = df.Volume.astype(float)
    return out


@dataclass(frozen=True)
class PriceSet:
    folder: Path
    fingerprint: str
    through: dict[str, str]
    problems: dict[str, str]
    checked: str

    def load(self, ticker: str) -> pd.DataFrame:
        return pd.read_csv(self.folder / f"{ticker}.csv", index_col=0, parse_dates=True)


@dataclass(frozen=True)
class Report:
    problems: dict[str, str]
    changed: bool


def sets() -> list[Path]:
    root = home() / "prices"
    return sorted(p for p in root.glob("[0-9]*") if (p / "manifest.json").exists()) if root.exists() else []


def latest() -> PriceSet | None:
    found = sets()
    if not found:
        return None
    manifest = json.loads((found[-1] / "manifest.json").read_text())
    status = json.loads((home() / "prices/status.json").read_text())
    return PriceSet(found[-1], manifest["fingerprint"], manifest["through"], status["problems"], status["checked"])


def refresh(download=yahoo, now: datetime | None = None, accept=()) -> Report:
    """Fetch every asset. A bad one keeps its last good copy and doesn't hold up the others."""
    now = now or datetime.now(timezone.utc)
    last = latest()

    def fetch(ticker):
        try:
            return closed(download(ticker), ASSETS[ticker], now)
        except Exception as error:
            return f"the download failed: {error or type(error).__name__}"

    with ThreadPoolExecutor(4) as pool:
        fetched = dict(zip(ASSETS, pool.map(fetch, ASSETS)))

    if all(isinstance(got, str) for got in fetched.values()):
        fetched = dict.fromkeys(fetched, OFFLINE)
    good, bad = {}, {}
    for ticker, new in fetched.items():
        old = last.load(ticker) if last and ticker in last.through else None
        found = [new] if isinstance(new, str) else problems(new, old, ticker in accept)
        if found:
            bad[ticker] = "; ".join(found)
        if not found or old is not None:
            good[ticker] = old if found else new

    texts = {t: df.to_csv() for t, df in good.items()}
    fingerprint = hashlib.sha256("".join(f"{t}\n{texts[t]}" for t in sorted(texts)).encode()).hexdigest()[:16]
    changed = bool(good) and (last is None or fingerprint != last.fingerprint)
    if changed:
        save(texts, fingerprint, {t: str(df.index[-1].date()) for t, df in good.items()}, now)
    write_json(home() / "prices/status.json", {"checked": now.isoformat(timespec="seconds"), "problems": bad})
    if changed:
        for old_set in sets()[:-KEEP]:
            shutil.rmtree(old_set)
    return Report(bad, changed)


def save(texts: dict[str, str], fingerprint: str, through: dict[str, str], now: datetime) -> None:
    root, existing = home() / "prices", sets()
    number = int(existing[-1].name.split("-")[0]) + 1 if existing else 1
    if not (root / "status.json").exists():
        write_json(root / "status.json", {"checked": now.isoformat(timespec="seconds"), "problems": {}})
    temp = root / f".new-{os.getpid()}"
    shutil.rmtree(temp, ignore_errors=True)
    temp.mkdir(parents=True)
    for ticker, text in texts.items():
        (temp / f"{ticker}.csv").write_text(text, encoding="utf-8")
    write_json(temp / "manifest.json", {"fingerprint": fingerprint, "through": through})
    os.replace(temp, root / f"{number:06d}-{now:%Y%m%dT%H%M%S}")
