"""Proof that Argus's answers don't change: `python -m tests.golden save FOLDER`, then `python -m tests.golden check FOLDER`.

Only yfinance is faked, so the real download code runs. Only answers and result files are kept, never how data is stored."""
import json
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import pandas as pd

from argus import attempt, cli, company, compare, data, strategy
from argus.files import home
from argus.rates import Rates
from tests.made_up import prices

NOW = datetime(2030, 1, 1, 12, tzinfo=timezone.utc)
IGNORED = {"ran", "data"}      # when it ran, and what it ran on
SHOWN = 50      # differences printed
TICKERS = ("ACME", "1155.KL", "BTC-USD")      # a US share, a ringgit share and a daily coin


def history(zone: str, start: str, freq: str = "B", seed: int = 1, scale: float = 1, drift: float = 0.0004, paid=(), split=()) -> pd.DataFrame:
    """Made-up days up to today, as yfinance gives them."""
    frame = prices(len(pd.date_range(start, NOW.date(), freq=freq)), start, freq, seed, drift)
    frame[["Open", "High", "Low", "Close"]] *= scale
    frame["Dividends"], frame["Stock Splits"] = 0.0, 0.0
    for day in paid:
        frame.loc[day, "Dividends"] = frame.Close[day] / 100
    for day in split:
        frame.loc[day, "Stock Splits"] = 4.0
    frame.index = frame.index.tz_localize(zone)
    return frame


def yahoos() -> dict:
    """Each ticker's days, and what Yahoo says about them."""
    def one(name, kind, currency, zone, **made):
        return history(zone, **made), {"longName": name, "instrumentType": kind, "currency": currency, "exchangeTimezoneName": zone}
    return {
        "ACME": one("Acme Inc.", "EQUITY", "USD", "America/New_York", start="2021-01-04", seed=1,
                    paid=("2027-03-15", "2028-03-15", "2029-03-15", "2029-09-14"), split=("2026-06-01",)),
        "1155.KL": one("Made Up Bank", "EQUITY", "MYR", "Asia/Kuala_Lumpur", start="2021-06-01", seed=2, scale=0.09, paid=("2029-05-15",)),
        "BTC-USD": one("Made Up Coin", "CRYPTOCURRENCY", "USD", "UTC", start="2023-01-01", freq="D", seed=3, scale=500),
        "MYR=X": one("USD/MYR", "CURRENCY", "MYR", "Europe/London", start="2020-01-01", seed=4, scale=0.042, drift=0),
    }


def table(columns: list[str], **rows) -> pd.DataFrame:
    return pd.DataFrame(list(rows.values()), index=[name.replace("_", " ") for name in rows], columns=pd.to_datetime(columns))


def reply(meta: dict) -> dict:
    """A company's figures, as the parts of a yfinance Ticker."""
    years, quarters = ["2029-09-30", "2028-09-30", "2027-09-30", "2026-09-30"], ["2029-09-30", "2029-06-30", "2029-03-31", "2028-12-31", "2028-09-30"]
    return {
        "info": {"quoteType": meta["instrumentType"], "currency": meta["currency"], "financialCurrency": meta["currency"],
                 "exchangeTimezoneName": meta["exchangeTimezoneName"], "sector": "Technology", "industry": "Software",
                 "longBusinessSummary": "The company makes made-up software for people who test things. It has no other business.",
                 "marketCap": 5e9, "trailingEps": 4.2, "trailingPE": 21.5, "totalDebt": 4e8, "totalCash": 9e8, "payoutRatio": 0.3,
                 "dividendYield": 1.4, "earningsTimestampStart": int(datetime(2030, 2, 5, 12, tzinfo=timezone.utc).timestamp())},
        "income_stmt": table(years, Total_Revenue=[9e8, 8e8, 7e8, 6e8], Net_Income=[2e8, 1.6e8, 1.2e8, -1e7], Diluted_EPS=[4.0, 3.2, 2.4, -0.2]),
        "cashflow": table(years, Free_Cash_Flow=[1.8e8, 1.5e8, 1e8, 5e7]),
        "balance_sheet": table(years, Ordinary_Shares_Number=[5e7, 5.1e7, 5.2e7, 5.3e7]),
        "quarterly_income_stmt": table(quarters, Total_Revenue=[2.5e8, 2.3e8, 2.2e8, 2.1e8, 2e8]),
        "quarterly_cashflow": table(quarters, Free_Cash_Flow=[5e7, 4.5e7, 4e7, 4.2e7, 3e7]),
    }


def fake() -> dict:
    """Stand-ins for the yfinance modules Argus imports. Set `down` on the first to lose the network."""
    held = yahoos()

    class Ticker:
        def __init__(self, ticker: str):
            if yfinance.down:
                raise ConnectionError("no network")
            frame, self.history_metadata = held[ticker]
            self.history = lambda **asked: frame.copy()
            self.__dict__.update(reply(self.history_metadata))

    yfinance, exceptions = ModuleType("yfinance"), ModuleType("yfinance.exceptions")
    for name in ("YFTickerMissingError", "YFRateLimitError"):
        setattr(exceptions, name, type(name, (Exception,), {}))
    yfinance.Ticker, yfinance.exceptions, yfinance.down = Ticker, exceptions, False
    yfinance.set_tz_cache_location = lambda path: None
    yfinance.config = SimpleNamespace(debug=SimpleNamespace(hide_exceptions=True))
    return {"yfinance": yfinance, "yfinance.exceptions": exceptions}


def argus(*words: str, now: datetime = NOW, figures=company.yahoo) -> list[str]:
    """One command, and what it said."""
    said = []
    if code := cli.main(list(words), now=now, say=said.append, figures=figures):
        raise RuntimeError(f"argus {words[0]} ended with {code}: {said}")
    return said


def good(got: dict) -> dict:
    """An answer with trouble in it would prove nothing."""
    if got["trouble"] or got.get("untested"):
        raise RuntimeError(f"no answer: {got}")
    return got


def saved(path: str):
    return json.loads((home() / path).read_text(encoding="utf-8"))


def run(**how) -> dict:
    """Test every ticker, and keep what was said and written."""
    return {"said": argus("run", *TICKERS, **how), "results": {t: saved(f"tickers/{t}/result.json") for t in TICKERS}}


def read_back(yfinance) -> dict:
    """The answers again from what's saved, with the network down, so a fault in reading it back shows."""
    yfinance.down = True
    got = {}
    got["compare"], got["mix"] = compares()       # new rates, so they're read from disk
    got["same day"] = run()
    got["no figures asked"] = run(figures=company.nothing)
    got["next day"] = run(now=NOW + timedelta(days=1))
    yfinance.down = False
    return got


def fixed_clock():
    """data.get on the golden's day when nobody says which, as when a setting is tried."""
    real = data.get
    return mock.patch.object(data, "get", lambda ticker, download=data.yahoo, now=None: real(ticker, download, now or NOW))


def tries(results: dict) -> dict:
    """One setting of each strategy with sliders, and the monthly plan, on each ticker."""
    kept, got = attempt.Prices(), {}
    for ticker, r in results.items():
        asked = {"ticker": ticker, "through": r["through"]}
        for s in strategy.find()[0]:
            if s.sliders:
                got[f"{ticker} {s.id}"] = good(attempt.answer(asked | {"strategy": s.id, "values": [x.starts[2] for x in s.sliders]}, kept))
        got[f"{ticker} monthly"] = good(attempt.answer(asked | {"years": 3}, kept))
    return got


def compares() -> tuple[dict, dict]:
    """Two and three tickers in each currency and range, and some mixes of them."""
    books, rates = compare.Books(), Rates(clock=lambda: NOW)
    got, mixes = {}, {}
    for tickers in (TICKERS[:2], TICKERS):
        for currency in ("USD", "MYR"):
            for name in compare.RANGES:
                got[f"{len(tickers)} {currency} {name}"] = good(compare.answer({"tickers": list(tickers), "currency": currency, "range": name}, books, rates))
    for chosen, reset in (("hold", False), ("hold", True), ("momentum", True)):
        asked = {"tickers": list(TICKERS), "currency": "MYR", "range": "Max", "mix": {"weights": [50, 30, 20], "strategy": chosen, "reset": reset}}
        mixes[f"{chosen} {reset}"] = good(compare.answer(asked, books, rates))
    return got, mixes


def answers() -> dict:
    """Everything Argus says and shows for the made-up tickers, in a folder of its own."""
    modules = fake()
    sys.modules.update(modules)
    with tempfile.TemporaryDirectory() as temp, mock.patch.dict(os.environ, {"ARGUS_HOME": temp}), fixed_clock(), \
            mock.patch("secrets.token_hex", return_value="0" * 8):      # a watchlist's id is random
        os.environ.pop("ARGUS_STORE", None)         # it would win, and may be the real file
        got = run() | {"list": argus("list")}
        got["index"] = saved("tickers/index.json")
        got["try"] = tries(got["results"])
        got["compare"], got["mix"] = compares()
        got["read back"] = read_back(modules["yfinance"])
        got["watch"] = argus("watch", "save", json.dumps({"name": "Mine", "tickers": list(TICKERS), "currency": "MYR", "mix": None}))
        got["watchlists"] = saved("watchlists.json")
        got["remove"] = argus("remove", TICKERS[-1])
        got["list after"], got["index after"] = argus("list"), saved("tickers/index.json")
    return json.loads(json.dumps(got))


def differences(was, now, at: str = ""):
    """A line for each place the two don't match exactly."""
    if isinstance(was, dict) and isinstance(now, dict):
        for key in sorted({*was, *now} - IGNORED):
            where = f"{at} > {key}" if at else key
            if key not in was or key not in now:
                yield f"{where}: {'new' if key in now else 'gone'}"
            else:
                yield from differences(was[key], now[key], where)
    elif isinstance(was, list) and isinstance(now, list):
        if len(was) != len(now):
            yield f"{at}: was {len(was)} long, now {len(now)}"
        for i, (a, b) in enumerate(zip(was, now)):
            yield from differences(a, b, f"{at} > {i}")
    elif json.dumps(was) != json.dumps(now):
        yield f"{at}: was {json.dumps(was)[:60]}, now {json.dumps(now)[:60]}"


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] not in ("save", "check"):
        print("Usage: python -m tests.golden save|check FOLDER")
        return 2
    what, path = argv[0], Path(argv[1]) / "golden.json"
    if what == "save":
        got = answers()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(got), encoding="utf-8")
        print(f"Saved {path}")
        return 0
    found = list(differences(json.loads(path.read_text(encoding="utf-8")), answers()))
    more = [f"and {len(found) - SHOWN} more"] if len(found) > SHOWN else []
    print("\n".join(found[:SHOWN] + more) or "no differences")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
