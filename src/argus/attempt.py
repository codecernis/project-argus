"""What if? One strategy with settings of your own, or the same amount bought every month. Answers the app while it's open.

It uses the saved prices, never downloads, and never writes anything."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from argus import data
from argus.score import measures, recent
from argus.strategy import FOLDER, load
from argus.talk import newest
from argus.walk import checked, simulate

STALE = "The saved prices have changed since this was tested. Test it again to try settings."


class Trouble(Exception):
    """Its text is one plain sentence for Kyle."""


class Prices:
    """The last ticker asked about, kept until its result names another version of its prices, or, naming none, there are newer ones."""
    def __init__(self):
        self.seen = self.key = None

    def get(self, ticker: str, through: str):
        ticker = data.clean(ticker)
        path = data.folder(ticker) / "result.json"
        try:
            seen = ticker, path.stat().st_mtime_ns
            if seen != self.seen:
                self.version, self.seen = json.loads(path.read_text(encoding="utf-8")).get("data"), seen       # results from before the store name none
        except (OSError, ValueError) as error:
            raise Trouble(STALE) from error
        key = ticker, self.version or data.newest(ticker)
        if key != self.key:
            p = data.at(ticker, self.version)
            self.frame, self.market, self.key = data.adjust(p.frame), p.market, key
        if str(self.frame.index[-1].date()) != through:
            raise Trouble(STALE)
        return self.frame, self.market


def setting(df: pd.DataFrame, market, strategy, values: list) -> dict:
    """The same test holding gets, with one setting all the way through. Nothing here was learned, so it isn't a fair test."""
    if len(values) != len(strategy.sliders) or not all(s.low <= v <= s.high for s, v in zip(strategy.sliders, values)):
        raise Trouble(f"{strategy.name} can't use that setting.")
    position = strategy.position(df, strategy.chosen(values)).iloc[2 * market.days:]
    checked(pd.DataFrame({"position": position}))
    returns = simulate(df, position, market.cost).returns
    got = measures(returns, market.days)
    return {
        "balance": [1.0] + [float(f"{x:.6g}") for x in np.cumprod(1 + returns.to_numpy())],
        "annual": got["annual"], "drop": got["drop"], "recent": recent(returns, market.days), "position": round(float(position.iloc[-1]), 4),
    }


def monthly(df: pd.DataFrame, market, years: int) -> dict:
    """1 put in at the open of each month's first trading day, less the usual cost. Values are at that day's close, then at the last one."""
    month = df.index.year * 12 + df.index.month
    firsts = np.flatnonzero(np.diff(month) != 0) + 1         # not the first month, which may have started before the prices do
    most = min(30, len(firsts) // 12)
    if not most:
        raise Trouble("There's less than a year of prices.")
    years = max(1, min(int(years), most))
    firsts = firsts[-12 * years:]
    bought = np.zeros(len(df))
    bought[firsts] = (1 - market.cost / 10_000) / df.Open.to_numpy()[firsts]
    paid = np.zeros(len(df))
    paid[firsts] = 1
    worth, paid = np.cumsum(bought) * df.Close.to_numpy(), np.cumsum(paid)
    since = worth[firsts[0]:] / paid[firsts[0]:]
    return {
        "years": years, "most": most, "paid": len(firsts), "worth": float(worth[-1]), "low": float(min(0, since.min() - 1)),
        "since": str(df.index[firsts[0]].date()), "values": [float(f"{x:.6g}") for x in [*worth[firsts], worth[-1]]],
    }


def answer(question: dict, prices: Prices, folder: Path = FOLDER) -> dict:
    reply = {"id": question.get("id"), "trouble": None}
    try:
        df, market = prices.get(str(question["ticker"]), question["through"])
        if "years" in question:
            return reply | monthly(df, market, question["years"])
        name = str(question["strategy"])
        path = folder / f"{name}.py"
        if not re.fullmatch(r"\w+", name) or not path.exists():
            raise Trouble("That strategy's file is gone. Test it again.")
        return reply | setting(df, market, load(path), question["values"])
    except (Trouble, data.NoData) as error:
        return reply | {"trouble": str(error)}
    except (Exception, SystemExit) as error:
        return reply | {"trouble": " ".join(f"That didn't work. {type(error).__name__}: {error}".split())}


def serve(lines, say, folder: Path = FOLDER) -> None:
    prices = Prices()
    for question in newest(lines, kind=lambda q: "years" in q):         # a slider mustn't silence the monthly plan
        say(json.dumps(answer(question, prices, folder)))
