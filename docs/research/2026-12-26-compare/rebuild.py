"""Works out a comparison and a mix again from the raw saved files, importing nothing from src/argus, and sets it beside what `argus compare` says.

    ARGUS_HOME=<a copy of the data> .venv/bin/python docs/research/2026-12-26-compare/rebuild.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

HOME, ROOT = Path(os.environ["ARGUS_HOME"]), Path(__file__).resolve().parents[3]
PICKED, TO, WEIGHTS, COST = ["NVDA", "1155.KL", "U11.SI"], "MYR", [60, 40], 5 / 10_000
OLD = pd.Timedelta(days=7)


def prices(ticker):
    """Opens and closes with each dividend put back in, the slow way: buy more with it at the close before it went."""
    raw = pd.read_csv(HOME / "tickers" / ticker / "prices.csv", index_col=0, parse_dates=True)
    raw = raw[raw.index >= json.loads((HOME / "tickers" / ticker / "result.json").read_text())["price"]["dates"][0]]
    raw = raw.dropna(subset=["Open", "High", "Low", "Close"])
    factor, factors = 1.0, []
    for i in range(len(raw) - 1, -1, -1):
        factors.append(factor)
        if i and raw.Dividends.iloc[i]:
            factor *= 1 - raw.Dividends.iloc[i] / raw.Close.iloc[i - 1]
    factors = pd.Series(factors[::-1], raw.index)
    return raw.Open * factors, raw.Close * factors


def dollar(code):
    if code == "USD":
        return None
    saved = json.loads((HOME / f"rates/{code}.json").read_text())
    rate = pd.Series(saved["close"], pd.to_datetime(saved["dates"]))
    keep, last = {}, None
    values = list(rate.items())
    for i, (day, v) in enumerate(values):
        if last and abs(v / last - 1) > 0.10 and any(abs(w / last - 1) <= abs(v / last - 1) / 2 for _, w in values[i + 1:i + 6]):
            continue
        keep[day] = last = v
    return pd.Series(keep)


def asof(series, days):
    """The last value up to each day, if it's no older than a week."""
    out = []
    for d in days:
        before = series[:d]
        out.append(before.iloc[-1] if len(before) and d - before.index[-1] <= OLD else None)
    return pd.Series(out, days, dtype=float)


def rate(code, days):
    mine, theirs = dollar(code), dollar(TO)
    one = lambda s: 1.0 if s is None else asof(s, days)
    return one(theirs) / one(mine) if code != TO else pd.Series(1.0, days)


def drop(line):
    top, worst = 0.0, 0.0
    for v in line:
        top = max(top, v)
        worst = min(worst, v / top - 1)
    return worst


engine = subprocess.Popen([ROOT / ".venv/bin/argus", "compare"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def ask(**question):
    """The pipe stays open, because the engine stops when it closes."""
    print(json.dumps({"id": 1, "currency": TO, "range": "5Y"} | question), file=engine.stdin, flush=True)
    got = json.loads(engine.stdout.readline())
    if got["trouble"] or got.get("untested"):
        sys.exit(f"argus said: {got}")
    return got


bad = 0


def beside(what, mine, theirs):
    global bad
    off = abs(mine - theirs) * 100
    bad += off > 0.1
    print(f"{what:<44}{mine:>10.2%}{theirs:>10.2%}{off:>9.4f} pt{'  <<<' if off > 0.1 else ''}")


print(f"{'':<44}{'rebuilt':>10}{'argus':>10}{'apart':>12}")
got = ask(tickers=PICKED)
both = {t: prices(t) for t in PICKED}
end = min(c.index[-1] for _, c in both.values())
start = max(c.index[c.index >= end - pd.DateOffset(years=5)][0] for _, c in both.values())
days = sorted({d for _, c in both.values() for d in c.index if start <= d <= end})
coins = {t: json.loads((HOME / "tickers" / t / "info.json").read_text())["currency"] for t in PICKED}
print(f"Shared days {start.date()} to {end.date()}, argus {got['from']} to {got['to']}")
bad += (str(start.date()), str(end.date())) != (got["from"], got["to"])
for t, one in zip(PICKED, got["tickers"]):
    close = both[t][1]
    own = close[close[:start].index[-1]:end]
    beside(f"{t} growth, own currency", own.iloc[-1] / own.iloc[0] - 1, one["growth"])
    beside(f"{t} worst drop, own currency", drop(own), one["drop"])
    if coins[t] != TO:
        line = (asof(close, days) * rate(coins[t], days)).dropna()
        beside(f"{t} growth, {TO}", line.iloc[-1] / line.iloc[0] - 1, one["growth_in"])
        beside(f"{t} worst drop, {TO}", drop(line), one["drop_in"])

if "mix" in sys.argv:
    pair = PICKED[:2]
    end = min(both[t][1].index[-1] for t in pair)
    start = max(both[t][1].index[both[t][1].index >= end - pd.DateOffset(years=5)][0] for t in pair)
    days = sorted({d for t in pair for d in both[t][1].index if start <= d <= end})
    traded = [d for d in days if all(d in both[t][1].index for t in pair)]
    worth = pd.DataFrame({t: asof(both[t][0], days) * rate(coins[t], days) for t in pair}).dropna()
    firsts = {min(d for d in traded if d.year == y) for y in {d.year for d in traded}} - {worth.index[0]}
    for reset in (True, False):
        units = [w / 100 / worth.iloc[0, i] for i, w in enumerate(WEIGHTS)]
        line = []
        for d, row in worth.iterrows():
            total = sum(u * v for u, v in zip(units, row))
            if reset and d in firsts and d.year > worth.index[0].year:
                paid = sum(abs(w / 100 * total - u * v) * COST for w, u, v in zip(WEIGHTS, units, row))
                total -= paid
                units = [w / 100 * total / v for w, v in zip(WEIGHTS, row)]
            line.append(total)
        mix = ask(tickers=pair, mix={"weights": WEIGHTS, "strategy": "hold", "reset": reset})["mix"]
        name = f"60/40 mix, {'reset each January' if reset else 'left alone'}"
        beside(f"{name}, growth", line[-1] - 1, mix["growth"])
        beside(f"{name}, worst drop", drop(line), mix["drop"])
        beside(f"{name}, NVDA's share today", units[0] * worth.iloc[-1, 0] / line[-1], mix["today"][0])
engine.stdin.close()
print("All within 0.1 of a point." if not bad else f"{bad} apart.")
sys.exit(bool(bad))
