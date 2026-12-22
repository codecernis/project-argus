"""Throwaway: real market history for the rough page. Writes data.json, which is never committed.

Shares: S&P 500 with dividends from 1988 (^SP500TR). Before that, prices plus a flat 4% a year, which is a guess.
Bonds: returns worked out from the 10-year yield. Cash: the 13-week bill yield.
Rules decide at a close and earn from the next close. Rules pay 0.05% of what they trade.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


def closes(ticker):
    c = yf.Ticker(ticker).history(period="max", auto_adjust=False).Close.dropna()
    c.index = c.index.tz_localize(None).normalize()
    return c.iloc[:-1]                       # the last day may be unfinished


price, total, ten, bill = (closes(t) for t in ("^GSPC", "^SP500TR", "^TNX", "^IRX"))
price = price["1962":]
days = price.index
y = (ten / 100).reindex(days).ffill().bfill()
cash = ((bill / 100).reindex(days).ffill().bfill() / 252).shift(1).fillna(0)
shares = price.pct_change().fillna(0) + 0.04 / 252
real = total.pct_change().reindex(days)
shares = real.where(real.notna(), shares)
y0 = y.shift(1).bfill()
bonds = (y0 / 252 - (1 - (1 + y / 2) ** -20) / y * (y - y0)).fillna(0)


def rule(signal):
    held = signal.shift(2).fillna(0)
    return held * shares + (1 - held) * cash - held.diff().abs().fillna(0) * 0.0005, held


month_end = price.groupby(days.to_period("M")).tail(1)
ten_month = (month_end > month_end.rolling(10).mean()).astype(float).reindex(days).ffill().fillna(0)
steady = (0.15 / (shares.rolling(20).std() * 252 ** 0.5)).clip(upper=1).fillna(0)
move = price.diff()
rsi = 100 - 100 / (1 + move.clip(lower=0).ewm(alpha=1 / 14).mean() / (-move.clip(upper=0)).ewm(alpha=1 / 14).mean())
on, dip = 0, []
for v in rsi:
    on = 1 if v < 30 else 0 if v > 55 else on
    dip.append(on)



def blend(part):
    """Part in shares, the rest in bonds, reset each January."""
    ret, held, s, b, year = [], [], part, 1 - part, days[0].year
    for d, rs, rb in zip(days, shares, bonds):
        if d.year != year:
            s, b, year = part * (s + b), (1 - part) * (s + b), d.year
        before = s + b
        held.append(s / before)
        s, b = s * (1 + rs), b * (1 + rb)
        ret.append((s + b) / before - 1)
    return pd.Series(ret, days), pd.Series(held, days)


# Double: borrows as much again at the bill rate plus 1% a year, reset daily.
made = {"bonds": (bonds, pd.Series(0.0, days)), "cautious": blend(0.3), "mix": blend(0.6), "trend": rule(ten_month),
        "dip": rule(pd.Series(dip, days, dtype=float)), "steady": rule(steady), "hold": (shares, pd.Series(1.0, days)),
        "double": (2 * shares - cash - 0.01 / 252, pd.Series(2.0, days))}
keep = days >= "1963-02-01"
out = {"dates": [d.strftime("%Y-%m-%d") for d in days[keep]], "cash": [round(float(v), 7) for v in cash[keep]],
       "ret": {k: [round(float(v), 6) for v in r[keep]] for k, (r, _) in made.items()},
       "held": {k: [round(float(v), 3) for v in h[keep]] for k, (_, h) in made.items()}}
assert all(np.isfinite(v).all() for v in [*out["ret"].values(), *out["held"].values(), out["cash"]])
Path(__file__).with_name("data.json").write_text(json.dumps(out, separators=(",", ":")))
yrs = len(out["dates"]) / 252
print(out["dates"][0], out["dates"][-1], len(out["dates"]))
for k, v in {**out["ret"], "cash": out["cash"]}.items():
    g = np.cumprod(1 + np.array(v)); print(f"{k:7} {g[-1] ** (1 / yrs) - 1:6.1%} a year, worst fall {(g / np.maximum.accumulate(g) - 1).min():.0%}")
