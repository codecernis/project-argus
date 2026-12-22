"""Throwaway: month-end prices with dividends for the team page, from the real app's saved prices. Reads only; downloads nothing."""
import csv
import json
from pathlib import Path

PRICES = Path.home() / "Library/Application Support/Argus/prices"
HERE = Path(__file__).parent
PIECES = {"us": "SPY", "small": "IWM", "world": "EFA", "emerging": "EEM", "bonds": "TLT", "gold": "GLD", "goods": "DBC"}
# Shown on the team screen: what each piece did, day to day, between these dates.
TESTS = [("2007-10-09", "2009-03-09"), ("2020-02-19", "2020-03-23"), ("2022-01-03", "2022-10-12"), ("2014-07-01", "2016-01-20"), ("2009-03-09", "2020-02-19")]


def level(ticker: str, folder: Path) -> dict[str, float]:
    out, value, before = {}, 1.0, None
    for row in csv.DictReader((folder / f"{ticker}.csv").open()):
        close = float(row["Close"])
        if before:
            value *= (close + float(row["Dividends"] or 0)) / before
        before, out[row["Date"][:10]] = close, value
    return out


folder = sorted(p for p in PRICES.iterdir() if (p / "SPY.csv").exists())[-1]
levels = {k: level(t, folder) for k, t in PIECES.items()}
spike = json.loads((HERE / "data.json").read_text())
value, cash = 1.0, {}
for day, r in zip(spike["dates"], spike["cash"]):
    value *= 1 + r
    cash[day] = value
levels["cash"] = cash
days = sorted(set.intersection(*(set(v) for v in levels.values())))
ends = [d for d, after in zip(days, days[1:]) if d[:7] != after[:7]]        # the last, unfinished month is left out
out = {
    "months": [d[:7] for d in ends],
    "level": {k: [round(v[d] / v[ends[0]], 5) for d in ends] for k, v in levels.items()},
    "tests": {k: [round(v[b] / v[a], 5) for a, b in TESTS] for k, v in levels.items()},
}
(HERE / "team.json").write_text(json.dumps(out))
print(folder.name, out["months"][0], out["months"][-1], len(ends), out["tests"]["us"])
