"""Throwaway: redo a run's sums without the page's code."""
import json, sys
from pathlib import Path
import numpy as np
D = json.loads(Path(__file__).with_name("data.json").read_text()); dates = np.array(D["dates"])
def run(first, plan):
    i = int(np.argmax(dates >= first)); last = f"{int(dates[i][:4]) + 10}{dates[i][4:]}"; j = int(np.searchsorted(dates, last, "right")) - 1
    grow = lambda v: np.concatenate([[1], np.cumprod(1 + np.array(v[i + 1:j + 1]))])
    v = 50000 * sum(w * grow(D["cash"] if k == "cash" else D["ret"][k]) for k, w in plan.items())
    cash = grow(D["cash"])[-1] * 50000 * 1.02 ** 10
    return [dates[i], dates[j], round(float(v[-1]), 2), round(float((v / np.maximum.accumulate(v) - 1).min()), 6), round(float(cash), 2)]
print(json.dumps([run("2003-02-01", dict(hold=.4, mix=.2, trend=.3, cash=.1)), run("1973-02-01", dict(steady=.5, dip=.5)), run("1986-05-01", dict(hold=1))]))
