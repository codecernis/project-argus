"""Run every strategy on one ticker, and write what the app shows."""
import json
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from argus import company, data, move, stock
from argus.files import home, write_json
from argus.score import luck, measures, recent
from argus.search import PLAIN
from argus.strategy import FOLDER, find
from argus.walk import simulate, walk_forward

FORMAT = 4
LISTED = (1, 2, 3, FORMAT)     # older ones lack what the app now shows, so it tests them again when they're opened
SURE = 0.99         # the share of random timings a result has to beat. Nine strategies a ticker find luck too often at 0.95


def verdict(mine: float, holding: float, lucky: float | None, made: float) -> str:
    """Losing money, or never trading, is never better, however bad holding was."""
    if mine <= holding or made <= 0:
        return "no better"
    return "beats" if lucky is not None and lucky > SURE else "maybe luck"


def balance(returns: pd.Series) -> list[float]:
    return [1.0] + [float(f"{x:.8g}") for x in np.cumprod(1 + returns.to_numpy())]


def entry(df: pd.DataFrame, strategy, market, holding: float) -> dict:
    """Point N is the open of day N: the money so far, and the share held from there."""
    decided, windows = walk_forward(df, strategy, market)
    sim = simulate(df, decided.position, market.cost)
    got, lucky, last = measures(sim.returns, market.days), luck(df, sim, market), decided.iloc[-1]
    held = [round(float(x), 4) for x in sim.held]
    promised = [w["promised"] for w in windows if w["promised"] is not None]
    return {
        "id": strategy.id, "name": strategy.name, "description": strategy.description,
        "balance": balance(sim.returns), "held": held + held[-1:],
        "measures": got | {"invested": float(sim.held.mean()), "trades": sim.trades},
        "luck": lucky, "promised": float(np.mean(promised)) if promised else None,
        "recent": recent(sim.returns, market.days), "sliders": [asdict(s) for s in strategy.sliders], "order": strategy.order,
        "verdict": verdict(got["risk"], holding, lucky, got["money"]),
        "now": {"decided": str(decided.index[-1].date()), "position": round(float(last.position), 4), "reason": str(last.reason)},
        "windows": windows,
    }


def run(ticker: str, folder: Path = FOLDER, download=data.yahoo, now: datetime | None = None, say=print, figures=company.nothing) -> dict:
    ticker = data.clean(ticker)
    say(f"Getting prices for {ticker}")
    p = data.get(ticker, download, now)
    df, market = data.adjust(p.frame), p.market
    tested = df.index[2 * market.days:]
    hold = simulate(df, pd.Series(1.0, index=tested), market.cost)
    held = measures(hold.returns, market.days)
    strategies, broken = find(folder)
    failed = {Path(name).stem: problem for name, problem in broken.items()}
    entries = []
    for n, s in enumerate(strategies, 1):
        say(f"Testing {s.name} ({n} of {len(strategies)})")
        try:
            entries.append(entry(df, s, market, held["risk"]))
        except (Exception, SystemExit) as error:
            failed[s.name] = str(error) if type(error) is ValueError else f"{type(error).__name__}: {error}"
    say("Getting company figures")
    about = company.get(ticker, p.kind, p.frame, now, figures)
    dates = [str(d.date()) for d in tested[1:]]
    price = {"dates": [str(d.date()) for d in df.index], "close": [float(f"{x:.6g}") for x in df.Close]}
    result = {
        "format": FORMAT, "ticker": ticker, "name": PLAIN.get(ticker, p.name), "kind": p.kind, "currency": p.currency,
        "days": market.days, "cost": market.cost, "years": p.years, "short": p.short, "notes": p.notes,
        "from": dates[0], "through": dates[-1], "ran": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "data": p.version, "price": price, "lately": stock.lately(df, market.days, p.frame.Close) | {"close": price["close"][-1]}, "ranges": stock.ranges(df, market.days, p.jump), "company": about,
        "dates": dates, "hold": {"balance": balance(hold.returns), "measures": held, "recent": recent(hold.returns, market.days)},
        "strategies": entries, "failed": failed,
    }
    write_json(data.folder(ticker) / "result.json", result)
    index()
    return result


def stands_out(s: dict) -> bool:
    """Better than just holding for the risk, and than over 99% of random timings. Older results had a lower bar."""
    return s["verdict"] == "beats" and s["luck"] is not None and s["luck"] > SURE


def results() -> list[tuple[dict, list]]:
    """Each readable result's row for the list, by ticker, and its luck scores."""
    found = []
    for path in sorted((home() / "tickers").glob("*/result.json")):
        try:
            r = json.loads(path.read_text(encoding="utf-8"))
            if r["format"] in LISTED:
                row = {k: r[k] for k in ("ticker", "name", "through", "years", "short")}
                row["beats"] = sum(map(stands_out, r["strategies"]))
                found.append((row, [s["luck"] for s in r["strategies"] if s["luck"] is not None]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return found


def index() -> dict:
    """The list of tickers, and how many wins luck alone would give."""
    found = results()
    scores = [x for _, lucks in found for x in lucks]
    out = {
        "tickers": [row for row, _ in found],
        "tally": {"tested": len(scores), "lucky": sum(x > SURE for x in scores), "expected": round((1 - SURE) * len(scores), 2), "bar": SURE},
    }
    write_json(home() / "tickers/index.json", out)
    return out


def remove(ticker: str) -> list[str] | None:
    """Forget a ticker, all but old files the store lacks, which it names. None if there's nothing to forget."""
    ticker = data.clean(ticker)
    path = data.folder(ticker)
    if not path.exists():
        return None
    with data.plainly():
        kept = move.unmoved(home(), ticker)
    gone = [item for item in path.iterdir() if item.name not in kept]
    if not kept:
        shutil.rmtree(path)
    elif all(item.name.startswith(".") for item in gone):       # only what a Mac puts in any folder
        return None
    else:
        for item in gone:
            shutil.rmtree(item) if item.is_dir() and not item.is_symlink() else item.unlink()
    index()
    return kept
