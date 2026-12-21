"""Test strategies on assets, and write one file per asset for the app."""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from argus import luck, prices
from argus.assets import ASSETS
from argus.files import home, write_json
from argus.strategy import FOLDER, find
from argus.walk import measures, simulate, walk_forward

# The version, and a fingerprint of the engine's own code: results from different code never mix.
ENGINE = version("argus") + "+" + hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()[:8]


class CannotRun(Exception):
    """Something Kyle can fix, in words he can read."""


@dataclass
class RunReport:
    done: list[str] = field(default_factory=list)
    failed: dict[str, dict[str, str]] = field(default_factory=dict)
    broken: dict[str, str] = field(default_factory=dict)


def balance(returns: pd.Series) -> list[float]:
    return [1.0] + [round(float(x), 8) for x in np.cumprod(1 + returns.to_numpy())]


def entry(df: pd.DataFrame, strategy, asset) -> dict:
    """Point N is the open of day N: the balance so far, and what's held from there."""
    out = walk_forward(df, strategy, asset)
    sim = simulate(df, out.position, asset.cost)
    reasons, which = np.unique(out.reason.to_numpy()[:-1].astype(str), return_inverse=True)
    held = [round(float(x), 4) for x in sim.held]
    changed = out.setting[out.setting != out.setting.shift()]
    last = out.iloc[-1]
    return {
        "balance": balance(sim.returns), "held": held + held[-1:],
        "reasons": reasons.tolist(), "reason": which.tolist(),
        "settings": [[str(d.date()), s] for d, s in changed.items() if s],
        "latest": {"decided": str(out.index[-1].date()), "position": round(float(last.position), 4), "reason": str(last.reason)},
        "measures": measures(sim.returns, asset.days) | {"invested": float(sim.held.mean()), "trades": sim.trades},
        "code": strategy.code,
        "luck": luck.beats(df, sim, asset.cost, asset.days),
    }


def written(ticker: str) -> dict | None:
    """What's in an asset's results file, if it can be read."""
    try:
        found = json.loads((home() / f"results/{ticker}.json").read_text())
        return found if found["through"] and found["fingerprint"] else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def previous(ticker: str, fingerprint: str) -> dict | None:
    """Earlier results, if they came from the same prices and engine."""
    old = written(ticker) or {}
    return old if (old.get("fingerprint"), old.get("engine")) == (fingerprint, ENGINE) else None


def test_asset(ticker: str, only: str | None, folder: Path, ran: str) -> dict[str, str]:
    """Write one asset's file. Returns what failed."""
    asset, saved = ASSETS[ticker], prices.latest()
    df = prices.adjust(saved.load(ticker))
    if len(df) <= 2 * asset.days + 2:
        (home() / f"results/{ticker}.json").unlink(missing_ok=True)      # made from prices that are no longer used
        return {"prices": f"needs more than two years of prices, and has {len(df)} days"}
    strategies, _ = find(folder)
    old = previous(ticker, saved.fingerprint) if only else None
    entries, failed = {}, {}
    for s in strategies:
        if old and s.id != only and old["strategies"].get(s.id, {}).get("code") == s.code:
            entries[s.id] = old["strategies"][s.id]
            continue
        try:
            entries[s.id] = entry(df, s, asset)
        except (Exception, SystemExit) as error:
            failed[s.id] = f"{type(error).__name__}: {error}"
    start = 2 * asset.days
    index = df.index[start:]
    hold = simulate(df, pd.Series(1.0, index=index), asset.cost)
    write_json(home() / f"results/{ticker}.json", {
        "ticker": ticker, "name": asset.name, "days": asset.days, "cost": asset.cost,
        "fingerprint": saved.fingerprint, "engine": ENGINE, "ran": ran, "through": str(df.index[-1].date()),
        "dates": [str(d.date()) for d in index[1:]], "price": [round(float(x), 6) for x in df.Open.iloc[start + 1:]],
        "hold": balance(hold.returns), "strategies": entries, "failed": failed,
    })
    return failed


def run(only: str | None = None, ticker: str | None = None, folder: Path = FOLDER, workers: int | None = None, progress=lambda text: None) -> RunReport:
    saved = prices.latest()
    if saved is None:
        raise CannotRun("There are no prices yet. Run argus refresh first.")
    strategies, broken = find(folder)
    if only and only not in [s.id for s in strategies]:
        raise CannotRun(f"There's no working strategy called {only}.")
    if ticker and ticker not in ASSETS:
        raise CannotRun(f"{ticker} isn't one of Argus's assets.")
    if ticker and ticker not in saved.through:
        raise CannotRun(f"There are no prices for {ticker} yet. {saved.problems.get(ticker, '')}".strip())
    tickers = [ticker] if ticker else [t for t in ASSETS if t in saved.through]
    ran, report = datetime.now(timezone.utc).isoformat(timespec="seconds"), RunReport(broken=broken)

    def finished(t, failed):
        report.done.append(t)
        if failed:
            report.failed[t] = failed
        progress(f"{t} done ({len(report.done)} of {len(tickers)})")

    workers = workers or max(1, min(len(tickers), (os.cpu_count() or 4) - 3))
    if workers == 1 or len(tickers) == 1:
        for t in tickers:
            finished(t, test_asset(t, only, folder, ran))
    else:
        with ProcessPoolExecutor(workers) as pool:
            jobs = {pool.submit(test_asset, t, only, folder, ran): t for t in tickers}
            for job in as_completed(jobs):
                finished(jobs[job], job.result())
    # Say only what the files themselves say: an asset that wasn't run this time may still be on older prices.
    tested = {t: r for t in ASSETS if (r := written(t))}
    prints = {r["fingerprint"] for r in tested.values()}
    write_json(home() / "results/index.json", {
        "engine": ENGINE, "ran": ran, "fingerprint": prints.pop() if len(prints) == 1 else "mixed", "broken": broken,
        "strategies": [{"id": s.id, "number": s.number, "name": s.name, "kind": s.kind, "description": s.description} for s in strategies],
        "assets": [{"ticker": t, "name": a.name, "days": a.days, "cost": a.cost, "through": tested[t]["through"]} for t, a in ASSETS.items() if t in tested],
    })
    return report
