"""The fair test every strategy takes: learn from the past two years, trade three months, roll on."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

WARM_UP = 300       # earlier days passed in, only so averages have settled
SMALLEST = 0.05     # smaller changes in position aren't worth trading


def walk_forward(prices: pd.DataFrame, strategy, market) -> tuple[pd.DataFrame, list[dict]]:
    """A position and reason for each day, and what was chosen for each quarter. Nothing is shown early."""
    train = 2 * market.days
    if len(prices) <= train + 2:
        raise ValueError("needs more than two years of prices")
    blocks, windows = [], []
    for start in range(train, len(prices), market.days // 4):
        decided, fitted = block(prices, strategy, market, start)
        blocks.append(decided)
        windows.append({
            "learned_from": str(prices.index[start - train + 1].date()),
            "from": str(decided.index[0].date()), "to": str(decided.index[-1].date()),
            "setting": str(fitted.setting), "promised": plain(fitted.promised),
        })
    return pd.concat(blocks), windows


def block(prices: pd.DataFrame, strategy, market, start: int):
    """Learn at the close of day `start`, then decide for that day and the rest of its three months."""
    first, fitted = learn(prices, strategy, market, start)
    shown = prices.iloc[first:start + market.days // 4]
    decided = strategy.decide(shown, fitted.model)
    if not decided.index.equals(shown.index):
        raise ValueError("didn't give one decision for each day")
    return checked(decided[["position", "reason"]].iloc[start - first:]), fitted


def plain(score) -> float | None:
    return None if score is None or not np.isfinite(score) else float(score)


def learn(prices: pd.DataFrame, strategy, market, start: int):
    """The first row the strategy may see, and what it learned by the close of day `start`."""
    train = 2 * market.days
    first = max(0, start - train - WARM_UP + 1)
    return first, strategy.fit(prices.iloc[first:start + 1], train, market)


def checked(decided: pd.DataFrame) -> pd.DataFrame:
    p = decided.position.to_numpy(dtype=float)
    if not np.isfinite(p).all():
        raise ValueError(f"gave no position for {decided.index[~np.isfinite(p)][0].date()}")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("gave a position that isn't between 0 and 1")
    return decided


@dataclass(frozen=True)
class Sim:
    returns: pd.Series      # for day N: next open to the open after
    held: pd.Series         # the share invested over that stretch
    trades: int


def simulate(prices: pd.DataFrame, position: pd.Series, cost: float) -> Sim:
    """Decide at the close, trade at the next open. Cash earns nothing."""
    opens = prices.Open.reindex(position.index).to_numpy()
    moves = opens[2:] / opens[1:-1] - 1
    held, traded, now = [], [], 0.0
    for want in position.to_numpy(dtype=float)[:-2].tolist():
        change = abs(want - now)
        if change >= SMALLEST - 1e-12 or (want == 0 and now > 0):
            traded.append(change)
            now = want
        else:
            traded.append(0.0)
        held.append(now)
    index, traded = position.index[:-2], np.array(traded)
    held = np.array(held)
    returns = pd.Series(held * moves - traded * cost / 10_000, index=index)
    return Sim(returns, pd.Series(held, index=index), int((traded > 0).sum()))
