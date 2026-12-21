"""The fair test every strategy takes: learn from the past two years, trade three months, roll on."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

WARM_UP = 300       # earlier days passed in, only so averages have settled
SMALLEST = 0.05     # smaller changes in position aren't worth trading


def walk_forward(prices: pd.DataFrame, strategy, asset) -> pd.DataFrame:
    """A position, reason and setting for each day. Nothing is shown to the strategy early."""
    train, step, n = 2 * asset.days, asset.days // 4, len(prices)
    if n <= train + 2:
        raise ValueError("needs more than two years of prices")
    return pd.concat([block(prices, strategy, asset, start) for start in range(train, n, step)])


def block(prices: pd.DataFrame, strategy, asset, start: int) -> pd.DataFrame:
    """Learn at the close of day `start`, then decide for that day and the rest of its three months."""
    first, model = learn(prices, strategy, asset, start)
    return checked(strategy.decide(prices.iloc[first:start + asset.days // 4], model).iloc[start - first:])


def learn(prices: pd.DataFrame, strategy, asset, start: int) -> tuple[int, object]:
    """The first row the strategy may see, and what it learned by the close of day `start`."""
    train = 2 * asset.days
    first = max(0, start - train - WARM_UP + 1)
    return first, strategy.fit(prices.iloc[first:start + 1], train, asset)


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
    opens = prices.Open.reindex(position.index)
    moves = (opens.shift(-2) / opens.shift(-1) - 1).to_numpy()[:-2]
    wanted = position.to_numpy(dtype=float)[:-2]
    held, traded, now = np.zeros(len(wanted)), np.zeros(len(wanted)), 0.0
    for i, want in enumerate(wanted):
        change = abs(want - now)
        if change >= SMALLEST - 1e-12 or (want == 0 and now > 0):
            traded[i], now = change, want
        held[i] = now
    index = position.index[:-2]
    returns = pd.Series(held * moves - traded * cost / 10_000, index=index)
    return Sim(returns, pd.Series(held, index=index), int((traded > 0).sum()))


def measures(returns: pd.Series, days: int) -> dict[str, float]:
    r = returns.to_numpy()
    balance = np.cumprod(1 + r)
    spread = r.std(ddof=1)
    return {
        "risk": float(r.mean() / spread * days ** 0.5) if spread > 0 else 0.0,
        "money": float(balance[-1] - 1),
        "annual": float(balance[-1] ** (days / len(r)) - 1),
        "drop": float((balance / np.maximum.accumulate(np.maximum(balance, 1)) - 1).min()),
    }
