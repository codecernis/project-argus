"""Can a strategy see the future? Two tests, over the last four years.

Every day: hide everything after it. The decision for that day must stay the same.
One day a quarter: scramble everything after it. This catches a strategy that copes quietly when tomorrow is missing."""
import numpy as np
import pandas as pd

from argus.strategy import Strategy
from argus.walk import block, learn


class Planted(Strategy):
    """Cheats on purpose, to prove the test works."""
    id, name, description = "planted", "Planted leak", "Knows tomorrow's price."

    def position(self, prices, setting):
        return (prices.Close.shift(-1) > prices.Close).astype(float)

    def holding(self, setting):
        return "Tomorrow is higher."

    def cash(self, setting):
        return "Tomorrow isn't higher."


def scramble(prices: pd.DataFrame, after: int, seed: int, push: float) -> pd.DataFrame:
    """Everything after a day goes wild, and `push` times higher overall. Each day gets a new shape too:
    a strategy that only peeks at whether tomorrow closes up would slip past if the old shape survived."""
    rng, out, rest = np.random.default_rng(seed), prices.astype(float), len(prices) - after - 1
    middle = out.Close.iloc[after + 1:].to_numpy() * push * np.exp(np.cumsum(rng.normal(0, 0.05, rest)))
    open_, close = (middle * np.exp(rng.normal(0, 0.03, rest)) for _ in range(2))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.03, rest)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.03, rest)))
    out.iloc[after + 1:, :4] = np.column_stack([open_, high, low, close])
    out.iloc[after + 1:, 4] = out.iloc[after + 1:, 4].to_numpy() * rng.uniform(0.2, 5, rest)
    return out


def hidden(prices: pd.DataFrame, strategy: Strategy, market, start: int, whole: pd.DataFrame) -> pd.Timestamp | None:
    """Decide each day of a block again with nothing after it to look at."""
    first, fitted = learn(prices, strategy, market, start)
    for n, day in enumerate(whole.index):
        alone = strategy.decide(prices.iloc[first:start + n + 1], fitted.model).iloc[-1]
        if (alone[whole.columns] != whole.iloc[n]).any():
            return day
    return None


def leak(prices: pd.DataFrame, strategy: Strategy, market) -> str | None:
    """The first day a decision moved, or None."""
    prices = prices.iloc[-4 * market.days:]
    train, step = 2 * market.days, market.days // 4
    if len(prices) <= train + 3:
        raise ValueError("needs more than two years of prices")
    # One day in every block, at its start, a third in, or two thirds in, with the future sent up and then down.
    # A gentle push isn't enough: a strategy that averages in the future only changes its mind if the average really moves.
    for n, start in enumerate(range(train, len(prices) - 3, step)):
        end = min(start + step, len(prices))
        cut = start + (end - start) * (n % 3) // 3
        day = prices.index[cut]
        # Earlier blocks end before the cut, so they are never handed anything after it.
        whole, fitted = block(prices, strategy, market, start)
        blind = hidden(prices, strategy, market, start, whole)
        if blind is not None:
            return f"its decision for {blind.date()} changed when only later prices were hidden"
        honest = whole.loc[:day]
        for push in (20, 1 / 20):
            again, refitted = block(scramble(prices.iloc[:end], cut, n, push), strategy, market, start)
            again = again.loc[:day]
            moved = (again != honest).any(axis=1)
            if moved.any():
                return f"its decision for {moved.index[moved][0].date()} changed when only later prices did"
            if refitted.setting != fitted.setting:
                return f"its setting chosen on {prices.index[start].date()} changed when only later prices did"
    return None
