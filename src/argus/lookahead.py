"""Can a strategy see the future? Three tests, over the last two years of decisions.

Every day: hide everything after it. The decision for that day must stay the same.
One day a quarter: scramble everything after it. This catches a strategy that copes quietly when tomorrow is missing.
Each quarter: multiply every price by one number. Later splits and dividends do just that to old prices,
so a rule such as "under 5 dollars" knows what came after.

It can't catch a strategy that goes round it, by reading the price files itself."""
import copy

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


def hidden(prices: pd.DataFrame, strategy: Strategy, market, start: int, end: int) -> pd.DataFrame:
    """Decide each day of a block with nothing after it to look at."""
    first, fitted = learn(prices, strategy, market, start)
    alone = [strategy.decide(prices.iloc[first:n + 1], fitted.model).iloc[-1] for n in range(start, end)]
    return pd.DataFrame(alone, index=prices.index[start:end])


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
        # The hidden days go first, so a strategy can't answer them from what it saved while seeing everything.
        alone = hidden(prices, copy.deepcopy(strategy), market, start, end)
        # Earlier blocks end before the cut, so they are never handed anything after it.
        whole, fitted = block(prices, strategy, market, start)
        moved = (alone[whole.columns].astype(whole.dtypes) != whole).any(axis=1)
        if moved.any():
            return f"its decision for {moved.index[moved][0].date()} changed when only later prices were hidden"
        scaled = prices.astype(float)
        scaled.iloc[:, :4] *= 1024 if n % 2 else 1 / 1024       # powers of two, which leave no rounding behind
        moved = block(scaled, copy.deepcopy(strategy), market, start)[0].position != whole.position
        if moved.any():
            return (f"its decision for {moved.index[moved][0].date()} changed when every price was multiplied by the same number, "
                    "as later splits do. Compare prices with each other, not with a fixed number")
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
