"""How much of a result could be luck? Try the same trades at other times."""
import numpy as np
import pandas as pd

from argus.walk import Sim

TRIES, APART = 1000, 63       # each try starts at least three months away


def beats(prices: pd.DataFrame, sim: Sim, cost: float, days: int) -> float | None:
    """The share of random timings this one beat on return for risk. None if it never changes its mind."""
    held = sim.held.to_numpy()
    if np.ptp(held) == 0 or len(held) <= 2 * APART:
        return None
    opens = prices.Open.reindex(sim.held.index.append(prices.index[-2:]))
    moves = (opens.shift(-2) / opens.shift(-1) - 1).to_numpy()[:-2]

    def score(position):
        returns = position * moves - np.abs(np.diff(position, prepend=0)) * cost / 10_000
        spread = returns.std()
        return returns.mean() / spread if spread > 0 else 0.0

    real = score(held)
    starts = np.random.default_rng(0).integers(APART, len(held) - APART, TRIES)
    return float(np.mean([score(np.roll(held, s)) < real for s in starts]))
