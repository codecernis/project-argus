"""Return, risk and drop, and how much of a result could be luck."""
import numpy as np
import pandas as pd

TRIES, APART = 1000, 63       # each try starts at least three months away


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


def luck(prices: pd.DataFrame, sim, market) -> float | None:
    """The share of random timings this one beat on return for risk: try the same trades at other times.
    None if it never changes its mind or there are too few days."""
    held = sim.held.to_numpy()
    if len(held) <= 2 * APART or np.ptp(held) == 0:
        return None
    opens = prices.Open.reindex(sim.held.index.append(prices.index[-2:])).to_numpy()
    moves = opens[2:] / opens[1:-1] - 1

    def score(position):
        returns = position * moves - np.abs(np.diff(position, prepend=0)) * market.cost / 10_000
        spread = returns.std()
        return returns.mean() / spread if spread > 0 else 0.0

    real = score(held)
    starts = np.random.default_rng(0).integers(APART, len(held) - APART, TRIES)
    return float(np.mean([score(np.roll(held, s)) < real for s in starts]))


def recent(returns: pd.Series, days: int) -> float | None:
    """The yearly return over the last five years, or None if the test is shorter."""
    return measures(returns.iloc[-5 * days:], days)["annual"] if len(returns) >= 5 * days else None
