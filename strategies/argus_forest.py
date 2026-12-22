"""The original Argus, with its faults fixed: nine price and volume signals, and a forest that votes on them."""
import numpy as np
import pandas as pd

from argus.strategy import Fitted, Strategy

DAYS = 10               # how long a trade has to win
WIN, LOSE = 2.0, 1.0    # in days' worth of normal movement


def spread(s, n):
    """How unusual today is, against the last n days."""
    return (s - s.rolling(n).mean()) / s.rolling(n).std().replace(0, np.nan)


def signals(d):
    """The nine signals, and normal daily movement."""
    close, high, low = d.Close, d.High, d.Low
    volume = d.Volume.where(d.Volume > 0).ffill()       # a day with none recorded says nothing, so keep the last
    def ema(s, n):
        return s.ewm(span=n, adjust=False).mean()
    def wilder(s):
        return s.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    change, returns = close.diff(), close.pct_change()
    up, down = wilder(change.clip(lower=0)), wilder((-change).clip(lower=0))
    slow = ema(close, 26)
    macd = ema(close, 12) - slow
    true_range = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    middle, sd = close.rolling(20).mean(), close.rolling(20).std()
    flow = (np.sign(change) * volume).cumsum().fillna(0).to_numpy()
    x = np.arange(10) - 4.5
    slope = np.lib.stride_tricks.sliding_window_view(flow, 10) @ x / (x @ x)
    out = pd.DataFrame({
        "rsi": 100 * up / (up + down),
        "ema_cross": macd / slow,
        "macd": (macd - ema(macd, 9)) / close,
        "range": wilder(true_range) / close,
        "band": (close - middle + 2 * sd) / (4 * sd),
        "calm": spread(returns.rolling(20).std() / returns.rolling(60).std(), 120),
        "flow": spread(pd.Series(np.r_[np.full(9, np.nan), slope], index=d.index), 60),
        "volume": volume / volume.rolling(20).mean(),
        "divergence": spread(volume.pct_change(5), 60) - spread(close.pct_change(5), 60),
    }, index=d.index)
    return out.replace([np.inf, -np.inf], np.nan).round(9), returns.rolling(20).std()


def labels(d, normal):
    """1 if buying at tomorrow's open hits the win level before the lose level. Blank until the 10 days are over."""
    n = len(d) - DAYS
    out = np.full(len(d), np.nan)
    if n <= 0:
        return out
    windows, move = np.lib.stride_tricks.sliding_window_view, normal.to_numpy()[:n]
    bought = d.Open.to_numpy()[1:n + 1]
    won = windows(d.High.to_numpy()[1:], DAYS)[:n] >= (bought * np.exp(WIN * move))[:, None]
    lost = windows(d.Low.to_numpy()[1:], DAYS)[:n] <= (bought * np.exp(-LOSE * move))[:, None]
    first_win = np.where(won.any(1), won.argmax(1), DAYS)
    first_loss = np.where(lost.any(1), lost.argmax(1), DAYS)
    out[:n] = first_win < first_loss            # both on one day counts as a loss
    out[np.isnan(normal.to_numpy())] = np.nan
    return out


class ArgusForest(Strategy):
    name = "Argus forest"
    description = ("200 decision trees read nine price and volume signals and vote on whether a trade would win. "
                   "It holds when the odds look better than usual. Looks clever.")

    def fit(self, past, rows, market):
        from sklearn.ensemble import RandomForestClassifier
        if (past.Volume > 0).mean() < 0.5:
            raise ValueError("needs trading volume, which Yahoo doesn't have for all of this ticker's history")
        x, normal = signals(past)
        y = labels(past, normal)
        known = x.notna().all(axis=1).to_numpy() & ~np.isnan(y)
        known[:-rows] = False
        if not known.any():
            raise ValueError("has too few days with full price and volume to learn from")
        forest = RandomForestClassifier(200, max_depth=8, min_samples_leaf=50, random_state=42, n_jobs=1)
        return Fitted((forest.fit(x[known], y[known].astype(int)), y[known].mean()))

    def decide(self, prices, model):
        forest, usual = model
        x, _ = signals(prices)
        odds = np.zeros(len(x))
        if 1 in forest.classes_:
            odds = forest.predict_proba(x.fillna(0))[:, list(forest.classes_).index(1)]
        buy = odds > usual
        return pd.DataFrame({
            "position": buy.astype(float),
            "reason": [f"Holding: the odds of a win are {p:.1%}, above the usual {usual:.1%}." if b else
                       f"In cash: the odds of a win are {p:.1%}, not above the usual {usual:.1%}." for b, p in zip(buy, odds)],
        }, index=prices.index)
