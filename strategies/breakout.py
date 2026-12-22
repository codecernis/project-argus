import numpy as np
import pandas as pd

from argus.strategy import Strategy


class Breakout(Strategy):
    name = "Breakout"
    description = ("Buys when the price closes at a new high, and sells when it closes at a new low. "
                   "Mostly small losses, paid for by the occasional big run.")
    settings = [(20, 10), (55, 20), (100, 50)]      # days for the high, days for the low

    def position(self, prices, setting):
        close, (high, low) = prices.Close, setting
        move = pd.Series(np.nan, index=prices.index)
        move[close > close.shift().rolling(high).max()] = 1.0
        move[close < close.shift().rolling(low).min()] = 0.0
        return move.ffill().fillna(0.0)

    def holding(self, setting):
        return f"Holding: it hit a {setting[0]}-day high and hasn't closed at a {setting[1]}-day low since."

    def cash(self, setting):
        return f"In cash: waiting for a {setting[0]}-day high."

    def label(self, setting):
        return f"{setting[0]}-day high, {setting[1]}-day low"
