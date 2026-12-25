import numpy as np
import pandas as pd

from argus.strategy import Strategy


class DipInUptrend(Strategy):
    name = "Dip in an uptrend"
    description = "Buys a two-day fall, but only while the price is above its 200-day average."
    settings = [5, 10]     # how low two-day RSI has to go

    def position(self, prices, setting):
        close = prices.Close
        change = close.diff()
        def average(moves):
            return moves.ewm(alpha=1 / 2, min_periods=2, adjust=False).mean()
        up, down = average(change.clip(lower=0)), average((-change).clip(lower=0))
        rsi = 100 * up / (up + down)
        move = pd.Series(np.nan, index=prices.index)
        move[(rsi < setting) & (close > close.rolling(200).mean())] = 1.0
        move[close > close.rolling(5).mean()] = 0.0
        return move.ffill().fillna(0.0)

    def holding(self, setting):
        return "Holding: bought a dip, waiting for a close above the 5-day average."

    def cash(self, setting):
        return "In cash: waiting for a sharp dip in an uptrend."
