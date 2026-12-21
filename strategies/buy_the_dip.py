import numpy as np
import pandas as pd

from argus.strategy import Strategy

RECOVERED = 55


class BuyTheDip(Strategy):
    id = "buy_the_dip"
    number = "005"
    name = "Buy the dip"
    kind = "Reversal"
    description = ("Waits for a sharp fall, measured by RSI, buys, and sells once the price has recovered. "
                   "Spends most of its life waiting.")
    settings = [25, 30, 35]             # how low RSI has to go

    def position(self, prices, setting):
        change = prices.Close.diff()
        def average(moves):
            return moves.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        up, down = average(change.clip(lower=0)), average((-change).clip(lower=0))
        rsi = 100 * up / (up + down)
        move = pd.Series(np.nan, index=prices.index)
        move[rsi < setting] = 1.0
        move[rsi > RECOVERED] = 0.0
        return move.ffill().fillna(0.0)

    def holding(self, setting):
        return f"Holding: bought when RSI fell below {setting}, waiting for it to pass {RECOVERED}."

    def cash(self, setting):
        return f"In cash: waiting for RSI to fall below {setting}."
