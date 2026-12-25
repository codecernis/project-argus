import numpy as np
import pandas as pd

from argus.market import days_in_year
from argus.strategy import Slider, Strategy


class MonthlyTrend(Strategy):
    name = "Monthly trend"
    description = ("Looks once a month. Holds if the price is above its average of the last ten months or so, and waits in cash if not. "
                   "Calm by design, because it can't panic on a Tuesday.")
    settings = [10]             # months in the average. Two years hold too few trades to choose between several
    sliders = [Slider("Months in the average", 6, 12, 1, (6, 8, 10, 10), "")]

    def position(self, prices, setting):
        close, month = prices.Close, pd.Series(prices.index.month, index=prices.index)
        above = close > close.rolling(setting * (30 if days_in_year(prices.index) == 365 else 21)).mean()
        # Decided on the first close of a new month, so nothing needs to know which day is a month's last.
        move = pd.Series(np.nan, index=close.index)
        first = month.diff().fillna(0) != 0
        move[first] = above[first].astype(float)
        return move.ffill().fillna(0.0)

    def holding(self, setting):
        return f"Holding: at this month's first close, the price was above its {setting}-month average."

    def cash(self, setting):
        return f"In cash: at this month's first close, the price was not above its {setting}-month average."

    def label(self, setting):
        return f"{setting}-month average"
