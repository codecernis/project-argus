import numpy as np
import pandas as pd

from argus.market import days_in_year
from argus.strategy import Strategy


class TurnOfMonth(Strategy):
    name = "Turn of month"
    description = "Holds only around the change of month."
    settings = [(1, 3), (1, 4), (4, 3)]     # trading days at the end of a month, and at the start

    def position(self, prices, setting):
        before, after = setting
        # The day this decision is held over, worked out from the calendar alone. Holidays are ignored.
        week = "1111111" if days_in_year(prices.index) == 365 else "1111100"
        today = prices.index.values.astype("datetime64[D]")
        day = np.busday_offset(today, 1, roll="backward", weekmask=week)
        month = day.astype("datetime64[M]")
        first, next_first = month.astype("datetime64[D]"), (month + 1).astype("datetime64[D]")
        nth = np.busday_count(first, day, weekmask=week) + 1
        left = np.busday_count(day, next_first, weekmask=week)
        return pd.Series(((nth <= after) | (left <= before)).astype(float), index=prices.index)

    def label(self, setting):
        return f"last {setting[0]} and first {setting[1]} days"

    def holding(self, setting):
        return "Holding: it's the turn of the month."

    def cash(self, setting):
        return "In cash: waiting for the month to turn."
