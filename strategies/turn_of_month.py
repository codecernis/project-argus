import numpy as np
import pandas as pd

from argus.market import days_in_year, next_day
from argus.strategy import Slider, Strategy


class TurnOfMonth(Strategy):
    name = "Turn of month"
    description = ("Holds for the last day or so of each month and the first few of the next, when wages and pensions get invested. "
                   "The other three weeks, it does nothing.")
    settings = [(1, 3), (1, 4), (4, 3)]         # trading days at a month's end, and at its start
    sliders = [Slider("Days at a month's end", 1, 10, 1, (1, 1, 1, 1)), Slider("Days at a month's start", 1, 10, 1, (3, 3, 3, 3))]

    def position(self, prices, setting):
        end, start = setting
        week = "1111111" if days_in_year(prices.index) == 365 else "1111100"
        day = next_day(prices.index).values.astype("datetime64[D]")
        month = day.astype("datetime64[M]")
        gone = np.busday_count(month.astype("datetime64[D]"), day, weekmask=week)           # days of the month before this one
        left = np.busday_count(day, (month + np.timedelta64(1, "M")).astype("datetime64[D]"), weekmask=week)     # and still to come, with this one
        return pd.Series(((gone < start) | (left <= end)).astype(float), index=prices.index)

    def holding(self, setting):
        return "Holding: a month is about to end, or has just begun."

    def cash(self, setting):
        return "In cash: waiting for the month's end."

    def label(self, setting):
        return f"last {'day' if setting[0] == 1 else f'{setting[0]} days'}, first {setting[1]}"
