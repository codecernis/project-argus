from calendar import month_name

import pandas as pd

from argus.market import next_day
from argus.strategy import Slider, Strategy


class WinterOnly(Strategy):
    name = "Winter only"
    description = ("Holds from about November to April and sits out the rest. The old saying is \"sell in May and go away\". "
                   "It never looks at the price.")
    settings = [(11, 4), (10, 4), (11, 5)]      # the first and last month held
    sliders = [Slider("First month held", 8, 12, 1, (11, 11, 11, 11), "month"), Slider("Last month held", 1, 6, 1, (4, 4, 4, 4), "month")]

    def position(self, prices, setting):
        first, last = setting
        month = next_day(prices.index).month
        return pd.Series(((month >= first) | (month <= last)).astype(float), index=prices.index)

    def holding(self, setting):
        return f"Holding: it's between {month_name[setting[0]]} and {month_name[setting[1]]}."

    def cash(self, setting):
        return f"In cash: waiting for {month_name[setting[0]]}."

    def label(self, setting):
        return f"{month_name[setting[0]]} to {month_name[setting[1]]}"
