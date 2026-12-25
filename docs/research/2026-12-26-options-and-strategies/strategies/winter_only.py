import pandas as pd

from argus.strategy import Strategy


class WinterOnly(Strategy):
    name = "Winter only"
    description = "Sell in May and go away: holds only in the colder half of the year."
    settings = [(11, 4), (10, 4), (11, 5)]     # first and last month held

    def position(self, prices, setting):
        start, end = setting
        month = (prices.index + pd.offsets.BDay(1)).month     # the day the decision is held over
        return pd.Series(((month >= start) | (month <= end)).astype(float), index=prices.index)

    def label(self, setting):
        return f"months {setting[0]} to {setting[1]}"

    def holding(self, setting):
        return "Holding: it's the winter half."

    def cash(self, setting):
        return "In cash: it's the summer half."
