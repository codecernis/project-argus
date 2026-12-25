from argus.market import days_in_year
from argus.strategy import Strategy


class TrendSteadyRisk(Strategy):
    name = "Trend with steady risk"
    description = "Holds only when the price is up on the year, and less when it is wild."
    settings = [0.10, 0.15, 0.20]

    def position(self, prices, setting):
        close = prices.Close
        year = days_in_year(prices.index)
        wild = close.pct_change().rolling(20).std() * year ** 0.5
        size = (setting / wild).clip(upper=1.0).fillna(0.0)
        return size * (close > close.shift(252))

    def holding(self, setting):
        return f"Holding: up on the year, sized for {setting:.0%} swings."

    def cash(self, setting):
        return "In cash: not up on the year."
