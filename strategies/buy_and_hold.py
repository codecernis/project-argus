import pandas as pd

from argus.strategy import Strategy


class BuyAndHold(Strategy):
    id = "buy_and_hold"
    number = "001"
    name = "Buy and hold"
    kind = "Baseline"
    description = "Buys on day one and never sells. No skill, no effort, and annoyingly hard to beat."

    def position(self, prices, setting):
        return pd.Series(1.0, index=prices.index)

    def holding(self, setting):
        return "Holding: it always is."

    def cash(self, setting):
        return "In cash: this should never happen."
