from argus.strategy import Strategy


class WeeklyReversal(Strategy):
    name = "Weekly reversal"
    description = "Holds after the price has fallen over the last few days or weeks."
    settings = [5, 10, 21]

    def position(self, prices, setting):
        return (prices.Close < prices.Close.shift(setting)).astype(float)

    def holding(self, setting):
        return f"Holding: the price is lower than {setting} days ago."

    def cash(self, setting):
        return f"In cash: the price is not lower than {setting} days ago."
