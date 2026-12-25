from argus.strategy import Slider, Strategy


class Momentum(Strategy):
    name = "Momentum"
    description = ("Holds if the price is higher than it was a while ago. The whole idea is that things going up "
                   "tend to keep going up, until they don't.")
    settings = [21, 63, 126, 252]       # how many days ago to compare with
    sliders = [Slider("Days to look back", 10, 300, 1, (21, 63, 126, 252))]

    def position(self, prices, setting):
        return (prices.Close > prices.Close.shift(setting)).astype(float)

    def holding(self, setting):
        return f"Holding: the price is higher than {setting} days ago."

    def cash(self, setting):
        return f"In cash: the price is not higher than {setting} days ago."

    def label(self, setting):
        return f"{setting} days"
