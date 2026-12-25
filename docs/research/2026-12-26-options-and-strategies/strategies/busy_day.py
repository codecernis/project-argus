from argus.strategy import Strategy


class BusyDay(Strategy):
    name = "Busy day"
    description = "Holds for a while after a day with unusually heavy trading."
    settings = [10, 20, 40]     # days held afterwards

    def position(self, prices, setting):
        volume = prices.Volume
        busy = (volume > volume.rolling(50).quantile(0.9)) & (volume > 0)
        return busy.astype(float).rolling(setting, min_periods=1).max()

    def holding(self, setting):
        return "Holding: there was a very busy day recently."

    def cash(self, setting):
        return "In cash: no very busy day recently."
