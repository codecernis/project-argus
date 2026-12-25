from argus.strategy import Strategy


class WeakClose(Strategy):
    name = "Weak close"
    description = "Holds for one day after a close near the day's low (internal bar strength)."
    settings = [0.1, 0.2, 0.3]     # how near the low, 0 to 1

    def position(self, prices, setting):
        ibs = (prices.Close - prices.Low) / (prices.High - prices.Low)
        return (ibs < setting).astype(float)

    def holding(self, setting):
        return "Holding: today closed near its low."

    def cash(self, setting):
        return "In cash: today did not close near its low."
