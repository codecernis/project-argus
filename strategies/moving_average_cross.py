from argus.strategy import Strategy


class MovingAverageCross(Strategy):
    name = "Moving average cross"
    description = ("Holds while the short-term average price is above the long-term one, and goes to cash when it isn't. "
                   "Late to every party, but it leaves before the police arrive.")
    settings = [(10, 50), (20, 100), (50, 200)]     # short and long averages, in days

    def position(self, prices, setting):
        short, long = setting
        return (prices.Close.rolling(short).mean() > prices.Close.rolling(long).mean()).astype(float)

    def holding(self, setting):
        return f"Holding: the {setting[0]}-day average is above the {setting[1]}-day."

    def cash(self, setting):
        return f"In cash: the {setting[0]}-day average is not above the {setting[1]}-day."

    def label(self, setting):
        return f"{setting[0]} and {setting[1]} days"
