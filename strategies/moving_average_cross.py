from argus.strategy import Slider, Strategy


class MovingAverageCross(Strategy):
    name = "Moving average cross"
    description = ("Holds while the short-term average price is above the long-term one, and goes to cash when it isn't. "
                   "Late to every party, but it leaves before the police arrive.")
    settings = [(10, 50), (20, 100), (50, 200)]     # short and long averages, in days
    sliders = [Slider("Short average", 5, 100, 5, (10, 20, 50, 50)), Slider("Long average", 20, 300, 10, (50, 100, 200, 200))]
    order = "rising"

    def position(self, prices, setting):
        short, long = setting
        return (prices.Close.rolling(short).mean() > prices.Close.rolling(long).mean()).astype(float)

    def holding(self, setting):
        return f"Holding: the {setting[0]}-day average is above the {setting[1]}-day."

    def cash(self, setting):
        return f"In cash: the {setting[0]}-day average is not above the {setting[1]}-day."

    def label(self, setting):
        return f"{setting[0]} and {setting[1]} days"
