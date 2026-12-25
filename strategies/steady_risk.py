from argus.market import days_in_year
from argus.strategy import Slider, Strategy


class SteadyRisk(Strategy):
    name = "Steady risk"
    description = ("Never guesses which way the price will go. It holds less when prices get wild and more when "
                   "they calm down, so the ride stays about as bumpy all the way.")
    settings = [0.10, 0.15, 0.20]       # how bumpy the ride may be, as yearly volatility
    sliders = [Slider("Yearly swing to aim for", 5, 50, 1, (20, 20, 15, 15), "%")]

    def chosen(self, values):
        return values[0] / 100

    def position(self, prices, setting):
        wild = prices.Close.pct_change().rolling(20).std() * days_in_year(prices.index) ** 0.5
        return (setting / wild).clip(upper=1.0).fillna(0.0)

    def holding(self, setting):
        return f"Holding just enough to keep yearly swings near {setting:.0%}."

    def cash(self, setting):
        return "In cash: not enough days yet to measure how wild prices are."

    def label(self, setting):
        return f"{setting:.0%} swings"
