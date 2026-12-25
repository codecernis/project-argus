from pathlib import Path

from argus.strategy import Strategy, load

# The five older rules, each at its middle setting.
MIDDLE = {"breakout": (55, 20), "buy_the_dip": 30, "momentum": 126, "moving_average_cross": (20, 100), "steady_risk": 0.15}


class AverageOfFive(Strategy):
    name = "Average of five"
    description = ("Asks Breakout, Buy the dip, Momentum, Moving average cross and Steady risk how much to hold, and holds the average. "
                   "A committee, but a quick one.")
    rules = None

    def position(self, prices, setting):
        if self.rules is None:
            self.rules = [(load(Path(__file__).with_name(f"{name}.py")), at) for name, at in MIDDLE.items()]
        return sum(rule.position(prices, at) for rule, at in self.rules) / len(self.rules)

    def holding(self, setting):
        return "Holding the average of what the five rules would hold."

    def cash(self, setting):
        return "In cash: none of the five rules would hold any."
