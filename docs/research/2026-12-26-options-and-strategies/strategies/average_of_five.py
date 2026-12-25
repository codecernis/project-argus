from argus.strategy import FOLDER, Strategy, load

MIDDLE = {"breakout": (55, 20), "buy_the_dip": 30, "momentum": 126,
          "moving_average_cross": (20, 100), "steady_risk": 0.15}


class AverageOfFive(Strategy):
    name = "Average of five"
    description = "Holds the average of what the five older rules would hold."

    def position(self, prices, setting):
        parts = [load(FOLDER / f"{n}.py").position(prices, s) for n, s in MIDDLE.items()]
        return sum(parts) / len(parts)

    def holding(self, setting):
        return "Holding the share the five rules average to."

    def cash(self, setting):
        return "In cash: none of the five rules is holding."
