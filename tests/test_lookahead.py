import unittest

import pandas as pd

from argus import lookahead, strategy
from argus.market import Market
from argus.strategy import Fitted, Strategy
from tests.made_up import prices

FUND = Market(252, 3)


def peek(rule):
    class Peek(Strategy):
        id, name, description = "peek", "Peek", "Test"
        def position(self, p, setting): return rule(p).astype(float)
        def holding(self, setting): return "in"
        def cash(self, setting): return "out"
    return Peek()


class Caught(unittest.TestCase):
    def test_the_planted_cheat(self):
        self.assertIn("changed", lookahead.leak(prices(1100), lookahead.Planted(), FUND))

    def test_the_shape_of_tomorrow_is_a_leak_too(self):
        rules = {
            "tomorrow closes up": lambda p: p.Close.shift(-1) > p.Open.shift(-1),
            "tomorrow is wilder": lambda p: (p.High / p.Low).shift(-1) > p.High / p.Low,
            "tomorrow is busier": lambda p: p.Volume.shift(-1) > p.Volume,
            "tomorrow closes near its high": lambda p: ((p.Close - p.Low) / (p.High - p.Low)).shift(-1) > 0.5,
        }
        for seed in range(4):
            df = prices(1100, seed=seed)
            for name, rule in rules.items():
                with self.subTest(name, seed=seed):
                    self.assertIsNotNone(lookahead.leak(df, peek(rule), FUND))

    def test_a_peek_that_rarely_matters_is_still_caught(self):
        real = {s.id: s for s in strategy.find()[0]}
        for seed in range(6):
            df = prices(1100, seed=seed)
            for name, setting in (("buy_the_dip", 35), ("breakout", (20, 10))):
                rule = lambda p: (real[name].position(p, setting) > 0) & (p.Close.shift(-1) > p.Close)
                with self.subTest(name, seed=seed):
                    self.assertIsNotNone(lookahead.leak(df, peek(rule), FUND))

    def test_a_setting_that_depends_on_the_future(self):
        class Remembers(Strategy):
            id, name, description = "remembers", "Remembers", "Test"
            last = ""

            def fit(self, past, rows, market):
                return Fitted(None, self.last)

            def decide(self, seen, model):
                self.last = str(seen.Close.iloc[-1])
                return pd.DataFrame({"position": 0.0, "reason": "out"}, index=seen.index)

        self.assertIn("setting", lookahead.leak(prices(1100), Remembers(), FUND))

    def test_too_little_history_is_not_a_pass(self):
        with self.assertRaisesRegex(ValueError, "two years"):
            lookahead.leak(prices(400), lookahead.Planted(), FUND)


class Scramble(unittest.TestCase):
    def test_scrambled_prices_are_still_possible_prices(self):
        df = prices(400)
        out = lookahead.scramble(df, 200, 1, 20)
        self.assertTrue((out[["Open", "High", "Low", "Close"]] > 0).all().all())
        self.assertTrue((out.High >= out[["Open", "Close"]].max(axis=1)).all())
        self.assertTrue((out.Low <= out[["Open", "Close"]].min(axis=1)).all())
        pd.testing.assert_frame_equal(out.iloc[:201], df.iloc[:201])
        self.assertTrue((out.Close.iloc[201:] != df.Close.iloc[201:]).all())

    def test_whole_number_volume_is_fine(self):
        lookahead.scramble(prices(400).astype({"Volume": "int64"}), 200, 1, 20)


if __name__ == "__main__":
    unittest.main()
