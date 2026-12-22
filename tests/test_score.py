import unittest

import numpy as np
import pandas as pd

from argus import score, walk
from argus.market import Market
from tests.made_up import prices

FREE = Market(252, 0)


class Measures(unittest.TestCase):
    def test_by_hand(self):
        m = score.measures(pd.Series([0.10, -0.50, 0.20]), 3)
        self.assertAlmostEqual(m["money"], 1.1 * 0.5 * 1.2 - 1)
        self.assertAlmostEqual(m["annual"], 1.1 * 0.5 * 1.2 - 1)
        self.assertAlmostEqual(m["drop"], -0.5)
        mean, sd = -0.2 / 3, np.std([0.1, -0.5, 0.2], ddof=1)
        self.assertAlmostEqual(m["risk"], mean / sd * 3 ** 0.5)

    def test_a_loss_on_day_one_counts_as_a_drop(self):
        self.assertAlmostEqual(score.measures(pd.Series([-0.2, 0.1]), 252)["drop"], -0.2)

    def test_never_invested(self):
        self.assertEqual(score.measures(pd.Series([0.0, 0.0, 0.0]), 252), {"risk": 0.0, "money": 0.0, "annual": 0.0, "drop": 0.0})


class Luck(unittest.TestCase):
    def setUp(self):
        self.df = prices(800)
        opens = self.df.Open
        self.perfect = (opens.shift(-2) > opens.shift(-1)).astype(float)

    def luck(self, position):
        return score.luck(self.df, walk.simulate(self.df, position, 0), FREE)

    def test_perfect_and_worst_timing(self):
        self.assertGreater(self.luck(self.perfect), 0.99)
        self.assertLess(self.luck(1 - self.perfect), 0.01)

    def test_always_in_or_always_out_has_no_timing(self):
        for value in (0.0, 1.0):
            self.assertIsNone(self.luck(pd.Series(value, index=self.df.index)))

    def test_too_few_days(self):
        short = self.perfect.iloc[:128]
        self.assertIsNone(score.luck(self.df.iloc[:128], walk.simulate(self.df.iloc[:128], short, 0), FREE))

    def test_same_answer_twice(self):
        position = (self.df.Close > self.df.Close.shift(20)).astype(float)
        self.assertEqual(self.luck(position), self.luck(position))

    def test_only_the_days_it_was_judged_on(self):
        late = self.perfect.iloc[300:]
        self.assertGreater(score.luck(self.df, walk.simulate(self.df, late, 0), FREE), 0.99)


if __name__ == "__main__":
    unittest.main()
