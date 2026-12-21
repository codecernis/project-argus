import unittest

import pandas as pd

from argus import luck, walk
from tests.test_walk import adjusted


class Luck(unittest.TestCase):
    def setUp(self):
        self.df = adjusted(800)
        opens = self.df.Open
        self.perfect = (opens.shift(-2) > opens.shift(-1)).astype(float)

    def beats(self, position):
        return luck.beats(self.df, walk.simulate(self.df, position, 0), 0, 252)

    def test_perfect_and_worst_timing(self):
        self.assertGreater(self.beats(self.perfect), 0.99)
        self.assertLess(self.beats(1 - self.perfect), 0.01)

    def test_always_in_or_always_out_has_no_timing(self):
        for value in (0.0, 1.0):
            self.assertIsNone(self.beats(pd.Series(value, index=self.df.index)))

    def test_same_answer_twice(self):
        position = (self.df.Close > self.df.Close.shift(20)).astype(float)
        self.assertEqual(self.beats(position), self.beats(position))
