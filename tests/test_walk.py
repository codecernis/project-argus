import unittest

import numpy as np
import pandas as pd

from argus import prices, walk
from argus.assets import Asset
from argus.strategy import Strategy
from tests.helpers import raw

FUND = Asset("X", "Made up", 252, 10)


def adjusted(days=900, **kw):
    return prices.adjust(raw(days, **kw))


class Spy(Strategy):
    """Remembers what it was shown."""
    id, number, name, kind, description = "spy", "900", "Spy", "Test", "Test"

    def __init__(self):
        self.fits, self.decides = [], []

    def fit(self, past, rows, asset):
        self.fits.append((past.index[0], past.index[-1], rows))
        return None

    def decide(self, seen, model):
        self.decides.append(seen.index[-1])
        return pd.DataFrame({"position": 1.0, "reason": "in", "setting": ""}, index=seen.index)


class WalkForward(unittest.TestCase):
    def test_blocks_and_what_fit_is_shown(self):
        df, spy = adjusted(700), Spy()
        out = walk.walk_forward(df, spy, FUND)
        self.assertEqual(out.index[0], df.index[504])
        self.assertEqual(out.index[-1], df.index[-1])
        self.assertFalse(out.index.has_duplicates)
        self.assertEqual([f[1] for f in spy.fits], [df.index[i] for i in (504, 567, 630, 693)])
        self.assertEqual(spy.decides, [df.index[i] for i in (566, 629, 692, 699)])
        self.assertEqual({f[2] for f in spy.fits}, {504})

    def test_warm_up_is_at_most_300_earlier_days(self):
        df, spy = adjusted(1000), Spy()
        walk.walk_forward(df, spy, FUND)
        last_fit = 504 + 63 * 7
        self.assertEqual(spy.fits[7][0], df.index[last_fit - 504 - 300 + 1])

    def test_too_little_history(self):
        with self.assertRaisesRegex(ValueError, "two years"):
            walk.walk_forward(adjusted(400), Spy(), FUND)


class Simulate(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"Open": [100.0, 100, 110, 99, 99, 99]}, index=pd.date_range("2024-01-01", periods=6))

    def position(self, *values):
        return pd.Series(values, index=self.df.index, dtype=float)

    def test_decide_at_close_trade_at_next_open(self):
        got = walk.simulate(self.df, self.position(1, 0, 0, 0, 0, 0), 0)
        np.testing.assert_allclose(got.returns, [0.10, 0, 0, 0])
        got = walk.simulate(self.df, self.position(0, 1, 0, 0, 0, 0), 0)
        np.testing.assert_allclose(got.returns, [0, -0.10, 0, 0])

    def test_holding_matches_the_opens(self):
        df = adjusted(900)
        got = walk.simulate(df, pd.Series(1.0, index=df.index), 0)
        self.assertAlmostEqual((1 + got.returns).prod(), df.Open.iloc[-1] / df.Open.iloc[1], places=10)
        self.assertEqual(got.trades, 1)

    def test_small_changes_are_skipped_but_selling_out_is_not(self):
        got = walk.simulate(self.df, self.position(0.50, 0.54, 0.56, 0.04, 0, 0), 0)
        self.assertEqual(got.held.tolist(), [0.50, 0.50, 0.56, 0.04])
        got = walk.simulate(self.df, self.position(0.05, 0.0, 0.04, 0, 0, 0), 0)
        self.assertEqual(got.held.tolist(), [0.05, 0, 0, 0])

    def test_cost_is_on_the_amount_traded(self):
        flat = pd.DataFrame({"Open": 100.0}, index=self.df.index)
        got = walk.simulate(flat, self.position(1, 1, 0.5, 0.5, 0, 0), 10)
        np.testing.assert_allclose(got.returns, [-0.001, 0, -0.0005, 0], atol=1e-15)


class Measures(unittest.TestCase):
    def test_by_hand(self):
        m = walk.measures(pd.Series([0.10, -0.50, 0.20]), 3)
        self.assertAlmostEqual(m["money"], 1.1 * 0.5 * 1.2 - 1)
        self.assertAlmostEqual(m["annual"], 1.1 * 0.5 * 1.2 - 1)
        self.assertAlmostEqual(m["drop"], -0.5)
        mean, sd = -0.2 / 3, np.std([0.1, -0.5, 0.2], ddof=1)
        self.assertAlmostEqual(m["risk"], mean / sd * 3 ** 0.5)

    def test_a_loss_on_day_one_counts_as_a_drop(self):
        self.assertAlmostEqual(walk.measures(pd.Series([-0.2, 0.1]), 252)["drop"], -0.2)

    def test_never_invested(self):
        self.assertEqual(walk.measures(pd.Series([0.0, 0.0, 0.0]), 252), {"risk": 0.0, "money": 0.0, "annual": 0.0, "drop": 0.0})
