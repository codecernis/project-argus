import unittest

import numpy as np
import pandas as pd

from argus import lookahead, strategy
from argus.assets import ASSETS
from tests.helpers import raw
from tests.test_strategy import REAL
from tests.test_walk import adjusted

SEVEN, ERRORS = strategy.find(REAL)
BY_ID = {s.id: s for s in SEVEN}


def closes(*values, start="2024-01-01", freq="B"):
    return pd.DataFrame({"Close": np.array(values, dtype=float)}, index=pd.date_range(start, periods=len(values), freq=freq))


class Catalogue(unittest.TestCase):
    def test_all_seven(self):
        self.assertEqual(ERRORS, {})
        self.assertEqual([(s.number, s.id) for s in SEVEN], [
            ("001", "buy_and_hold"), ("002", "moving_average_cross"), ("003", "momentum"), ("004", "breakout"),
            ("005", "buy_the_dip"), ("006", "steady_risk"), ("007", "argus_forest")])

    def test_none_sees_the_future(self):
        df = adjusted(1100)
        for s in SEVEN:
            with self.subTest(s.id):
                self.assertIsNone(lookahead.leak(df, s, ASSETS["SPY"]))


class Rules(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(BY_ID["momentum"].settings, [21, 63, 126, 252])
        self.assertEqual(BY_ID["breakout"].settings, [(20, 10), (55, 20), (100, 50)])
        self.assertEqual(BY_ID["buy_the_dip"].settings, [25, 30, 35])
        self.assertEqual(BY_ID["steady_risk"].settings, [0.10, 0.15, 0.20])

    def test_momentum(self):
        got = BY_ID["momentum"].position(closes(5, 4, 3, 6, 4, 2), 2)
        self.assertEqual(got.tolist(), [0, 0, 0, 1, 1, 0])

    def test_breakout_buys_a_new_high_and_sells_a_new_low(self):
        got = BY_ID["breakout"].position(closes(10, 9, 10, 11, 10.5, 10.2, 10.1, 12), (3, 2))
        #                      too early ----- | new high, not a low yet, 2-day low, stays out, new high
        self.assertEqual(got.tolist(), [0, 0, 0, 1, 1, 0, 0, 1])

    def test_buy_the_dip_buys_a_fall_and_sells_the_recovery(self):
        fall, rise = np.linspace(100, 60, 30), np.linspace(61, 110, 30)
        got = BY_ID["buy_the_dip"].position(closes(*([100, 101] * 10), *fall, *rise), 30)
        self.assertEqual(got.iloc[:20].sum(), 0)
        self.assertEqual(got.iloc[49], 1)
        self.assertEqual(got.iloc[-1], 0)

    def test_steady_risk_holds_less_when_wild(self):
        calm = closes(*[100 * 1.0001 ** i for i in range(40)])
        self.assertEqual(BY_ID["steady_risk"].position(calm, 0.10).iloc[-1], 1.0)
        wild = [100.0]
        for i in range(60):
            wild.append(wild[-1] * (1.02 if i % 2 else 0.98))
        got = BY_ID["steady_risk"].position(closes(*wild), 0.10).iloc[-1]
        self.assertAlmostEqual(got, 0.10 / (np.std([0.02, -0.02] * 10, ddof=1) * 252 ** 0.5), places=6)
        daily = BY_ID["steady_risk"].position(closes(*wild, freq="D"), 0.10).iloc[-1]
        self.assertAlmostEqual(daily, got * (252 / 365) ** 0.5, places=6)

    def test_nobody_leaves_a_gap_while_warming_up(self):
        df = adjusted(700)
        for s in SEVEN[:6]:
            for setting in s.settings:
                with self.subTest(s.id, setting=setting):
                    self.assertFalse(s.position(df, setting).isna().any())


class Forest(unittest.TestCase):
    def setUp(self):
        self.labels = type(BY_ID["argus_forest"]).fit.__globals__["labels"]

    def label(self, highs, lows, vol=0.02):
        """Buy at 100 on day 1. Win at about +4.1%, lose at about -2.0%."""
        n = 11
        df = pd.DataFrame({"Open": 100.0, "High": 100.5, "Low": 99.5, "Close": 100.0}, index=range(n))
        for day, value in highs.items():
            df.loc[day, "High"] = value
        for day, value in lows.items():
            df.loc[day, "Low"] = value
        return self.labels(df, pd.Series(vol, index=df.index))

    def test_labels(self):
        self.assertEqual(self.label({3: 105}, {})[0], 1)
        self.assertEqual(self.label({10: 105}, {})[0], 1)
        self.assertEqual(self.label({5: 105}, {3: 97})[0], 0)
        self.assertEqual(self.label({3: 105}, {3: 97})[0], 0)      # both on one day
        self.assertEqual(self.label({}, {})[0], 0)                 # neither
        self.assertEqual(self.label({0: 105}, {})[0], 0)           # before it was bought

    def test_unfinished_trades_have_no_label(self):
        self.assertTrue(np.isnan(self.label({}, {})[1:]).all())

    def test_same_seed_same_answer(self):
        df, spy, s = adjusted(600), ASSETS["SPY"], BY_ID["argus_forest"]
        one, two = (s.decide(df, s.fit(df, 504, spy)) for _ in range(2))
        pd.testing.assert_frame_equal(one, two)
        self.assertEqual(set(one.position.unique()) - {0.0, 1.0}, set())
        self.assertTrue(one.reason[one.position == 1].str.startswith("Holding").all())
