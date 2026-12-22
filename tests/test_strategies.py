import unittest

import numpy as np
import pandas as pd

from argus import lookahead, strategy, walk
from argus.market import Market
from tests.made_up import prices

FIVE, ERRORS = strategy.find()
BY_ID = {s.id: s for s in FIVE}
FUND = Market(252, 3)


def closes(*values, start="2024-01-01", freq="B"):
    return pd.DataFrame({"Close": np.array(values, dtype=float)}, index=pd.date_range(start, periods=len(values), freq=freq))


class Catalogue(unittest.TestCase):
    def test_all_five(self):
        self.assertEqual(ERRORS, {})
        self.assertEqual([s.id for s in FIVE], [
            "breakout", "buy_the_dip", "momentum", "moving_average_cross", "steady_risk"])

    def test_none_sees_the_future(self):
        df = prices(1100)
        for s in FIVE:
            with self.subTest(s.id):
                self.assertIsNone(lookahead.leak(df, s, FUND))


class Rules(unittest.TestCase):
    def test_settings_and_their_words(self):
        for name, settings, words in (
                ("momentum", [21, 63, 126, 252], "21 days"),
                ("moving_average_cross", [(10, 50), (20, 100), (50, 200)], "10 and 50 days"),
                ("breakout", [(20, 10), (55, 20), (100, 50)], "20-day high, 10-day low"),
                ("buy_the_dip", [25, 30, 35], "RSI 25"),
                ("steady_risk", [0.10, 0.15, 0.20], "10% swings")):
            with self.subTest(name):
                self.assertEqual(BY_ID[name].settings, settings)
                self.assertEqual(BY_ID[name].label(settings[0]), words)

    def test_moving_average_cross(self):
        cross = BY_ID["moving_average_cross"]
        up = pd.DataFrame({"Close": range(1, 121)}, dtype=float)
        got = cross.position(up, (10, 50))
        self.assertEqual(got.iloc[:49].sum(), 0)                 # not enough days yet
        self.assertTrue((got.iloc[49:] == 1).all())
        self.assertEqual(cross.position(up.iloc[::-1], (10, 50)).sum(), 0)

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
        df = prices(700)
        for s in FIVE:
            if s.id == "argus_forest":
                continue
            for setting in s.settings:
                with self.subTest(s.id, setting=setting):
                    self.assertFalse(s.position(df, setting).isna().any())


if __name__ == "__main__":
    unittest.main()
