import unittest

import numpy as np
import pandas as pd

from argus import lookahead, strategy, walk
from argus.market import Market
from tests.made_up import prices

ALL, ERRORS = strategy.find()
BY_ID = {s.id: s for s in ALL}
FUND = Market(252, 3)


def closes(*values, start="2024-01-01", freq="B"):
    return pd.DataFrame({"Close": np.array(values, dtype=float)}, index=pd.date_range(start, periods=len(values), freq=freq))


class Catalogue(unittest.TestCase):
    def test_all_nine(self):
        self.assertEqual(ERRORS, {})
        self.assertEqual([s.id for s in ALL], [
            "average_of_five", "breakout", "buy_the_dip", "momentum", "monthly_trend", "moving_average_cross", "steady_risk", "turn_of_month", "winter_only"])

    def test_none_sees_the_future(self):
        df = prices(1100)
        for s in ALL:
            with self.subTest(s.id):
                self.assertIsNone(lookahead.leak(df, s, FUND))

    def test_nor_on_a_market_that_never_shuts(self):
        df = prices(1500, freq="D")
        for name in ("monthly_trend", "turn_of_month", "winter_only"):
            with self.subTest(name):
                self.assertIsNone(lookahead.leak(df, BY_ID[name], Market(365, 15)))

    def test_every_tested_setting_is_on_the_sliders(self):
        for s in ALL:
            for setting in s.settings if s.sliders else []:
                with self.subTest(s.id, setting=setting):
                    values = [round(setting * 100)] if s.id == "steady_risk" else list(setting) if isinstance(setting, tuple) else [setting]
                    self.assertAlmostEqual(np.array(s.chosen(values)).tolist(), np.array(setting).tolist())
                    for v, slider in zip(values, s.sliders, strict=True):
                        self.assertTrue(slider.low <= v <= slider.high)
                        self.assertEqual((v - slider.low) % slider.step, 0)

    def test_only_the_average_has_nothing_to_drag(self):
        self.assertEqual([s.id for s in ALL if not s.sliders], ["average_of_five"])


class Rules(unittest.TestCase):
    def test_settings_and_their_words(self):
        for name, settings, words in (
                ("momentum", [21, 63, 126, 252], "21 days"),
                ("moving_average_cross", [(10, 50), (20, 100), (50, 200)], "10 and 50 days"),
                ("breakout", [(20, 10), (55, 20), (100, 50)], "20-day high, 10-day low"),
                ("buy_the_dip", [25, 30, 35], "RSI 25"),
                ("steady_risk", [0.10, 0.15, 0.20], "10% swings"),
                ("monthly_trend", [10], "10-month average"),
                ("winter_only", [(11, 4), (10, 4), (11, 5)], "November to April"),
                ("turn_of_month", [(1, 3), (1, 4), (4, 3)], "last day, first 3")):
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

    def test_monthly_trend_only_moves_on_a_months_first_close(self):
        df = prices(900)
        got = BY_ID["monthly_trend"].position(df, 10)
        moved = got.index[got.diff().fillna(0) != 0]
        self.assertGreater(len(moved), 1)
        first = df.index[df.index.month != np.roll(df.index.month, 1)]
        self.assertTrue(set(moved) <= set(first))
        for day in first[12:]:
            at = df.index.get_loc(day)
            self.assertEqual(got[day], float(df.Close.iloc[at] > df.Close.iloc[at - 209:at + 1].mean()))

    def test_winter_only(self):
        got = BY_ID["winter_only"].position(prices(600), (11, 4))
        # Decided at the last close of October, a Friday, for Monday 2 November. Out from the last close of April, for 1 May.
        self.assertEqual([got[d] for d in ("2020-10-29", "2020-10-30", "2021-04-29", "2021-04-30")], [0, 1, 1, 0])

    def test_turn_of_month(self):
        got = BY_ID["turn_of_month"].position(prices(300), (1, 3))
        # June 2020 ends on a Tuesday. Held over 30 June and 1, 2 and 3 July, so decided on the closes before each.
        self.assertEqual([got[d] for d in ("2020-06-26", "2020-06-29", "2020-06-30", "2020-07-01", "2020-07-02", "2020-07-03")], [0, 1, 1, 1, 1, 0])
        daily = BY_ID["turn_of_month"].position(prices(300, freq="D"), (1, 3))
        self.assertEqual([daily[d] for d in ("2020-05-29", "2020-05-30", "2020-06-02", "2020-06-03")], [0, 1, 1, 0])

    def test_average_of_five(self):
        df, middle = prices(700), {"breakout": (55, 20), "buy_the_dip": 30, "momentum": 126, "moving_average_cross": (20, 100), "steady_risk": 0.15}
        want = sum(BY_ID[name].position(df, at) for name, at in middle.items()) / 5
        pd.testing.assert_series_equal(BY_ID["average_of_five"].position(df, None), want, check_names=False)

    def test_nobody_leaves_a_gap_while_warming_up(self):
        df = prices(700)
        for s in ALL:
            for setting in s.settings:
                with self.subTest(s.id, setting=setting):
                    self.assertFalse(s.position(df, setting).isna().any())


if __name__ == "__main__":
    unittest.main()
