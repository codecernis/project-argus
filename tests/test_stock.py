import unittest

import pandas as pd

from argus import stock
from tests import made_up


def closes(values, start="2020-01-01"):
    return pd.Series([float(v) for v in values], index=pd.bdate_range(start, periods=len(values)))


class Ride(unittest.TestCase):
    def test_the_deepest_fall_and_the_way_back(self):
        c = closes([100, 120, 60, 90, 120, 130])
        r = stock.ride(c, 252)
        self.assertAlmostEqual(r["drop"], -0.5)
        self.assertEqual((r["top"], r["bottom"], r["back"]), tuple(str(c.index[i].date()) for i in (1, 2, 4)))
        self.assertIsNone(r["swing"])       # too few days to say

    def test_never_back(self):
        self.assertIsNone(stock.ride(closes([100, 50, 99]), 252)["back"])

    def test_never_fell(self):
        r = stock.ride(closes([1, 2, 3]), 252)
        self.assertEqual((r["drop"], r["top"], r["bottom"], r["back"]), (0.0, None, None, None))

    def test_the_swing(self):
        c = made_up.prices(300).Close
        self.assertAlmostEqual(stock.ride(c, 252)["swing"], c.pct_change().std() * 252 ** 0.5)


class Ranges(unittest.TestCase):
    def test_a_jump_that_may_be_a_mistake_is_named_only_where_it_counts(self):
        df = made_up.prices(2000, start="2019-01-01")
        c = df.Close.copy()
        c[:] = 100.0
        c.iloc[500:] = 30.0
        got = stock.ranges(df.assign(Close=c), 252, df.index[500])
        self.assertEqual([r["ride"]["jump"] for r in got], [None, None, None, str(df.index[500].date())])
        self.assertIsNone(stock.ranges(df.assign(Close=c), 252)[3]["ride"]["jump"])

    def test_a_false_spike_is_named_too(self):
        df = made_up.prices(2000, start="2019-01-01")
        c = df.Close.copy()
        c[:] = 100.0
        c.iloc[500] = 250.0
        self.assertEqual(stock.ranges(df.assign(Close=c), 252, df.index[500])[3]["ride"]["jump"], str(df.index[500].date()))

    def test_where_each_starts(self):
        df = made_up.prices(2000, start="2019-01-01")
        got = {r["id"]: r for r in stock.ranges(df, 252)}
        self.assertEqual(list(got), ["YTD", "1Y", "5Y", "Max"])
        last = df.index[-1]
        self.assertEqual(df.index[got["YTD"]["from"]].year, last.year - 1)
        self.assertEqual(df.index[got["YTD"]["from"] + 1].year, last.year)
        for name, years in (("1Y", 1), ("5Y", 5)):
            want, i = last - pd.DateOffset(years=years), got[name]["from"]
            self.assertTrue(df.index[i - 1] < want <= df.index[i])
        self.assertEqual(got["Max"]["from"], 0)
        self.assertAlmostEqual(got["Max"]["change"], df.Close.iloc[-1] / df.Close.iloc[0] - 1)

    def test_the_first_trading_day_of_a_year(self):
        df = made_up.prices(2000, start="2019-01-01")
        df = df[:df.index.searchsorted(pd.Timestamp("2025-01-01")) + 1]
        ytd = stock.ranges(df, 252)[0]
        self.assertEqual(ytd["from"], len(df) - 2)
        self.assertIsNone(ytd["ride"]["swing"])

    def test_less_history_than_the_range(self):
        self.assertEqual([r["from"] for r in stock.ranges(made_up.prices(100, start="2020-02-03"), 252)], [0, 0, 0, 0])


class Lately(unittest.TestCase):
    def test_the_numbers(self):
        df = made_up.prices(600)
        c, v, got = df.Close, df.Volume, stock.lately(df, 252)
        self.assertEqual(got["close"], c.iloc[-1])
        self.assertAlmostEqual(got["month"], c.iloc[-1] / c.iloc[-22] - 1)
        self.assertAlmostEqual(got["average_50"], c.iloc[-50:].mean())
        self.assertAlmostEqual(got["average_200"], c.iloc[-200:].mean())
        self.assertAlmostEqual(got["move_20"], c.pct_change().abs().iloc[-20:].mean())
        self.assertAlmostEqual(got["move_year"], c.pct_change().abs().iloc[-252:].mean())
        self.assertAlmostEqual(got["volume"], v.iloc[-5:].mean() / v.iloc[-65:-5].mean())
        self.assertEqual((got["low"], got["high"]), (c.iloc[-252:].min(), c.iloc[-252:].max()))

    def test_levels_are_real_closes_and_moves_count_dividends(self):
        df = made_up.prices(600)
        real = df.Close * 2
        got = stock.lately(df, 252, real)
        self.assertAlmostEqual(got["average_50"], real.iloc[-50:].mean())
        self.assertEqual((got["low"], got["high"]), (real.iloc[-252:].min(), real.iloc[-252:].max()))
        self.assertAlmostEqual(got["month"], df.Close.iloc[-1] / df.Close.iloc[-22] - 1)

    def test_a_bad_month(self):
        df = made_up.prices(2000)
        months = sorted(df.Close.iloc[i] / df.Close.iloc[i - 21] - 1 for i in range(2000 - 1260, 2000))
        self.assertAlmostEqual(stock.lately(df, 252)["bad_month"], months[len(months) // 10], places=3)

    def test_no_volume_and_every_day_markets(self):
        df = made_up.prices(600, freq="D").assign(Volume=0.0)
        got = stock.lately(df, 365)
        self.assertIsNone(got["volume"])
        self.assertAlmostEqual(got["month"], df.Close.iloc[-1] / df.Close.iloc[-31] - 1)
