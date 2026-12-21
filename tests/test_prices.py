import unittest
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from argus import prices
from argus.assets import ASSETS
from tests.helpers import Home, raw

NY = ZoneInfo("America/New_York")
SPY, BTC = ASSETS["SPY"], ASSETS["BTC-USD"]
NOW = datetime(2030, 1, 1, tzinfo=timezone.utc)


class Closed(unittest.TestCase):
    def test_today_is_dropped_until_new_york_closes(self):
        df = raw(3, "2026-12-17")                                  # Thu, Fri, Mon 21st
        during = prices.closed(df, SPY, datetime(2026, 12, 21, 15, 0, tzinfo=NY))
        after = prices.closed(df, SPY, datetime(2026, 12, 21, 18, 0, tzinfo=NY))
        self.assertEqual(str(during.index[-1].date()), "2026-12-18")
        self.assertEqual(str(after.index[-1].date()), "2026-12-21")

    def test_bitcoin_drops_the_current_utc_day(self):
        df = raw(3, "2026-12-19", "D")
        got = prices.closed(df, BTC, datetime(2026, 12, 21, 23, 59, tzinfo=timezone.utc))
        self.assertEqual(str(got.index[-1].date()), "2026-12-20")


class Problems(unittest.TestCase):
    def setUp(self):
        self.old = raw(300)
        self.new = self.old.copy()

    def refused(self, word):
        got = prices.problems(self.new, self.old)
        self.assertEqual(len(got), 1, got)
        self.assertIn(word, got[0])

    def test_clean_prices_pass(self):
        self.assertEqual(prices.problems(self.new, self.old), [])
        self.assertEqual(prices.problems(self.new, None), [])

    def test_duplicate_day(self):
        self.new = pd.concat([self.new, self.new.iloc[[-1]]])
        self.refused("twice")

    def test_missing_price(self):
        self.new.iloc[50, self.new.columns.get_loc("Open")] = float("nan")
        self.refused("missing")

    def test_zero_price(self):
        self.new.iloc[50, self.new.columns.get_loc("Low")] = 0.0
        self.refused("zero")

    def test_high_below_close(self):
        self.new.iloc[50, self.new.columns.get_loc("High")] = self.new.Close.iloc[50] * 0.9
        self.refused("high or low")

    def test_low_above_open(self):
        self.new.iloc[50, self.new.columns.get_loc("Low")] = self.new.Open.iloc[50] * 1.1
        self.refused("high or low")

    def test_fewer_days(self):
        self.new = self.new.iloc[1:]
        self.refused("fewer days")

    def test_long_gap(self):
        self.old = None
        self.new = self.new.drop(self.new.index[100:106])
        self.refused("gap")

    def test_nothing_came_back(self):
        self.new = self.new.iloc[:0]
        self.refused("no prices")

    def change(self, days):
        cols = ["Open", "High", "Low", "Close"]
        self.new.loc[self.new.index[10:10 + days], cols] *= 1.01

    def test_six_old_closes_changed(self):
        self.change(6)
        self.refused("changed")

    def test_five_old_closes_changed_is_a_correction(self):
        self.change(5)
        self.assertEqual(prices.problems(self.new, self.old), [])

    def test_a_new_split_explains_changed_closes(self):
        self.new.iloc[:-1, :4] /= 2        # the split day already trades at the new price
        self.new.iloc[-1, self.new.columns.get_loc("Splits")] = 2.0
        self.assertEqual(prices.problems(self.new, self.old), [])


class Adjust(unittest.TestCase):
    def test_dividend_lowers_earlier_prices(self):
        df = raw(4)
        df["Close"] = 100.0
        df.iloc[2, df.columns.get_loc("Dividends")] = 1.0
        self.assertEqual(prices.adjust(df).Close.round(10).tolist(), [99.0, 99.0, 100.0, 100.0])


class Refresh(Home):
    def setUp(self):
        super().setUp()
        self.feed = {t: raw(400, freq="D" if a.always_open else "B", seed=i) for i, (t, a) in enumerate(ASSETS.items())}

    def refresh(self, **kw):
        def download(ticker):
            got = self.feed[ticker]
            if isinstance(got, Exception):
                raise got
            return got
        return prices.refresh(download, NOW, **kw)

    def test_first_refresh_saves_every_asset(self):
        report = self.refresh()
        self.assertTrue(report.changed)
        self.assertEqual(report.problems, {})
        saved = prices.latest()
        pd.testing.assert_frame_equal(saved.load("SPY"), self.feed["SPY"], check_freq=False)
        self.assertEqual(set(saved.through), set(ASSETS))

    def test_no_prices_yet(self):
        self.assertIsNone(prices.latest())

    def test_same_prices_make_no_new_set(self):
        self.refresh()
        first = prices.latest().fingerprint
        self.assertFalse(self.refresh().changed)
        self.assertEqual(prices.latest().fingerprint, first)
        self.assertEqual(len(prices.sets()), 1)

    def test_bad_asset_keeps_its_last_good_copy_and_the_rest_update(self):
        self.refresh()
        good = self.feed["GLD"]
        self.feed["GLD"] = good.iloc[5:]
        self.feed["SPY"] = raw(401, seed=0)
        self.feed["SPY"].iloc[:400] = raw(400, seed=0).to_numpy()
        report = self.refresh()
        self.assertEqual(list(report.problems), ["GLD"])
        saved = prices.latest()
        self.assertEqual(len(saved.load("GLD")), 400)
        self.assertEqual(len(saved.load("SPY")), 401)
        self.assertIn("fewer days", saved.problems["GLD"])

    def test_accept_takes_a_refused_asset(self):
        self.refresh()
        self.feed["GLD"] = self.feed["GLD"].iloc[5:]
        self.assertEqual(self.refresh(accept=["GLD"]).problems, {})
        self.assertEqual(len(prices.latest().load("GLD")), 395)

    def test_accept_never_takes_broken_rows(self):
        self.refresh()
        self.feed["GLD"] = self.feed["GLD"].copy()
        self.feed["GLD"].iloc[3, 0] = 0.0
        self.assertIn("GLD", self.refresh(accept=["GLD"]).problems)

    def test_no_network_keeps_everything(self):
        self.refresh()
        before = prices.latest().fingerprint
        self.feed = {t: OSError("no network") for t in ASSETS}
        report = self.refresh()
        self.assertEqual(len(report.problems), 11)
        self.assertFalse(report.changed)
        self.assertEqual(prices.latest().fingerprint, before)
        self.assertEqual(set(report.problems.values()), {prices.OFFLINE})
        self.assertEqual(prices.latest().problems["SPY"], prices.OFFLINE)

    def test_first_refresh_with_one_asset_failing(self):
        self.feed["USO"] = OSError("gone")
        self.refresh()
        self.assertNotIn("USO", prices.latest().through)
        self.assertIn("SPY", prices.latest().through)

    def test_first_refresh_with_no_network_saves_nothing(self):
        self.feed = {t: OSError("no network") for t in ASSETS}
        self.assertEqual(len(self.refresh().problems), 11)
        self.assertIsNone(prices.latest())

    def test_only_ten_sets_are_kept(self):
        full = self.feed["SPY"]
        for n in range(12):
            self.feed["SPY"] = full.iloc[:300 + n]
            self.refresh()
        self.assertEqual(len(prices.sets()), 10)
        self.assertEqual(len(prices.latest().load("SPY")), 311)
