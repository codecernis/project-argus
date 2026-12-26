import json
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import pandas as pd

from argus import data, rates
from tests.test_report import Home

NOW = datetime(2026, 12, 26, 12, tzinfo=timezone.utc)


def series(values, start="2026-01-05", freq="B"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq=freq), dtype=float)


class Feed:
    """Pretend Yahoo, which notes what it was asked."""
    def __init__(self, **have):
        self.have, self.asked, self.down = {f"{k}=X": v for k, v in have.items()}, [], False

    def __call__(self, ticker):
        self.asked.append(ticker)
        if self.down or ticker not in self.have:
            raise data.Offline("no network")
        return self.have[ticker]


class Tidy(unittest.TestCase):
    def test_the_singapore_spike_is_left_out(self):
        raw = series([3.1, 3.11, 13.3, 3.12, 3.1, 3.11, 3.1, 3.1, 3.1])
        self.assertEqual(list(rates.tidy(raw)), [3.1, 3.11, 3.12, 3.1, 3.11, 3.1, 3.1, 3.1])

    def test_a_mistake_of_several_days_is_left_out_whole(self):
        raw = series([3.0, 3.9, 3.95, 4.0, 3.02, 3.0, 3.0, 3.0, 3.0])
        self.assertEqual(list(rates.tidy(raw)), [3.0, 3.02, 3.0, 3.0, 3.0, 3.0])

    def test_a_mistake_of_two_sizes_is_left_out_whole(self):
        raw = series([3.0, 12.8, 6.0, 3.01, 3.0, 3.0, 3.0, 3.0])
        self.assertEqual(list(rates.tidy(raw)), [3.0, 3.01, 3.0, 3.0, 3.0, 3.0])

    def test_a_smaller_mistake_goes_only_if_the_next_day_is_back(self):
        self.assertEqual(list(rates.tidy(series([0.736, 0.669, 0.735, 0.74]))), [0.736, 0.735, 0.74])     # euros, 8 October 2008
        self.assertEqual(list(rates.tidy(series([6.43, 5.86, 6.47, 6.46]))), [6.43, 6.47, 6.46])          # yuan, 18 July 2011
        real = [1.0, 0.93, 0.95, 0.99, 1.0]
        self.assertEqual(list(rates.tidy(series(real))), real)
        self.assertEqual(list(rates.tidy(series([1.0, 1.0, 0.93]))), [1.0, 1.0])       # can't be told yet

    def test_a_real_devaluation_is_kept(self):
        raw = series([2.5, 2.5, 3.8, 3.85, 3.8, 3.9, 3.8, 3.82, 3.8])
        self.assertEqual(list(rates.tidy(raw)), list(raw))

    def test_a_spike_on_the_newest_day_waits(self):
        self.assertEqual(list(rates.tidy(series([3.0, 3.01, 3.02, 9.0]))), [3.0, 3.01, 3.02])
        self.assertEqual(list(rates.tidy(series([3.0, 9.0, 9.1, 9.0, 9.1, 9.0]))), [3.0])
        self.assertEqual(list(rates.tidy(series([3.0, 9.0, 9.1, 9.0, 9.1, 9.0, 9.1]))), [3.0, 9.0, 9.1, 9.0, 9.1, 9.0, 9.1])

    def test_pence_and_us_cents(self):
        self.assertEqual([rates.whole(c) for c in ("GBp", "USX", "ZAc", "ILA", "MYR")],
                         [("GBP", 100), ("USD", 100), ("ZAR", 100), ("ILS", 100), ("MYR", 1)])


class Saved(Home):
    def setUp(self):
        super().setUp()
        self.now = NOW
        days = dict(start="2026-12-01")
        self.feed = Feed(MYR=series([4.0, 4.1, 4.2], **days), SGD=series([1.25, 1.25, 1.2], **days))
        self.rates = rates.Rates(self.feed, lambda: self.now)

    def get(self, code="MYR"):
        return self.rates.per_dollar(code, self.now)

    def test_saved_and_asked_again_only_after_12_hours(self):
        self.assertEqual(list(self.get()), [4.0, 4.1, 4.2])
        saved = json.loads((self.home / "rates/MYR.json").read_text())
        self.assertEqual((set(saved), saved["dates"][0], saved["close"]), ({"checked", "dates", "close"}, "2026-12-01", [4.0, 4.1, 4.2]))
        self.get()
        self.now += timedelta(hours=11)
        rates.Rates(self.feed, lambda: self.now).per_dollar("MYR", self.now)
        self.assertEqual(self.feed.asked, ["MYR=X"])
        self.now += timedelta(hours=2)
        self.get()
        self.assertEqual(self.feed.asked, ["MYR=X"] * 2)
        self.assertEqual([p.name for p in self.home.iterdir()], ["rates"])

    def test_today_is_not_finished(self):
        self.now = datetime(2026, 12, 2, 23, 30, tzinfo=timezone.utc)
        self.assertEqual(list(self.get()), [4.0])

    def test_no_network_uses_the_saved_ones_and_waits_5_minutes(self):
        self.get()
        self.feed.down = True
        self.now += timedelta(days=1)
        self.assertEqual(list(self.get()), [4.0, 4.1, 4.2])
        self.assertTrue(self.rates.unreached("MYR"))
        self.now += timedelta(minutes=4)
        self.get()
        self.assertEqual(len(self.feed.asked), 2)
        self.now += timedelta(minutes=2)
        self.feed.down = False
        self.get()
        self.assertEqual((len(self.feed.asked), self.rates.unreached("MYR")), (3, False))

    def test_no_network_and_none_saved(self):
        self.feed.down = True
        self.assertTrue(self.get().empty)
        self.assertFalse((self.home / "rates").exists())

    def test_a_download_that_hangs_is_given_up_on(self):
        slow = rates.Rates(lambda ticker: time.sleep(5), lambda: self.now, limit=0.05)
        started = time.monotonic()
        self.assertTrue(slow.per_dollar("MYR", self.now).empty)
        self.assertLess(time.monotonic() - started, 1)

    def test_a_damaged_file_is_fetched_again(self):
        (self.home / "rates").mkdir()
        (self.home / "rates/MYR.json").write_text("{")
        self.assertEqual(len(self.get()), 3)

    def test_a_short_answer_loses_no_history(self):
        self.get()
        self.feed.have["MYR=X"] = series([4.3], start="2026-12-04")
        self.now += timedelta(days=1)
        self.assertEqual(list(self.get()), [4.0, 4.1, 4.2, 4.3])

    def test_between_goes_through_dollars(self):
        self.assertEqual(list(self.rates.between("SGD", "MYR").round(4)), [3.2, 3.28, 3.5])
        self.assertEqual(list(self.rates.between("USD", "MYR")), [4.0, 4.1, 4.2])
        self.assertEqual(list(self.rates.between("MYR", "USD").round(4)), [0.25, 0.2439, 0.2381])

    def test_each_leg_is_carried_7_days_at_most(self):
        self.feed.have["SGD=X"] = series([1.25], start="2026-12-01")
        self.feed.have["MYR=X"] = series([4.0] * 4, start="2026-12-01", freq="4D")
        self.assertEqual([str(d.date()) for d in self.rates.between("SGD", "MYR").index], ["2026-12-01", "2026-12-05"])


class Yahoo(unittest.TestCase):
    def test_dates_are_londons_and_faults_are_offline(self):
        index = pd.DatetimeIndex(["2026-06-01", "2026-06-02"]).tz_localize("Europe/London")
        fake = mock.Mock()
        fake.Ticker.return_value.history.return_value = pd.DataFrame({"Close": [4.0, 4.1]}, index=index)
        with mock.patch.object(data, "quiet_yahoo", return_value=fake):
            got = rates.yahoo("MYR=X")
            self.assertEqual([str(d) for d in got.index], ["2026-06-01 00:00:00", "2026-06-02 00:00:00"])
            fake.Ticker.side_effect = RuntimeError("boom")
            with self.assertRaises(data.Offline):
                rates.yahoo("MYR=X")


if __name__ == "__main__":
    unittest.main()
