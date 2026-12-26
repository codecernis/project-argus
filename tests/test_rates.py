import json
import sqlite3
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import numpy as np
import pandas as pd

from argus import data, rates, store
from tests import test_data
from tests.test_report import Home

NOW = datetime(2026, 12, 26, 12, tzinfo=timezone.utc)


def series(values, start="2026-01-05", freq="B"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq=freq), dtype=float)


def closes(series):
    """A download with nothing but closes in it."""
    return pd.DataFrame({"Close": series}).reindex(columns=data.COLUMNS), {"name": "USD/MYR", "kind": "CURRENCY", "currency": "MYR", "timezone": "Europe/London"}


class Feed:
    """Pretend Yahoo, which notes what it was asked."""
    def __init__(self, **have):
        self.have, self.asked, self.down = {f"{k}=X": v for k, v in have.items()}, [], False

    def __call__(self, ticker):
        self.asked.append(ticker)
        if self.down or ticker not in self.have:
            raise data.Offline("no network")
        return closes(self.have[ticker])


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
        saved = store.prices("MYR=X").Close
        self.assertEqual((store.latest("MYR=X").at, str(saved.index[0].date()), list(saved)), (NOW, "2026-12-01", [4.0, 4.1, 4.2]))
        self.get()
        self.now += timedelta(hours=11)
        rates.Rates(self.feed, lambda: self.now).per_dollar("MYR", self.now)
        self.assertEqual(self.feed.asked, ["MYR=X"])
        self.now += timedelta(hours=2)
        self.get()
        self.assertEqual(self.feed.asked, ["MYR=X"] * 2)
        self.assertEqual([p.name for p in self.home.iterdir()], ["argus.db"])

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
        self.assertEqual(list(self.home.iterdir()), [])

    def test_a_download_that_hangs_is_given_up_on(self):
        slow = rates.Rates(lambda ticker: time.sleep(5), lambda: self.now, limit=0.05)
        started = time.monotonic()
        self.assertTrue(slow.per_dollar("MYR", self.now).empty)
        self.assertLess(time.monotonic() - started, 1)

    def test_a_damaged_store_is_said(self):
        (self.home / "argus.db").write_bytes(b"not a database" * 100)
        with self.assertRaisesRegex(data.NoData, "is damaged, so put a backup back"):
            self.get()

    def test_a_save_that_fails_is_said(self):
        with mock.patch.object(store, "save_prices", side_effect=store.Damaged("The disk is full, so nothing was saved.")):
            with self.assertRaisesRegex(data.NoData, "The disk is full, so nothing was saved."):
                self.get()

    def test_a_short_answer_loses_no_history(self):
        self.get()
        self.feed.have["MYR=X"] = series([4.3], start="2026-12-04")
        self.now += timedelta(days=1)
        self.assertEqual(list(self.get()), [4.0, 4.1, 4.2, 4.3])
        self.assertEqual(len(store.prices("MYR=X")), 4)

    def test_days_dropped_from_the_prices_still_have_a_rate(self):
        self.get()
        frame, facts = closes(series([4.0, 4.2], start="2026-12-01", freq="2D"))
        store.save_prices("MYR=X", frame, facts, NOW)
        self.assertEqual(list(rates.Rates(self.feed, lambda: self.now).per_dollar("MYR", NOW)), [4.0, 4.1, 4.2])

    def test_days_without_a_usable_close_have_no_rate(self):
        frame, facts = closes(series([4.0, 0, np.nan, 4.1], start="2026-12-01"))
        store.save_prices("MYR=X", frame.assign(Open=4.0), facts, NOW)
        self.assertEqual(list(self.get()), [4.0, 4.1])

    def held_instead(self, *seen):
        """The rates held are used, and asked for once."""
        for _ in range(3):
            self.assertEqual(list(self.get()), list(seen))
        self.assertEqual(self.feed.asked, ["MYR=X"])

    def test_a_newer_download_already_saved_is_used(self):
        store.save_prices("MYR=X", *closes(series([5.0, 5.1], start="2026-12-01")), NOW + timedelta(minutes=1))
        self.held_instead(5.0, 5.1)

    def test_a_copy_answers_from_what_it_holds(self):
        store.save_prices("MYR=X", *closes(series([5.0, 5.1], start="2026-12-01")), NOW - timedelta(days=1))
        con = sqlite3.connect(self.home / "argus.db", autocommit=True)
        con.execute("insert into about values('copied_at', ?)", (NOW.isoformat(),))
        con.close()
        self.held_instead(5.0, 5.1)

    def test_between_goes_through_dollars(self):
        self.assertEqual(list(self.rates.between("SGD", "MYR").round(4)), [3.2, 3.28, 3.5])
        self.assertEqual(list(self.rates.between("USD", "MYR")), [4.0, 4.1, 4.2])
        self.assertEqual(list(self.rates.between("MYR", "USD").round(4)), [0.25, 0.2439, 0.2381])

    def test_each_leg_is_carried_7_days_at_most(self):
        self.feed.have["SGD=X"] = series([1.25], start="2026-12-01")
        self.feed.have["MYR=X"] = series([4.0] * 4, start="2026-12-01", freq="4D")
        self.assertEqual([str(d.date()) for d in self.rates.between("SGD", "MYR").index], ["2026-12-01", "2026-12-05"])


class Tested(test_data.Home):
    """A currency that's also tested as a ticker."""
    def setUp(self):
        super().setUp()
        self.now, self.rates = test_data.NOW, self.fresh()
        self.whole = test_data.made().assign(Volume=0.0)

    def download(self, ticker):
        self.calls += 1
        return self.whole.copy(), test_data.facts("CURRENCY", "Europe/London")

    def fresh(self, download=None):
        return rates.Rates(download or self.download, lambda: self.now)

    def closes(self, ticker):
        return closes(self.whole.Close)

    def prices(self, download=None):
        return data.get("MYR=X", download or self.download, self.now)

    def offline(self):
        with self.assertRaisesRegex(data.NoData, "Couldn't reach Yahoo for MYR=X"):
            self.prices(data.saved_only)

    def test_a_currency_tested_and_converted_is_stored_once(self):
        self.prices()
        self.assertEqual(list(self.rates.per_dollar("MYR", self.now)), list(rates.tidy(self.whole.Close)))
        self.assertEqual((self.calls, len(store.ask("select id from fetch"))), (1, 1))

    def test_and_so_is_one_converted_then_tested(self):
        self.rates.per_dollar("MYR", self.now)
        self.assertEqual((len(self.prices().frame), self.calls), (1400, 1))

    def test_an_open_app_sees_what_was_tested_since(self):
        self.rates.per_dollar("MYR", self.now)
        self.now += timedelta(days=1)
        self.prices()
        self.rates.per_dollar("MYR", self.now)
        self.assertEqual(self.calls, 2)

    def test_closes_alone_do_not_count_as_a_history(self):
        self.fresh(self.closes).per_dollar("MYR", self.now)
        self.assertEqual(len(store.prices("MYR=X")), 1400)
        self.offline()
        with self.assertRaisesRegex(data.NoData, "Test it again"):
            data.at("MYR=X")
        self.assertEqual((len(self.prices().frame), self.calls), (1400, 1))

    def test_nor_do_closes_with_a_short_answer_on_top(self):
        self.fresh(self.closes).per_dollar("MYR", self.now)
        self.whole, self.now = self.whole.iloc[-3:], self.now + timedelta(days=1)
        self.fresh().per_dollar("MYR", self.now)
        self.offline()

    def test_closes_on_top_leave_the_history_before_them(self):
        first = self.prices()
        self.now += timedelta(days=1)
        for some in (3, 1400):
            self.fresh(lambda ticker: closes(self.whole.Close.iloc[-some:])).per_dollar("MYR", self.now)
            self.now += timedelta(hours=13)
            got = self.prices(data.saved_only)
            pd.testing.assert_frame_equal(got.frame, first.frame)
            self.assertEqual((got.version, data.at("MYR=X").version), (first.version, first.version))
            self.assertIn("Couldn't reach Yahoo, so this uses the prices saved on 1 January 2030.", got.notes)
        self.assertEqual((len(self.prices().frame), self.calls), (1400, 2))


class OldFiles(Home):
    """What Argus kept before the store, still read when it's moved over."""
    def write(self, text):
        (self.home / "rates").mkdir(exist_ok=True)
        (self.home / "rates/MYR.json").write_text(text)
        return rates._old_files("MYR")

    def test_they_read_as_they_did(self):
        checked, tidied, raw = self.write(json.dumps({"checked": NOW.isoformat(), "dates": ["2026-12-01", "2026-12-02", "2026-12-03"], "close": [4.0, 13.0, 4.1]}))
        self.assertEqual((checked, list(tidied), list(raw), str(raw.index[0].date())), (NOW, [4.0, 4.1], [4.0, 13.0, 4.1], "2026-12-01"))

    def test_a_damaged_one_counts_as_none(self):
        for text in ("{", "[]", '{"checked": 3}'):
            with self.subTest(text):
                checked, tidied, raw = self.write(text)
                self.assertEqual((checked, len(tidied), len(raw)), (None, 0, 0))


if __name__ == "__main__":
    unittest.main()
