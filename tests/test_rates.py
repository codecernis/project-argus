import os
import sqlite3
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import numpy as np
import pandas as pd

from argus import data, rates, store
from argus.files import home, truth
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
        saved = store.closes("MYR=X")
        self.assertEqual((store.latest("MYR=X", "closes").at, str(saved.index[0].date()), list(saved)), (NOW, "2026-12-01", [4.0, 4.1, 4.2]))
        self.get()
        self.now += timedelta(hours=11)
        rates.Rates(self.feed, lambda: self.now).per_dollar("MYR", self.now)
        self.assertEqual(self.feed.asked, ["MYR=X"])
        self.now += timedelta(hours=2)
        self.get()
        self.assertEqual(self.feed.asked, ["MYR=X"] * 2)
        self.assertEqual(sorted(p.name for p in self.home.iterdir()), ["argus.db", "argus.db.lock"])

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
        with self.assertRaisesRegex(data.NoData, r"is damaged\. "):
            self.get()

    def test_a_save_that_fails_is_said(self):
        with mock.patch.object(store, "save_closes", side_effect=store.Damaged("Another fault.")):
            with self.assertRaisesRegex(data.NoData, "Another fault."):
                self.get()

    def test_a_full_disk_uses_the_saved_ones_and_waits_5_minutes(self):
        full = mock.patch.object(store, "save_closes", side_effect=store.Damaged(store.FULL))
        with full:
            self.assertTrue(self.get().empty)
        self.assertEqual(self.rates.why("MYR"), "The disk is full")
        self.now += timedelta(minutes=6)
        self.get()
        self.assertFalse(self.rates.unreached("MYR"))
        self.now += timedelta(days=1)
        with full:
            for _ in range(2):
                self.assertEqual(list(self.get()), [4.0, 4.1, 4.2])
        self.assertEqual((len(self.feed.asked), self.rates.unreached("MYR"), self.rates.why("MYR")), (3, True, "The disk is full"))
        self.feed.down = True
        self.now += timedelta(minutes=6)
        self.get()
        self.assertEqual(self.rates.why("MYR"), "Couldn't reach Yahoo")
        with mock.patch.object(rates, "load", side_effect=data.NoData(store.FULL)):       # nothing can be moved in from before the store
            self.assertTrue(rates.Rates(self.feed, lambda: self.now).per_dollar("MYR", self.now).empty)

    def test_a_short_answer_loses_no_history(self):
        self.get()
        self.feed.have["MYR=X"] = series([4.3], start="2026-12-04")
        self.now += timedelta(days=1)
        self.assertEqual(list(self.get()), [4.0, 4.1, 4.2, 4.3])
        self.assertEqual(len(store.closes("MYR=X")), 4)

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
        self.assertEqual((len(store.closes("MYR=X")), data.load("MYR=X")), (1400, None))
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

    def converted(self, sent):
        """A compare, which Yahoo answers with these days."""
        self.whole = sent
        return self.fresh().per_dollar("MYR", self.now)

    def test_a_short_answer_leaves_no_hole_in_the_history(self):
        days = self.whole
        for missing in (5, 30):         # under 15 days, and over
            short = days.iloc[1300 + missing:1303 + missing]
            with self.subTest(missing), mock.patch.dict(os.environ, ARGUS_STORE=str(home() / f"{missing}.db")):
                self.whole, self.now = days.iloc[:1300], test_data.NOW
                first = self.prices()
                self.now += timedelta(days=1)
                got = self.converted(short)
                self.assertEqual(list(got.index), list(days.index[:1300]) + list(short.index))
                self.assertEqual(list(self.fresh().per_dollar("MYR", self.now).index), list(got.index))      # held, not only in hand
                self.now += timedelta(hours=1)
                offline = self.prices(data.saved_only)
                pd.testing.assert_frame_equal(offline.frame, first.frame)
                self.assertEqual((offline.version, data.at("MYR=X").version), (first.version, first.version))
                self.whole, self.calls = days, 0
                self.assertEqual((len(self.prices().frame), self.calls), (1400, 1))

    def test_a_short_answer_can_change_a_rate(self):
        first = self.prices()
        self.now += timedelta(days=1)
        changed = self.whole.iloc[700:703].copy()
        changed[data.PRICES] *= 1.01
        self.assertEqual(list(self.converted(changed).iloc[700:703]), list(changed.Close))
        pd.testing.assert_frame_equal(self.prices(data.saved_only).frame, first.frame)

    def test_a_short_answer_with_nothing_new_is_still_an_answer(self):
        first = self.prices()
        self.now += timedelta(days=1)
        self.converted(self.whole.iloc[700:703])
        self.fresh().per_dollar("MYR", self.now)
        self.assertEqual(self.calls, 2)
        pd.testing.assert_frame_equal(self.prices(data.saved_only).frame, first.frame)

    def test_a_day_dropped_for_good_is_accepted_as_soon_with_compares(self):
        days, taken = self.whole, []
        for compares in (False, True):
            with mock.patch.dict(os.environ, ARGUS_STORE=str(home() / f"{compares}.db")):
                self.whole, self.now = days.iloc[:1300], test_data.NOW
                self.prices()
                for n in range(1301, 1330):
                    self.now += timedelta(days=1)
                    sent = days.iloc[:n].drop(days.index[700])
                    if compares:
                        self.assertEqual(len(self.converted(sent)), n)        # rates keep the day
                    self.whole = sent
                    if days.index[700] not in self.prices().frame.index:
                        break
                taken.append(n)
        self.assertEqual(taken[0], taken[1])
        self.assertLess(n, 1329)

    def test_a_full_answer_to_a_compare_is_the_new_history(self):
        days = self.whole
        self.whole = days.iloc[:1390]
        self.prices()
        self.now += timedelta(days=1)
        self.converted(days)
        self.now += timedelta(hours=11)
        got = self.prices()
        self.assertEqual((len(got.frame), got.version, self.calls), (1400, store.latest("MYR=X").id, 2))

    def test_a_test_that_saves_during_a_compare_is_kept(self):
        days = self.whole
        self.whole = days.iloc[:1300]
        self.prices()
        self.now += timedelta(days=1)

        def download(ticker):
            store.save_prices("MYR=X", days, test_data.facts("CURRENCY", "Europe/London"), self.now)
            return self.whole.copy(), test_data.facts("CURRENCY", "Europe/London")
        self.fresh(download).per_dollar("MYR", self.now)
        self.assertEqual(len(self.prices(data.saved_only).frame), 1400)
        self.assertEqual(len(store.prices("MYR=X")), 1400)

    def test_nor_is_one_undone_just_before_the_save(self):
        days, real = self.whole, store.save_prices
        self.whole = days.iloc[:1300]
        self.prices()
        self.now += timedelta(days=1)

        def save(*args, **how):
            if len(store.prices("MYR=X")) == 1300:
                real("MYR=X", days, test_data.facts("CURRENCY", "Europe/London"), self.now)
            return real(*args, **how)
        with mock.patch.object(store, "save_prices", save):
            self.converted(days.iloc[:1390])
        self.assertEqual(len(store.prices("MYR=X")), 1400)
        self.assertEqual(len(self.prices(data.saved_only).frame), 1400)

    def test_a_first_answer_that_is_short_is_not_a_history(self):
        days = self.whole
        got = self.converted(days.iloc[-3:])
        self.assertEqual((list(got), data.load("MYR=X")), (list(days.Close.iloc[-3:]), None))
        self.offline()
        self.whole, self.now = days, self.now + timedelta(hours=1)
        self.assertEqual((len(self.prices().frame), self.calls), (1400, 2))

    def test_a_history_is_never_mixed_with_closes_held_first(self):
        days, gone = self.whole, self.whole.index[700]
        self.fresh(self.closes).per_dollar("MYR", self.now)
        self.now += timedelta(days=1)
        self.assertIn(gone, self.converted(days.drop(gone)).index)        # rates keep the day
        pd.testing.assert_frame_equal(data.load("MYR=X")[0], days.drop(gone), check_freq=False)
        self.now += timedelta(days=1)
        self.assertNotIn("fewer days", " ".join(self.prices().notes))

    def test_a_test_that_keeps_the_old_history_brings_no_old_rate_back(self):
        right, day = self.whole, self.whole.index[-1]
        self.whole = right.copy()
        self.whole.loc[day, data.PRICES] *= 1.03
        first = self.prices()
        self.now += timedelta(days=1)
        self.whole = right.drop(right.index[700])       # a day short, with the last one corrected
        self.assertEqual(self.fresh().per_dollar("MYR", self.now)[day], right.Close[day])
        self.now += timedelta(hours=1)
        got = self.prices()
        self.assertIn("fewer days", " ".join(got.notes))
        pd.testing.assert_frame_equal(got.frame, first.frame)
        self.assertEqual((self.fresh().per_dollar("MYR", self.now)[day], self.calls), (right.Close[day], 3))

    def test_a_short_answer_to_a_test_gives_rates_their_newest_closes(self):
        days = self.whole
        for name, sent in {"short": days.iloc[1300:1390], "newest day a bare close": days.iloc[:1390].copy()}.items():
            with self.subTest(name), mock.patch.dict(os.environ, ARGUS_STORE=str(home() / f"{len(sent)}.db")):
                self.whole, self.now, self.calls = days.iloc[:1380], test_data.NOW, 0
                first = self.prices()
                self.now += timedelta(days=1)
                if len(sent) == 1390:
                    sent.loc[sent.index[-1], ["Open", "High", "Low"]] = np.nan
                self.whole = sent
                got = self.prices()
                self.assertEqual(list(self.fresh().per_dollar("MYR", self.now)), list(rates.tidy(days.Close.iloc[:1390])))
                self.assertEqual(self.calls, 2)
                if len(sent) < 1390:
                    pd.testing.assert_frame_equal(got.frame, first.frame)
                pd.testing.assert_frame_equal(self.prices(data.saved_only).frame, got.frame)

    def test_only_currencies_keep_closes_from_a_test(self):
        for feed in (test_data.made(1390), test_data.made().iloc[1300:]):
            data.get("SPY", lambda ticker: (feed, test_data.facts()), self.now)
            self.now += timedelta(days=1)
        self.assertIsNone(store.latest("SPY", "closes"))

    def test_a_refused_test_keeps_no_closes(self):
        self.whole = self.whole.iloc[-3:]
        with self.assertRaisesRegex(data.NoData, "needs 5 years"):
            self.prices()
        self.assertFalse(truth().exists())

    def test_newer_closes_held_do_not_spoil_a_test(self):
        self.prices()
        self.now += timedelta(days=1)
        store.save_closes("MYR=X", self.whole.Close * 1.01, test_data.facts("CURRENCY", "Europe/London"), self.now + timedelta(minutes=1))
        self.whole = self.whole.drop(self.whole.index[700])
        self.assertIn("fewer days", " ".join(self.prices().notes))
        self.assertEqual(store.closes("MYR=X").iloc[-1], self.whole.Close.iloc[-1] * 1.01)

    def test_a_rate_that_changes_and_changes_back(self):
        self.prices()
        right, day = self.whole.iloc[-3:], self.whole.index[-2]
        wrong = right.copy()
        wrong.loc[day, data.PRICES] *= 1.03
        for sent in (wrong, right):         # the second is what the history has, but not the newest close
            self.now += timedelta(days=1)
            self.assertEqual(self.converted(sent)[day], sent.Close[day])

    def test_a_full_download_wins_over_a_newer_close(self):
        self.prices()
        wrong, day = self.whole.iloc[-3:].copy(), self.whole.index[-2]
        wrong.loc[day, data.PRICES] *= 1.03
        days = self.whole
        for use in (lambda: self.converted(days), self.prices):
            self.now += timedelta(days=1)
            self.assertEqual(self.converted(wrong)[day], wrong.Close[day])
            self.whole, self.now = days, self.now + timedelta(days=1)
            use()
            self.assertEqual(self.fresh().per_dollar("MYR", self.now)[day], days.Close[day])

    def test_any_order_of_compares_and_tests(self):
        """Made-up weeks of good and bad answers, against what Yahoo sent."""
        for seed in (0, 2, 5, 6, 8, 11, 25, 34):        # each fails when a fault known before is put back
            with self.subTest(seed), mock.patch.dict(os.environ, ARGUS_STORE=str(home() / f"{seed}.db")):
                self.weeks(np.random.default_rng(seed))

    def weeks(self, r):
        truth, facts = test_data.made(1400).assign(Volume=0.0), test_data.facts("CURRENCY", "Europe/London")
        last, now, sent, whole, versions = 1290, test_data.NOW, {}, [], {}
        for _ in range(10):
            last, now = last + int(r.integers(0, 9)), now + timedelta(hours=int(r.choice([1, 13, 30], p=[0.2, 0.4, 0.4])))
            answer, shape = truth.iloc[:last].copy(), r.choice(["full", "short", "missing", "closes"], p=[0.4, 0.3, 0.2, 0.1])
            if r.random() < 0.5:
                day = answer.index[-int(r.integers(1, 8))]
                answer.loc[day, data.PRICES] *= 1.01
                if r.random() < 0.5:            # a correction that stays, or a mistake
                    truth.loc[day] = answer.loc[day]
            if shape == "short":
                answer = answer.iloc[-int(r.integers(1, 12)):]
            elif shape == "missing":
                answer = answer.drop(answer.index[int(r.integers(600, 900))])
            elif shape == "closes":
                answer[["Open", "High", "Low"]] = np.nan
            asked = []

            def download(ticker):
                asked.append(ticker)
                return answer.copy(), facts
            if r.random() < 0.5:
                got, kept = rates.Rates(download, lambda: now).per_dollar("MYR", now), True
                self.assertEqual(got.to_dict(), rates.tidy(pd.Series(sent | (answer.Close.to_dict() if asked else {})).sort_index()).to_dict())
            else:
                try:
                    data.get("MYR=X", download, now)
                    kept = True
                except data.NoData:
                    kept = False
            if asked:
                whole.append(answer)
                sent |= answer.Close.to_dict() if kept else {}
            self.assertEqual(store.closes("MYR=X").to_dict(), sent)
            saved = data.load("MYR=X")
            if saved:
                self.assertTrue(any(saved[0].equals(frame) for frame in whole))
                self.assertGreater(len(saved[0]), 1260)
                versions.setdefault(saved[1]["version"], saved[0])
        for version, frame in versions.items():
            pd.testing.assert_frame_equal(store.prices("MYR=X", version), frame, check_exact=True)


if __name__ == "__main__":
    unittest.main()
