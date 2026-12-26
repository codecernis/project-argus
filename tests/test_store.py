import gzip
import multiprocessing
import os
import signal
import sqlite3
import threading
import unittest
from datetime import date, datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from argus import store
from argus.files import home, truth
from tests import test_report
from tests.test_data import LATER, NOW, PRICES, Home, facts, made, put

FIXED = {"source": "terms", "fetch": "ticker", "price": "close", "reply": "form"}
NEW = multiprocessing.get_context("spawn")      # a fresh Python, with this test's own folder


class Dies(sqlite3.Connection):
    """Killed halfway through the prices, with some of them already in the file."""
    def executemany(self, sql, rows):
        rows = list(rows)
        self.execute("pragma cache_size=5")
        super().executemany(sql, rows[:len(rows) // 2])
        os.kill(os.getpid(), signal.SIGKILL)


def die(frame):
    with mock.patch.object(store.sqlite3, "connect", partial(sqlite3.connect, factory=Dies)):
        store.save_prices("SPY", frame, facts(), LATER)


def die_beginning(spill):
    """Killed once the tables are made, before they're kept."""
    def begin(con, real=store.begin):
        if spill:
            con.execute("pragma cache_size=1")
        real(con)
        os.kill(os.getpid(), signal.SIGKILL)
    with mock.patch.object(store, "begin", begin):
        store.save_prices("SPY", made(60), facts(), NOW)


def limited(pragma):
    """Every connection the store makes, held back in one way."""
    class Limited(sqlite3.Connection):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.execute(f"pragma {pragma}")
    return mock.patch.object(store.sqlite3, "connect", partial(sqlite3.connect, factory=Limited))


def save_many(which, start):
    start.wait()
    for turn in range(25):
        store.save_prices(f"T{(which + turn) % 5}", made(60, seed=100 * which + turn), facts(), NOW)


class Store(Home):
    def save(self, frame, at=NOW, **kw):
        return store.save_prices("SPY", frame, facts(), at, **kw)

    def sql(self, text, *values):
        con = sqlite3.connect(truth(), autocommit=True)
        try:
            return con.execute(text, values).fetchall()
        finally:
            con.close()

    def count(self, table):
        return self.sql(f"select count(*) from {table}")[0][0]

    def same(self, got, frame):
        assert_frame_equal(got, frame, check_exact=True, check_freq=False)


class Prices(Store):
    def test_what_goes_in_comes_out(self):
        frame = made()
        put(frame, 700, "Close", np.nan)
        put(frame, 900, "Dividends", 0.1 + 0.2)
        self.save(frame)
        self.same(store.prices("SPY"), frame)

    def test_the_same_again_adds_a_fetch_and_no_prices(self):
        frame = made()
        put(frame, 700, "Close", np.nan)
        first, second = self.save(frame), self.save(frame, LATER)
        self.assertGreater(second, first)
        self.assertEqual((self.count("fetch"), self.count("price")), (2, 1400))

    def test_a_change_and_a_lost_day_add_two_rows(self):
        old = made()
        first = self.save(old)
        new = old.drop(old.index[50])
        put(new, 100, "Close", 123.0)
        self.save(new, LATER)
        self.assertEqual(self.count("price"), 1402)
        self.same(store.prices("SPY"), new)
        self.same(store.prices("SPY", upto=first), old)

    def test_a_lost_day_can_still_be_read(self):
        old = made()
        new = old.drop(old.index[50])
        self.save(old)
        self.save(new, LATER)
        self.same(store.prices("SPY"), new)
        self.same(store.prices("SPY", gone=True), old)

    def test_a_day_that_comes_back(self):
        old = made()
        for frame in (old, old.drop(old.index[50]), old):
            self.save(frame)
            self.same(store.prices("SPY"), frame)
        self.assertEqual(self.count("price"), 1402)

    def test_volumes_dividends_and_splits_are_kept_to_the_digit(self):
        frame = made(60)
        frame["Volume"], frame["Dividends"], frame["Splits"] = 1e9, 0.5, 2.0
        self.save(frame)
        for rows, (column, value) in enumerate({"Volume": 1e9 + 1, "Dividends": 0.5 + 1e-9, "Splits": 2 + 1e-9}.items(), 61):
            put(frame, 10, column, value)
            self.save(frame)
            self.assertEqual(self.count("price"), rows)
            self.same(store.prices("SPY"), frame)

    def test_rounding_noise_is_not_a_change(self):
        frame = made()
        self.save(frame)
        for times, rows in ((1 + 5e-8, 1400), (1 + 1e-6, 2800)):
            moved = frame.copy()
            moved[PRICES] *= times
            self.save(moved, LATER)
            self.assertEqual(self.count("price"), rows)

    def test_a_missing_price_that_is_filled_in_later(self):
        frame = made(60)
        gap = frame.copy()
        put(gap, 59, "Close", np.nan)
        self.save(gap)
        self.save(frame, LATER)
        self.assertEqual(self.count("price"), 61)
        self.same(store.prices("SPY"), frame)

    def test_a_ticker_never_fetched_has_no_prices(self):
        self.save(made(60))
        got = store.prices("QQQ")
        self.same(got, made(60).iloc[:0])


class Closes(Store):
    """Closing prices by themselves, for exchange rates."""
    def close(self, close, at=NOW):
        return store.save_closes("SPY", close, facts(), at)

    def test_a_history_never_sees_them(self):
        old = made(60)
        first = self.save(old)
        found = store.held()
        mine = self.close(made(70).Close * 1.01, LATER)
        self.same(store.prices("SPY"), old)
        self.same(store.prices("SPY", upto=mine), old)
        self.assertEqual((store.latest("SPY").id, store.latest("SPY", "closes").id), (first, mine))
        self.assertEqual((store.held(), store.as_of("SPY", LATER.date())), (found, first))
        self.save(old, LATER, seen=first)           # and they move nothing
        self.assertEqual(self.sql("select count(*) from price where gone")[0][0], 0)

    def test_a_ticker_with_only_closes_has_no_history(self):
        self.close(made(60).Close)
        self.assertTrue(store.prices("SPY").empty)
        self.assertEqual((store.latest("SPY"), store.held(), store.as_of("SPY", LATER.date())), (None, [], None))
        self.save(made(50), seen=None)
        self.same(store.prices("SPY"), made(50))

    def test_the_newest_close_sent_is_read(self):
        old = made(60)
        self.save(old)
        close = old.Close.iloc[-3:] * [1, 1.01, 1]
        self.close(close, LATER)
        self.assertEqual(self.count("price"), 61)
        want = old.Close.copy()
        want.iloc[-2] = close.iloc[-2]
        self.assertEqual(store.closes("SPY").to_dict(), want.to_dict())
        short = old.drop(old.index[[5, 58]])        # days that are gone keep their last close
        self.save(short, LATER)
        self.assertEqual(store.closes("SPY").to_dict(), want.to_dict())
        self.save(old, LATER)           # the same as the history held before, but newer than the close
        self.assertEqual(store.closes("SPY").to_dict(), old.Close.to_dict())
        self.save(old, LATER)
        self.assertEqual(self.count("price"), 65)
        self.assertTrue(store.closes("QQQ").empty)

    def test_a_whole_download_wins_over_a_newer_close(self):
        old = made(60)
        first = self.save(old)
        self.close(old.Close.iloc[-3:] * 1.01, LATER)
        self.save(old, LATER)
        self.assertEqual(store.closes("SPY").to_dict(), old.Close.to_dict())
        self.assertEqual(self.count("price"), 66)
        self.same(store.prices("SPY"), old)
        self.same(store.prices("SPY", upto=first), old)

    def test_a_close_that_is_not_a_price_is_passed_over(self):
        old = made(60)
        self.save(old)
        for bad in (np.nan, 0.0, -1.0):
            new = old.copy()
            put(new, 10, "Close", bad)
            self.save(new, LATER)
            self.assertEqual(store.closes("SPY").to_dict(), old.Close.to_dict())

    def test_older_closes_are_refused(self):
        self.save(made(60), LATER)
        self.close(made(60).Close, LATER)
        with self.assertRaises(store.Late):
            self.close(made(60).Close)

    def test_a_download_that_was_not_kept_leaves_its_note(self):
        old = made(60)
        self.save(old)
        found = self.save(None, LATER, said=["Yahoo hiccuped."])
        self.assertEqual((store.latest("SPY").id, store.latest("SPY").said, self.count("price")), (found, ["Yahoo hiccuped."], 60))
        self.same(store.prices("SPY", upto=found), old)


class Fetches(Store):
    def test_a_fetch_says_what_and_when(self):
        there = NOW.astimezone(timezone(timedelta(hours=8)))
        found = self.save(made(60), there, said=["Yahoo hiccuped."])
        self.assertEqual(store.latest("SPY"), store.Fetch(
            found, "SPY", "prices", NOW, "Made Up Inc", "EQUITY", "USD", "America/New_York", ["Yahoo hiccuped."]))
        self.assertEqual(self.sql("select source, at from fetch"), [("yahoo", "2030-01-01T12:00:00.000000+00:00")])
        self.assertTrue(all(self.sql("select argus, yfinance from fetch")[0]))
        self.assertIsNone(store.latest("SPY", "reply"))

    def test_a_time_without_a_zone_is_refused(self):
        with self.assertRaises(ValueError):
            self.save(made(60), datetime(2030, 1, 1))
        self.assertFalse(truth().exists())

    def test_as_of_a_day(self):
        first = self.save(made(60), NOW)
        second = self.save(made(60), NOW.replace(hour=23, minute=59, second=59, microsecond=999999))
        third = self.save(made(60), LATER.replace(hour=0))
        self.assertLess(first, second)
        store.save_prices("QQQ", made(60), facts(), LATER)         # another ticker's fetches don't count
        self.assertEqual([store.as_of("SPY", date(*day)) for day in ((2029, 12, 31), (2030, 1, 1), (2030, 1, 2), (2031, 1, 1))],
                         [None, second, third, third])

    def test_an_older_download_is_refused(self):
        frame = made(60)
        first = self.save(frame, LATER)
        reply = store.save_reply("SPY", {"a": 1}, LATER)
        for late in (lambda: self.save(frame.iloc[:-1]), lambda: self.save(None),
                     lambda: self.save(frame, LATER - timedelta(microseconds=1)), lambda: store.save_reply("SPY", {}, NOW)):
            with self.assertRaisesRegex(store.Late, "SPY.*2 January 2030"):
                late()
        self.assertEqual((self.count("fetch"), self.count("price")), (2, 60))
        self.assertEqual((store.latest("SPY").id, store.reply("SPY")[0].id), (first, reply))
        self.assertIsNone(store.as_of("SPY", NOW.date()))
        self.same(store.prices("SPY"), frame)
        self.save(frame, LATER)             # the same moment is fine, and so is another ticker's past
        store.save_prices("QQQ", frame, facts(), NOW)

    def test_a_save_that_compared_with_an_older_fetch_is_refused(self):
        frame = made(60)
        first = self.save(frame, seen=None)
        second = self.save(frame, seen=first)
        store.save_prices("QQQ", frame, facts(), NOW)        # another ticker, or a reply, moves nothing
        store.save_reply("SPY", {}, NOW)
        for seen in (None, first):
            with self.subTest(seen), self.assertRaises(store.Moved):
                self.save(frame.iloc[:30], seen=seen)
        self.assertEqual((self.count("fetch"), self.count("price")), (4, 120))
        self.save(frame, seen=second)
        self.save(frame)            # one that compared with nothing needn't say

    def test_replies_and_prices_keep_their_own_time(self):
        self.save(made(60), LATER)
        store.save_reply("SPY", {}, NOW)
        self.assertEqual(store.latest("SPY", "reply").at, NOW)

    def test_a_damaged_reply_is_said(self):
        store.save_reply("SPY", {"info": {"name": "Made Up Inc"}}, NOW)
        body = self.sql("select body from reply")[0][0]
        self.sql("drop trigger reply_no_update")
        for bad in (b"", b"rubbish", body[:-12], body[:12] + b"\xff\xff" + body[14:], gzip.compress(b"{"), gzip.compress(b"\xff")):
            self.sql("update reply set body = ?", bad)
            with self.subTest(bad), self.assertRaisesRegex(store.Damaged, "SPY.*damaged.*argus backup --restore"):
                store.reply("SPY")

    def test_replies_are_kept_whole(self):
        old, new = {"info": {"name": "Čez", "pe": 12.5, "none": None}, "years": []}, {"info": {}}
        first = store.save_reply("SPY", old, NOW)
        second = store.save_reply("SPY", new, LATER, form="facts")
        fetch, form, got = store.reply("SPY", first)
        self.assertEqual((fetch.id, fetch.what, fetch.at, form, got), (first, "reply", NOW, "yahoo", old))
        fetch, form, got = store.reply("SPY")
        self.assertEqual((fetch.id, form, got), (second, "facts", new))
        self.assertIsNone(store.reply("QQQ"))
        self.assertIsNone(store.latest("SPY"))

    def test_what_is_held(self):
        self.assertEqual(store.held(), [])
        frame = made(60)
        self.save(frame)
        self.save(frame.iloc[1:], LATER)
        store.save_prices("AAA", frame, facts("ETF") | {"name": "A Fund"}, NOW)
        store.save_reply("SPY", {}, LATER + timedelta(days=1))
        first, second, last = (day.date() for day in frame.index[[0, 1, -1]])
        self.assertEqual(store.held(), [
            {"ticker": "AAA", "first": first, "last": last, "days": 60, "fetched": NOW, "name": "A Fund", "kind": "ETF", "currency": "USD"},
            {"ticker": "SPY", "first": second, "last": last, "days": 59, "fetched": LATER, "name": "Made Up Inc", "kind": "EQUITY", "currency": "USD"}])


class Safe(Store):
    def test_nothing_can_be_edited_or_deleted(self):
        self.save(made(60))
        store.save_reply("SPY", {}, NOW)
        for table, column in FIXED.items():
            held = self.sql(f"select * from {table}")
            for text in (f"update {table} set {column} = 1", f"delete from {table}",
                         f"replace into {table} select * from {table}", f"insert or replace into {table} select * from {table}"):
                with self.subTest(text), self.assertRaisesRegex(sqlite3.IntegrityError, "only ever added"):
                    self.sql(text)
            self.assertEqual(self.sql(f"select * from {table}"), held)
        with self.assertRaises(sqlite3.OperationalError):       # no hidden row number to replace a source by
            self.sql("select rowid from source")

    def test_killed_while_saving_leaves_nothing(self):
        old, new = made(), made(seed=2)
        self.save(old)
        whole = truth().read_bytes()
        child = NEW.Process(target=die, args=(new,))
        child.start()
        child.join()
        self.assertEqual(child.exitcode, -signal.SIGKILL)
        self.assertTrue(Path(f"{truth()}-journal").exists())
        self.assertNotEqual(truth().read_bytes(), whole)
        self.same(store.prices("SPY"), old)         # the first to look puts the file right
        self.assertEqual((self.count("fetch"), self.count("price")), (1, 1400))
        self.save(new, LATER)
        self.same(store.prices("SPY"), new)

    def test_killed_during_the_first_save_leaves_nothing(self):
        child = NEW.Process(target=die, args=(made(),))
        child.start()
        child.join()
        self.assertEqual(child.exitcode, -signal.SIGKILL)
        self.assertIsNone(store.latest("SPY"))
        self.save(made())
        self.same(store.prices("SPY"), made())

    def test_killed_while_the_file_is_made(self):
        for spill in (False, True):         # with nothing in the file yet, and with some of the tables
            with self.subTest(spill), mock.patch.dict(os.environ, ARGUS_STORE=str(home() / f"{spill}.db")):
                child = NEW.Process(target=die_beginning, args=(spill,))
                child.start()
                child.join()
                self.assertEqual(child.exitcode, -signal.SIGKILL)
                self.assertEqual(truth().stat().st_size > 0, spill)
                self.save(made(60))
                self.same(store.prices("SPY"), made(60))
                self.assertEqual((self.count("source"), self.count("fetch")), (1, 1))
                self.assertEqual(self.sql("pragma integrity_check"), [("ok",)])

    def test_an_empty_download_is_refused(self):
        with self.assertRaises(ValueError):
            self.save(made(60).iloc[:0])
        self.assertFalse(truth().exists())
        self.save(made(60))
        with self.assertRaises(ValueError):
            self.save(made(60).iloc[:0], LATER)
        self.assertEqual((self.count("fetch"), self.count("price")), (1, 60))

    def refuses(self, words, *uses):
        for use in uses:
            with self.assertRaisesRegex(store.Damaged, words) as caught:
                use()
            self.assertNotIn("damaged", str(caught.exception))

    def test_a_busy_file_is_said(self):
        self.save(made(60))
        other = sqlite3.connect(truth(), autocommit=True)
        self.addCleanup(other.close)
        other.execute("begin exclusive")
        with mock.patch.object(store, "WAIT", 0.05):
            self.refuses("busy", lambda: store.latest("SPY"), lambda: self.save(made(60)))
        other.execute("rollback")
        self.same(store.prices("SPY"), made(60))

    def test_a_full_disk_is_said(self):
        self.save(made(60))
        with limited("max_page_count=20"):
            self.refuses("full", lambda: self.save(made(seed=2), LATER))
        self.same(store.prices("SPY"), made(60))

    def test_no_permission_is_said(self):
        self.save(made(60))
        with limited("query_only=on"):          # the error a read-only file gives, which root never sees
            self.refuses("permission", lambda: self.save(made(60)))
        with mock.patch.object(Path, "stat", side_effect=PermissionError):
            self.refuses("permission", lambda: store.latest("SPY"))
        with mock.patch.object(Path, "mkdir", side_effect=PermissionError):
            self.refuses("permission", lambda: self.save(made(60)))

    def test_anything_else_is_said_too(self):
        with mock.patch.dict(os.environ, ARGUS_STORE=str(Path(__file__) / "argus.db")):
            self.refuses("couldn't be used", lambda: store.latest("SPY"), lambda: self.save(made(60)))

    def test_a_save_that_fails_leaves_nothing(self):
        with limited("max_page_count=20"):      # room for the tables, but not for the prices
            self.refuses("full", lambda: self.save(made()))
        self.assertIsNone(store.latest("SPY"))
        self.assertEqual(store.held(), [])
        self.save(made(60))
        self.assertEqual(self.count("fetch"), 1)

    def test_untidy_days_and_facts_are_refused(self):
        good = made(60)
        def days(index):
            return good.set_axis(pd.DatetimeIndex(index), axis=0)
        for name, bad in {"twice": pd.concat([good, good.iloc[-1:]]), "missing": days([*good.index[:-1], pd.NaT]),
                          "zone": days(good.index.tz_localize("UTC")), "noon": days(good.index + pd.Timedelta(hours=12)),
                          "text": good.set_axis(good.index.strftime("%Y-%m-%d"), axis=0)}.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.save(bad)
        for wrong in (facts() | {"name": None}, facts() | {"kind": 3}, {"name": "Made Up Inc"}):
            with self.subTest(wrong), self.assertRaises(ValueError):
                store.save_prices("SPY", good, wrong, NOW)
        self.assertFalse(truth().exists())

    def test_what_is_held_is_read_under_the_lock(self):
        old, waiting = made(60), threading.Event()
        self.save(old)
        other = sqlite3.connect(truth(), autocommit=True, check_same_thread=False)
        self.addCleanup(other.close)
        other.execute("begin immediate")
        columns = "source, what, ticker, at, name, kind, currency, timezone, said, argus, yfinance"
        other.execute(f"insert into fetch({columns}) select {columns} from fetch")
        other.execute("insert into price select ticker, day, 2, 0, open, high, low, 123.0, volume, dividends, splits from price"
                      " where day = ?", (f"{old.index[10]:%Y-%m-%d}",))

        class Waits(sqlite3.Connection):
            def execute(self, sql, *values):
                if sql == "begin immediate":
                    waiting.set()
                return super().execute(sql, *values)
        with mock.patch.object(store.sqlite3, "connect", partial(sqlite3.connect, factory=Waits)):
            second = threading.Thread(target=self.save, args=(old, LATER))
            second.start()
            self.assertTrue(waiting.wait(30))
            other.execute("commit")
            second.join()
        self.assertEqual(store.prices("SPY", upto=2).Close.iloc[10], 123.0)
        self.same(store.prices("SPY"), old)

    def test_the_settings_are_in_force(self):
        for setting, wanted in (("foreign_keys", 1), ("synchronous", 2)):
            with limited(f"{setting}=off"), store.saving() as con:
                self.assertEqual(con.execute(f"pragma {setting}").fetchone(), (wanted,))
        self.refuses("couldn't be used", lambda: self.save(made(60), source="nobody"))
        self.refuses("permission", lambda: store.ask("insert into about values('a', 'b')"))
        self.assertEqual((self.count("fetch"), self.count("about")), (0, 1))
        self.sql("pragma journal_mode=wal")
        self.save(made(60))
        self.assertEqual(self.sql("pragma journal_mode"), [("delete",)])

    def test_four_programs_at_once_lose_nothing(self):
        start = NEW.Barrier(4)
        children = [NEW.Process(target=save_many, args=(which, start)) for which in range(4)]
        for child in children:
            child.start()
        for child in children:
            child.join()
        self.assertEqual([child.exitcode for child in children], [0] * 4)
        self.assertEqual((self.count("fetch"), self.count("source")), (100, 1))
        self.assertEqual(self.sql("pragma integrity_check"), [("ok",)])

    def test_a_damaged_file_is_said_and_left_alone(self):
        self.save(made())
        whole = truth().read_bytes()
        for bad in (b"rubbish", b"rubbish" * 9999, bytes(5000), whole[:len(whole) // 2]):
            truth().write_bytes(bad)
            for use in (lambda: store.latest("SPY"), lambda: store.prices("SPY"), lambda: self.save(made())):
                with self.subTest(bad[:10]), self.assertRaisesRegex(store.Damaged, "argus backup --restore"):
                    use()
            self.assertEqual(truth().read_bytes(), bad)

    def test_a_file_that_is_not_ours_is_refused(self):
        self.sql("pragma journal_mode=wal")
        self.sql("create table other(x)")
        whole = truth().read_bytes()
        for use in (lambda: store.latest("SPY"), lambda: self.save(made(60))):
            with self.assertRaises(store.Damaged):
                use()
            self.assertEqual(truth().read_bytes(), whole)

    def test_a_newer_file_is_refused(self):
        self.save(made(60))
        self.sql("pragma user_version=2")
        for use in (lambda: store.latest("SPY"), lambda: self.save(made(60))):
            with self.assertRaisesRegex(store.Damaged, "newer"):
                use()

    def test_a_synced_folder_is_refused(self):
        for name, said in {"Mobile Documents": "iCloud", "Dropbox": "Dropbox", "Dropbox (Work)": "Dropbox",
                           "OneDrive-Personal": "OneDrive", "CloudStorage": "a synced folder"}.items():
            place = home() / name / "argus.db"
            link = home() / f"link {len(name)}"
            place.parent.mkdir()
            link.symlink_to(place.parent)
            for path in (place, link / "argus.db"):
                with self.subTest(path), mock.patch.dict(os.environ, ARGUS_STORE=str(path)):
                    for use in (lambda: store.latest("SPY"), lambda: self.save(made(60))):
                        with self.assertRaisesRegex(store.Damaged, said):
                            use()
            self.assertEqual(list(place.parent.iterdir()), [])

    def test_a_folder_that_only_sounds_synced_is_fine(self):
        for name in ("MyDropboxNotes", "CloudStorage notes"):
            with self.subTest(name), mock.patch.dict(os.environ, ARGUS_STORE=str(home() / name / "Dropbox.db")):
                self.save(made(60))
                self.same(store.prices("SPY"), made(60))

    def test_the_tests_leave_the_real_file_alone(self):
        with mock.patch.dict(os.environ, ARGUS_STORE="/real/argus.db"):
            for case in (Home(), test_report.Home()):
                try:
                    case.setUp()
                    self.assertEqual(truth(), home() / "argus.db")
                finally:
                    case.doCleanups()
                self.assertEqual(str(truth()), "/real/argus.db")

    def test_a_copy_reads_but_never_saves(self):
        self.save(made(60))
        self.sql("insert into about values('copied_at', ?)", NOW.isoformat())
        self.same(store.prices("SPY"), made(60))
        for use in (lambda: self.save(made(60)), lambda: store.save_reply("SPY", {}, NOW)):
            with self.assertRaisesRegex(store.Copy, "1 January 2030"):
                use()
        self.assertEqual(self.count("fetch"), 1)

    def test_one_file(self):
        self.save(made(60))
        store.prices("SPY")
        self.assertEqual([path.name for path in home().iterdir()], ["argus.db"])

    def test_a_first_save_between_two_questions(self):
        """Tables must never be seen without their version, or Argus would refuse its own file."""
        class Overtaken(sqlite3.Connection):
            asked = 0

            def execute(self, *question):
                self.asked += 1
                if self.asked == 2:
                    store.save_prices("SPY", made(60), facts(), NOW)
                return super().execute(*question)
        truth().touch()
        con = sqlite3.connect(truth(), factory=Overtaken, autocommit=True)
        self.addCleanup(con.close)
        self.assertTrue(store.begun(con))

    def test_reading_makes_nothing(self):
        for place in (home() / "argus.db", home() / "not yet" / "argus.db"):
            with mock.patch.dict(os.environ, ARGUS_STORE=str(place)):
                self.assertIsNone(store.latest("SPY"))
                self.assertIsNone(store.reply("SPY"))
                self.assertIsNone(store.as_of("SPY", date(2030, 1, 1)))
                self.assertTrue(store.prices("SPY").empty)
        self.assertEqual(list(home().iterdir()), [])


if __name__ == "__main__":
    unittest.main()
