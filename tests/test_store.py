import errno
import gzip
import multiprocessing
import os
import re
import shlex
import shutil
import signal
import sqlite3
import threading
import time
import unittest
import zlib
from datetime import date, datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from argus import data, store
from argus.files import command, engine, home, truth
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
    def begin(con, floor, real=store.begin):
        if spill:
            con.execute("pragma cache_size=1")
        real(con, floor)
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


def die_at(step, use, *rest):
    """Killed just before one step."""
    with mock.patch.object(os, step, lambda *_: os.kill(os.getpid(), signal.SIGKILL)):
        use(*rest)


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
            with self.subTest(bad), self.assertRaisesRegex(store.Damaged, "SPY.*damaged.*no backup. Rename .*argus.db, and Argus starts afresh.$"):
                store.reply("SPY")

    def test_a_reply_whose_row_is_gone_is_said(self):
        fetch = store.save_reply("SPY", {"a": 1}, NOW)
        self.sql("drop trigger reply_no_delete")
        self.sql("delete from reply where fetch = ?", fetch)
        with self.assertRaisesRegex(store.Damaged, "company reply saved for SPY is damaged"):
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
        store.keep_prices(other, "SPY", old.assign(Close=old.Close.where(old.index != old.index[10], 123.0)), facts(), store.stamp(NOW), ())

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
        for setting, wanted in (("foreign_keys", 1), ("synchronous", 2), ("fullfsync", 1)):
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
                with self.subTest(bad[:10]), self.assertRaisesRegex(store.Damaged, "There's no backup. Rename it, and Argus starts afresh.$"):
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
                        with self.assertRaisesRegex(store.Damaged, f"{said}, because syncing can damage it. Move the Argus folder somewhere else.$"):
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

    def test_one_file_and_its_lock(self):
        self.save(made(60))
        store.prices("SPY")
        self.assertEqual(sorted(path.name for path in home().iterdir()), ["argus.db", "argus.db.lock"])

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


class Backups(Store):
    def setUp(self):
        super().setUp()
        patched = mock.patch.object(store, "WAIT", 2)       # a backup that waits for itself fails, and doesn't hang
        patched.start()
        self.addCleanup(patched.stop)

    def fill(self, fetches=1):
        for _ in range(fetches):
            self.save(made(60))

    def names(self, folder=None):
        return sorted(path.name for path in (folder or home() / "backups").iterdir() if path.name != ".lock")

    def refused(self, words, use, error=store.Damaged):
        """Said plainly, with every file left as it was."""
        files = lambda: {path: path.read_bytes() for path in home().rglob("*") if path.is_file() and not path.name.endswith((".lock", ".refused"))}
        before = files()
        with self.assertRaisesRegex(error, words):
            use()
        self.assertEqual(files(), before)

    def killed(self, *how):
        child = NEW.Process(target=die_at, args=how)
        child.start()
        child.join()
        self.assertEqual(child.exitcode, -signal.SIGKILL)

    def test_a_backup_is_checked_and_seven_are_kept(self):
        self.fill()
        folder = home() / "backups"
        folder.mkdir()
        others = ["argus-2029-01-01 mine.db", "argus-2029-1-1.db", "argus-2029-01-01.db.old", "notes.txt", "other-2029-01-01.db"]
        for name in others:
            (folder / name).write_text("mine")
        for day in range(1, 10):
            self.save(made(60))
            self.assertEqual(store.backup(date(2030, 1, day)), folder / f"argus-2030-01-0{day}.db")
        self.assertEqual(self.names(), sorted([*others, *(f"argus-2030-01-0{day}.db" for day in range(3, 10))]))
        with mock.patch.dict(os.environ, ARGUS_STORE=str(folder / "argus-2030-01-09.db")):
            self.same(store.prices("SPY"), made(60))
            self.assertEqual((self.count("fetch"), self.sql("pragma integrity_check")), (10, [("ok",)]))

    def test_the_same_day_twice_keeps_the_later(self):
        self.fill()
        for day in (1, 2):
            store.backup(date(2030, 1, day))
        self.fill()
        path = store.backup(date(2030, 1, 2))
        self.assertEqual(self.names(), ["argus-2030-01-01.db", "argus-2030-01-02.db"])
        self.assertEqual(store.fetches(path), 2)

    def test_a_failed_backup_removes_nothing(self):
        self.fill(2)
        for day in range(1, 8):
            store.backup(date(2030, 1, day))
        new = lambda: store.backup(date(2030, 1, 8))
        with mock.patch.object(store.os, "replace", side_effect=OSError(28, "No space left on device")):
            self.refused("disk is full", new)
        self.killed("replace", store.backup, date(2030, 1, 8))
        self.assertEqual(len([name for name in self.names() if name.startswith("argus-")]), 7)
        whole = truth().read_bytes()
        truth().write_bytes(whole[:4096 * 6] + b"rubbish" * 600 + whole[4096 * 6 + 4200:])
        self.refused("is damaged, so it wasn't backed up. Put the fullest backup back with:.*argus backup --restore .*argus-2030-01-07.db$", new)
        truth().unlink()
        with mock.patch.object(store, "check_lost"):        # a file begun again, however that happened
            self.fill()
            self.refused("1 download, but argus-2030-01-07.db has 2", new)

    def test_a_damaged_backup_does_not_stop_the_next(self):
        self.fill()
        store.backup(date(2030, 1, 1)).write_bytes(b"rubbish")
        store.backup(date(2030, 1, 2))
        self.assertEqual(len(self.names()), 2)

    def test_nothing_to_back_up(self):
        self.refused("no data yet, so there's nothing to back up", lambda: store.backup(date(2030, 1, 1)))
        self.refused("no data yet, so there's nothing to copy", lambda: store.copy(home() / "copy.db", NOW))
        self.assertEqual(self.names(home()), [])

    def test_a_lost_file_is_never_started_afresh(self):
        """Something destroyed it. A new one would push the good backups out, a day at a time."""
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        for lose in (lambda: truth().write_bytes(b""), truth().unlink):
            lose()
            for use in (lambda: store.latest("SPY"), store.held, lambda: self.save(made(60)), lambda: store.backup(date(2030, 1, 2)),
                        lambda: store.copy(home() / "copy.db", NOW)):
                self.refused("missing or empty.*argus backup --restore .*argus-2030-01-01.db", use)
        store.restore(saved, NOW)
        self.same(store.prices("SPY"), made(60))

    def test_a_lost_file_does_not_take_the_old_files_in_again(self):
        self.fill()
        store.backup(date(2030, 1, 1))
        truth().unlink()
        (home() / "rates").mkdir()
        (home() / "rates" / "MYR.json").write_text("{}")
        self.refused("missing or empty", lambda: store.latest("SPY"))

    def test_backups_of_another_file_do_not_count(self):
        self.fill()
        store.backup(date(2030, 1, 1))
        with mock.patch.dict(os.environ, ARGUS_STORE=str(home() / "other.db")):
            self.fill()
            self.assertEqual(store.backup(date(2030, 1, 1)).name, "other-2030-01-01.db")
        self.assertEqual(len(self.names()), 2)

    def test_restoring_keeps_what_was_there(self):
        old, new = made(), made(seed=2)
        self.save(old)
        saved = store.backup(date(2030, 1, 1))
        self.save(new, LATER)
        whole = truth().read_bytes()
        saved_whole = saved.read_bytes()
        bad = home() / "bad.db"
        for text, words in ((b"rubbish", "damaged"), (saved_whole[:len(saved_whole) // 2], "damaged"), (b"", "empty"),
                            (saved_whole[:4096 * 6] + b"rubbish" * 600 + saved_whole[4096 * 6 + 4200:], "damaged")):
            bad.write_bytes(text)
            self.refused(f"bad.db is {words}", lambda: store.restore(bad, NOW))
        self.refused("no file", lambda: store.restore(home() / "nothing.db", NOW))
        self.refused("data file itself", lambda: store.restore(truth(), NOW))
        aside = store.restore(saved, NOW)
        self.assertEqual((aside.parent, aside.read_bytes()), (home(), whole))
        self.assertRegex(aside.name, r"^argus\.replaced-20\d\d-\d\d-\d\d-\d{6}\.db$")
        self.same(store.prices("SPY"), old)
        self.assertEqual(saved.read_bytes(), saved_whole)
        again = store.restore(aside, NOW)           # at the same second, and back to where it began
        self.assertNotEqual(again, aside)
        self.assertEqual(aside.read_bytes(), whole)
        self.same(store.prices("SPY"), new)
        self.save(old, LATER)

    def test_a_newer_or_foreign_file_is_not_restored(self):
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        for change, words in (("pragma user_version=2", "newer Argus"), ("pragma user_version=0", "isn't a data file Argus made")):
            con = sqlite3.connect(saved, autocommit=True)
            con.execute(change)
            con.close()
            self.refused(words, lambda: store.restore(saved, NOW))

    def test_another_programs_file_is_not_restored(self):
        self.fill()
        other = home() / "other.db"
        con = sqlite3.connect(other, autocommit=True)
        con.execute("create table theirs(x)")
        for version in (0, 1, 7):
            con.execute(f"pragma user_version={version}")
            self.refused("other.db isn't a data file Argus made", lambda: store.restore(other, NOW))
        con.close()

    def test_restoring_over_a_damaged_or_missing_file(self):
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        for bad in (b"rubbish", b"rubbish" * 9999, bytes(5000), b""):
            with self.subTest(bad[:10]):
                truth().write_bytes(bad)
                self.assertEqual(store.restore(saved, NOW).read_bytes(), bad)
                self.same(store.prices("SPY"), made(60))
        truth().unlink()
        self.assertIsNone(store.restore(saved, NOW))
        self.same(store.prices("SPY"), made(60))

    def test_a_journal_left_behind_never_reaches_the_restored_file(self):
        """SQLite would play the old file's pages into the new one."""
        self.save(made())
        saved = store.backup(date(2030, 1, 1))
        child = NEW.Process(target=die, args=(made(seed=2),))
        child.start()
        child.join()
        journal = Path(f"{truth()}-journal")
        left, half = journal.read_bytes(), truth().read_bytes()
        for lose in (lambda: None, lambda: truth().write_bytes(b""), truth().unlink):
            truth().write_bytes(half)
            journal.write_bytes(left)
            lose()
            store.restore(saved, NOW)
            self.assertFalse(journal.exists())
            self.same(store.prices("SPY"), made())
            self.assertEqual(self.sql("pragma integrity_check"), [("ok",)])
        self.assertIn(left, [path.read_bytes() for path in home().iterdir() if path.name.endswith("-journal")])

    def test_not_while_another_program_is_saving(self):
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        self.fill()
        store.backup(date(2030, 1, 2))
        other = sqlite3.connect(truth(), autocommit=True)
        self.addCleanup(other.close)
        other.execute("begin immediate")
        with mock.patch.object(store, "WAIT", 0.05):
            self.refused("busy", lambda: store.restore(saved, NOW))

    def test_a_save_that_waits_for_a_restore_goes_into_the_restored_file(self):
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        self.fill()
        later = [threading.Thread(target=use) for use in (lambda: self.save(made(60, seed=2), LATER), store.held)]

        def link(*paths, real=os.link):
            for each in later:
                each.start()
            later[0].join(0.3)
            self.assertTrue(all(each.is_alive() for each in later))       # they haven't opened the old file, or they'd harm the new one
            real(*paths)
        with mock.patch.object(store.os, "link", link):
            store.restore(saved, NOW)
        for each in later:
            each.join(30)
        self.assertEqual(self.count("fetch"), 2)
        self.same(store.prices("SPY"), made(60, seed=2))

    def test_a_save_to_a_file_someone_swapped_is_refused(self):
        self.fill()

        class Swapped(sqlite3.Connection):
            def execute(self, sql, *values):
                if sql == "begin immediate":
                    other = home() / "other"
                    other.write_bytes(truth().read_bytes())
                    os.replace(other, truth())
                return super().execute(sql, *values)
        with mock.patch.object(store.sqlite3, "connect", partial(sqlite3.connect, factory=Swapped)):
            self.refused("replaced just now", self.fill)

    def test_a_restore_waits_for_a_reader_and_gives_up_in_the_end(self):
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        with store.opened(truth(), "rw"), mock.patch.object(store, "WAIT", 0.05):       # open, with no question asked yet
            self.refused("busy", lambda: store.restore(saved, NOW))

    def test_killed_while_restoring(self):
        old, new = made(), made(seed=2)
        self.save(old)
        saved = store.backup(date(2030, 1, 1))
        self.save(new, LATER)
        for name in ("link", "replace"):
            with self.subTest(name):
                self.killed(name, store.restore, saved, NOW)
                self.same(store.prices("SPY"), new)
        truth().unlink()
        self.killed("link", store.restore, saved, NOW)
        self.refused("missing or empty", lambda: store.latest("SPY"))
        store.restore(saved, NOW)
        self.same(store.prices("SPY"), old)

    def test_backups_newer_than_the_one_restored_are_kept_for_good(self):
        """They hold downloads the restored file doesn't, so they can't be let fall out of the seven, or stop new ones."""
        for day in (1, 2, 3):
            self.fill()
            store.backup(date(2030, 1, day))
        store.restore(home() / "backups" / "argus-2030-01-01.db", NOW)
        for day in range(3, 12):
            store.backup(date(2030, 1, day))
        aside = store.backups(truth(), store.ASIDE)
        self.assertEqual(sorted((path.name[:16], store.fetches(path)) for path in aside), [("argus-2030-01-02", 2), ("argus-2030-01-03", 3)])
        self.assertEqual(len(self.names()), 9)

    def test_a_copy_is_marked(self):
        self.fill()
        whole, copy = truth().read_bytes(), home() / "copy.db"
        store.copy(copy, NOW)
        self.assertEqual(truth().read_bytes(), whole)
        for path in (copy, truth()):
            self.refused("already exists", lambda: store.copy(path, NOW))
        self.refused("no folder", lambda: store.copy(home() / "not yet" / "copy.db", NOW))
        self.refused("is a copy of the data from 1 January 2030, so it can't be restored", lambda: store.restore(copy, NOW), store.Copy)
        held = store.held()
        with mock.patch.dict(os.environ, ARGUS_STORE=str(copy)):
            self.same(store.prices("SPY"), made(60))
            self.assertEqual(store.held(), held)
            self.refused("1 January 2030", lambda: self.save(made(60)), store.Copy)
            self.refused("1 January 2030", lambda: store.backup(date(2030, 1, 1)), store.Copy)
            store.copy(home() / "second.db", LATER)         # still the data's own date
        with mock.patch.dict(os.environ, ARGUS_STORE=str(home() / "second.db")):
            self.refused("1 January 2030", lambda: self.save(made(60)), store.Copy)
        self.fill()

    def test_a_clock_that_was_ahead_hides_no_loss(self):
        """The name with the latest date isn't always the fullest."""
        self.fill()
        early = truth().read_bytes()
        for day in range(1, 8):
            store.backup(date(2099, 1, day))
        self.fill(6)
        full = store.backup(date(2030, 1, 4))
        truth().write_bytes(early)
        self.fill()
        self.refused("2 downloads, but argus-2030-01-04.db has 7", lambda: store.backup(date(2030, 1, 5)))
        truth().unlink()
        self.refused("--restore .*argus-2030-01-04.db", store.held)
        store.restore(full, NOW)
        for day in range(5, 14):
            self.fill()
            store.backup(date(2030, 1, day))
        self.assertEqual(max(store.fetches(path) for path in store.backups(truth())), 16)

    def test_the_backup_to_put_back_is_one_that_works(self):
        self.fill()
        good = store.backup(date(2030, 1, 1))
        store.backup(date(2030, 1, 3)).write_bytes(b"rubbish")
        store.copy(home() / "backups" / "argus-2030-01-02.db", NOW)
        truth().unlink()
        self.refused("--restore .*argus-2030-01-01.db", store.held)
        good.unlink()
        self.refused(f"none of its backups can be put back. Rename the folder {re.escape(str(home().resolve() / 'backups'))}, and Argus starts afresh.$", store.held)
        (home() / "backups").rename(home() / "old")
        self.assertEqual(store.held(), [])
        self.fill()

    def test_what_to_do_about_damage_works(self):
        """Every way it can be, doing just what's said each time."""
        self.fill()
        whole, bad = truth().read_bytes(), b"rubbish" * 999
        reads = store.held, lambda: store.prices("SPY")
        it = f"The data file {re.escape(str(truth()))} is damaged"
        for old in (False, True):
            if old:
                (home() / "rates").mkdir()
                (home() / "rates" / "MYR.json").write_text('{"checked": "2029-01-01T00:00:00+00:00", "dates": ["2028-12-29"], "close": [4.5]}')
            then = "Argus starts a new one from the old files and fetches the rest again.$" if old else "Argus starts afresh.$"
            truth().write_bytes(bad)
            for read in reads:
                self.refused(f"^{it}. There's no backup. Rename it, and {then}", read)
            self.refused(f"^{it}, so it wasn't backed up. There's no backup. Rename it, and {then}", lambda: store.backup(date(2030, 1, 1)))
            truth().rename(home() / f"damaged {old}")
            self.assertEqual((store.held(), len(store.closes("MYR=X"))), ([], int(old)))
            truth().write_bytes(whole)
            store.backup(date(2030, 1, 1)).write_bytes(bad)
            truth().write_bytes(bad)
            self.refused(f"^{it}. None of its backups can be put back. Rename it and the folder {re.escape(str(home().resolve() / 'backups'))}, and {then}", store.held)
            truth().rename(home() / f"damaged again {old}")
            (home() / "backups").rename(home() / f"backups {old}")
            self.assertEqual((store.held(), len(store.closes("MYR=X"))), ([], int(old)))
            truth().write_bytes(whole)

    def test_looking_for_a_backup_never_fails_or_waits(self):
        self.fill(2)
        store.backup(date(2030, 1, 1))
        busy = sqlite3.connect(store.backup(date(2030, 1, 2)), autocommit=True)
        self.addCleanup(busy.close)
        busy.execute("begin exclusive")         # some other program has it
        truth().write_bytes(b"rubbish" * 999)
        began = time.monotonic()
        self.refused("is damaged. Put the fullest backup back with: .*argus-2030-01-02.db$", store.held)
        self.assertLess(time.monotonic() - began, 1)
        for error in (PermissionError(13, "Permission denied"), RuntimeError("odd")):
            with mock.patch.object(store, "backups", side_effect=error):
                self.refused(r"is damaged\. Argus couldn't look in .*backups for a backup", store.held)

    def test_only_set_aside_backups_are_left(self):
        for day in (1, 2):
            self.fill()
            store.backup(date(2030, 1, day))
        first, second = (home() / "backups" / f"argus-2030-01-0{day}.db" for day in (1, 2))
        store.restore(first, NOW)
        self.assertFalse(second.exists())
        first.unlink()
        truth().unlink()
        aside, = store.backups(truth(), store.ASIDE)
        self.refused(f"Put the fullest backup back with: .*{aside.name}$", store.held)
        store.restore(aside, NOW)
        self.assertEqual(len(store.held()), 1)

    def test_another_stores_backups_do_not_count(self):
        with mock.patch.dict(os.environ, ARGUS_STORE=str(home() / "argus-test.db")):
            self.fill()
            store.backup(date(2030, 1, 1))
        self.assertEqual(store.held(), [])
        self.fill()

    def test_the_command_to_put_it_back_can_be_pasted(self):
        with mock.patch.dict(os.environ, ARGUS_STORE=str(home() / "Kyle's data" / "argus.db")):
            self.fill()
            saved = store.backup(date(2030, 1, 1))
            truth().unlink()
            with self.assertRaises(store.Damaged) as caught:
                store.held()
            words = shlex.split(str(caught.exception).partition("back with: ")[2])
            self.assertEqual(words, [f"ARGUS_HOME={home()}", f"ARGUS_STORE={truth()}", str(engine()), "backup", "--restore", str(saved)])
        self.assertTrue(os.access(engine(), os.X_OK) and engine().is_absolute())

    def test_only_a_moved_home_is_named_in_a_command(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("ARGUS_HOME")
            self.assertEqual(shlex.split(command("backup")), [str(engine()), "backup"])
        with mock.patch.dict(os.environ, ARGUS_HOME="here"), mock.patch("argus.files.engine", lambda: Path("/My Argus/argus")):
            self.assertEqual(command("backup"), f"ARGUS_HOME={shlex.quote(str(Path.cwd() / 'here'))} '/My Argus/argus' backup")

    def test_a_checksum_does_not_depend_on_the_python(self):
        """repr shows a character as itself only if that Python knows it."""
        self.assertEqual(store.whole((1, "\U0001fae9", None), (2, None)), zlib.crc32(rb'[1, "\ud83e\udee9", null, 2, null]'))

    def test_a_store_that_is_a_link(self):
        disk = home() / "disk"
        disk.mkdir()
        truth().symlink_to(disk / "real.db")
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        self.assertEqual(saved, disk / "backups" / "real-2030-01-01.db")
        self.fill()
        self.assertEqual(store.restore(saved, NOW).parent, disk)
        self.assertTrue(truth().is_symlink())
        self.assertEqual(self.count("fetch"), 1)
        (disk / "real.db").unlink()
        self.refused("missing or empty", store.held)

    def test_only_damage_lets_a_restore_go_on_without_the_lock(self):
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        for code, words in ((sqlite3.SQLITE_IOERR_READ, "couldn't be used"), (sqlite3.SQLITE_CANTOPEN, "permissions"), (sqlite3.SQLITE_READONLY, "permissions")):
            class Fails(sqlite3.Connection):
                def execute(self, sql, *values):
                    if sql == "begin exclusive":
                        error = sqlite3.OperationalError("made up")
                        error.sqlite_errorcode = code
                        raise error
                    return super().execute(sql, *values)
            with self.subTest(code), mock.patch.object(store.sqlite3, "connect", partial(sqlite3.connect, factory=Fails)):
                self.refused(words, lambda: store.restore(saved, NOW))

    def test_a_restore_that_fails_changes_nothing(self):
        for day in (1, 2, 3):
            self.fill()
            store.backup(date(2030, 1, day))
        first = home() / "backups" / "argus-2030-01-01.db"
        for where, step, turn in ((os, "link", 1), (Path, "rename", 1), (Path, "rename", 2), (os, "replace", 1)):
            real, turns = getattr(where, step), []

            def fails(*paths):
                turns.append(paths)
                if len(turns) == turn:
                    raise PermissionError(13, "Permission denied")
                return real(*paths)
            with self.subTest(step, turn=turn), mock.patch.object(where, step, fails):
                self.refused("permissions", lambda: store.restore(first, NOW))
        self.assertIsNotNone(store.restore(first, NOW))

    def test_a_restore_onto_a_file_swapped_meanwhile_is_refused(self):
        """It has the old file open and locked, so a save to the new one could be lost."""
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        for whole in (truth().read_bytes(), b"rubbish"):
            truth().write_bytes(whole)

            class Swapped(sqlite3.Connection):
                def execute(self, sql, *values):
                    if sql == "begin exclusive":
                        other = home() / "other"
                        other.write_bytes(truth().read_bytes())
                        os.replace(other, truth())
                    return super().execute(sql, *values)
            with self.subTest(whole[:7]), mock.patch.object(store.sqlite3, "connect", partial(sqlite3.connect, factory=Swapped)):
                self.refused("replaced just now, so nothing was changed", lambda: store.restore(saved, NOW))

    def test_a_first_save_during_a_restore_is_kept(self):
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        truth().unlink()

        def link(*paths, real=os.link):
            truth().write_bytes(b"someone's first save")
            real(*paths)
        with mock.patch.object(store.os, "link", link), self.assertRaisesRegex(store.Damaged, "replaced just now"):
            store.restore(saved, NOW)
        self.assertEqual(truth().read_bytes(), b"someone's first save")

    def test_backups_and_restores_take_turns(self):
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        for use in (lambda: store.backup(date(2030, 1, 2)), lambda: store.restore(saved, NOW)):
            other = threading.Thread(target=use)
            with store.turn(store.lock(truth())):
                other.start()
                other.join(0.3)
                self.assertTrue(other.is_alive())
            other.join(30)
            self.assertFalse(other.is_alive())

    def test_a_backup_cleared_while_a_restore_waits_is_still_put_back(self):
        self.fill()
        saved, said = store.backup(date(2030, 1, 1)), []
        self.fill()

        def late():
            try:
                store.restore(saved, NOW)
            except store.Damaged as error:
                said.append(str(error))
        other = threading.Thread(target=late)
        with store.turn(store.lock(truth())):
            other.start()
            other.join(1)
            saved.unlink()          # it has been checked and copied by now
            self.assertTrue(other.is_alive())
        other.join(30)
        self.assertEqual((said, store.latest("SPY").id), ([], 1))

    def test_a_backup_keeps_nobody_waiting(self):
        self.fill()
        (other := home() / "other.db").write_bytes(truth().read_bytes())
        def meanwhile(*paths, real=os.replace):
            with mock.patch.object(store, "WAIT", 0.05):
                self.same(store.prices("SPY"), made(60))
                self.fill()
                for use in (lambda: store.backup(date(2030, 1, 2)), lambda: store.restore(other, NOW)):
                    with self.assertRaisesRegex(store.Damaged, "busy"):       # but there's one at a time, and no restore
                        use()
            real(*paths)
        with mock.patch.object(store.os, "replace", meanwhile):
            saved = store.backup(date(2030, 1, 1))
        self.assertEqual((store.fetches(saved), self.count("fetch"), self.names()), (1, 2, [saved.name]))

    def test_saves_wait_only_for_the_copying(self):
        """Not for the check of it, and nor does a read that comes after such a save."""
        self.fill()
        class Checks(sqlite3.Connection):
            def execute(con, sql, *values):
                if "integrity_check" in sql:
                    other = sqlite3.connect(truth(), autocommit=True, timeout=0)
                    other.execute("begin exclusive")
                    other.close()
                return super().execute(sql, *values)
        with mock.patch.object(store.sqlite3, "connect", partial(sqlite3.connect, factory=Checks)):
            store.backup(date(2030, 1, 1))

    def test_a_file_beside_it_with_another_ending_can_be_restored(self):
        for name in ("argus.bak", "argus.old", "argus", "argus.db.bak"):
            self.fill()
            shutil.copy(truth(), home() / name)
            with self.subTest(name), mock.patch.object(store, "WAIT", 0.05):
                store.restore(home() / name, NOW)

    def test_restoring_where_there_are_no_hard_links(self):
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        with mock.patch.object(store.os, "link", side_effect=OSError(45, "Operation not supported")):
            self.refused("couldn't be used", lambda: store.restore(saved, NOW))      # the old one couldn't be kept safely
            truth().unlink()
            self.assertIsNone(store.restore(saved, NOW))
        self.same(store.prices("SPY"), made(60))

    def test_a_reader_that_found_no_lock_file_is_waited_for(self):
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        store.lock(truth()).unlink()
        with store.opened(truth(), "rw"), mock.patch.object(store, "WAIT", 0.05):
            self.refused("busy", lambda: store.restore(saved, NOW))

    def test_a_read_works_where_no_lock_file_can_be_made(self):
        self.fill()
        store.lock(truth()).unlink()
        for code in (errno.EROFS, errno.EACCES):
            def barred(path, flags, *rest, real=os.open):
                if flags & os.O_CREAT and str(path).endswith(".lock"):
                    raise OSError(code, "No")
                return real(path, flags, *rest)
            with self.subTest(code), mock.patch.object(store.os, "open", barred):
                self.same(store.prices("SPY"), made(60))
        self.assertFalse(store.lock(truth()).exists())

    def test_a_lock_file_that_cannot_be_opened_is_named(self):
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        def barred(path, *rest, real=os.open):
            if path == store.lock(truth()):
                raise PermissionError(errno.EACCES, "Permission denied")
            return real(path, *rest)
        with mock.patch.object(store.os, "open", barred):
            for use in (store.held, self.fill, lambda: store.backup(date(2030, 1, 2)), lambda: store.restore(saved, NOW)):
                self.refused(r"argus.db.lock \(Permission denied\)", use)

    def test_reading_a_backup_leaves_no_lock_beside_it(self):
        self.fill()
        store.fetches(store.backup(date(2030, 1, 1)))
        self.assertEqual(sorted(path.name for path in (home() / "backups").iterdir()), [".lock", "argus-2030-01-01.db"])

    def test_a_number_is_never_given_twice(self):
        """Results and agents name downloads by number."""
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        lost = [self.save(made(60, seed=n)) for n in (2, 3)]
        store.restore(saved, NOW)
        self.assertEqual(self.save(made(60, seed=4)), lost[-1] + 1)
        for number in lost:
            with self.assertRaisesRegex(data.NoData, "Test it again"):
                data.at("SPY", number)
        store.restore(saved, NOW)           # twice in a row, the second with nothing saved since
        store.restore(saved, NOW)
        self.assertEqual(self.save(made(60, seed=5)), lost[-1] + 2)
        again = store.backup(date(2030, 1, 2))
        store.restore(again, NOW)
        for path in home().glob("argus.replaced-*"):
            path.unlink()
        self.assertEqual(self.save(made(60, seed=6)), lost[-1] + 3)          # the backup had the floor in it

    def test_a_lost_file_is_followed_by_numbers_from_the_clock(self):
        """What it had reached can't be told. Nor can the clock be trusted, so it's never the only thing gone by."""
        self.fill()
        saved, given = store.backup(date(2030, 1, 1)), {1}
        ways = (lambda: truth().write_bytes(b"rubbish" * 999), lambda: truth().write_bytes(b""), truth().unlink)
        for now in (5000, 4000, 9000):        # 4000 is a clock that was set back
            for lose in ways:
                with self.subTest(now=now), mock.patch.object(store, "seconds", return_value=now):
                    for path in home().glob("argus.replaced-*"):
                        path.unlink()
                    lose()
                    store.restore(saved, NOW)
                    for _ in range(2):
                        number = self.save(made(60, seed=2))
                        self.assertEqual(number, max(*given, now) + 1)
                        given.add(number)

    def test_a_new_file_where_there_was_one_starts_from_the_clock(self):
        """Lost with no backups, so there's nothing to put back, but results still name what it gave."""
        def results(text):
            path = home() / "tickers/AAA/result.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        signs = {"nothing": (lambda: None, 1), "a result from before": (lambda: results('{"format":4,"ticker":"AAA"}'), 1), "other files": ((home() / "collect.lock").touch, 1),
                 "the lock file": (store.lock(truth()).touch, 5001), "a spoiled one": (lambda: store.lock(truth()).write_bytes(b"\xff 12"), 5001),
                 "its note": (lambda: store.lock(truth()).write_text("7000 7000"), 7001), "half a note": (lambda: store.lock(truth()).write_text("7000 70"), 5001), "an empty file": (truth().touch, 5001), "backups": ((home() / "backups").mkdir, 5001),
                 "a replaced file": (lambda: (home() / "argus.replaced-2030-01-03-120000.db").write_bytes(b"rubbish"), 5001),
                 "a result": (lambda: results('{"format":4,"ran":"x","data":8000,"price":{}}'), 8001), "a result cut short": (lambda: results('{"format":4,"data":30,'), 5001)}
        for name, (leave, first) in signs.items():
            with self.subTest(name), mock.patch.object(store, "seconds", return_value=5000):
                for path in sorted(home().rglob("*"), reverse=True):
                    path.rmdir() if path.is_dir() else path.unlink()
                leave()
                self.assertEqual(self.save(made(60)), first)

    def test_the_lock_file_notes_every_number(self):
        """So a file that's lost with a clock set back still gives nothing twice."""
        with mock.patch.object(store, "seconds", return_value=2):
            for _ in range(3):
                self.fill(4)
                highest = self.sql("select max(id) from fetch")[0][0]
                self.assertEqual(store.lock(truth()).read_text(), f"{highest} {highest}")
                truth().unlink()
                self.assertEqual(self.save(made(60)), highest + 1)

    def test_a_lock_file_that_cannot_be_written_is_named(self):
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        def barred(path, mode="r", *rest, real=Path.open, **more):
            if path == store.lock(truth()) and "+" in mode:
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            return real(path, mode, *rest, **more)
        store.lock(truth()).write_bytes(b"")
        with mock.patch.object(Path, "open", barred):
            for use in (self.fill, lambda: store.restore(saved, NOW)):
                self.refused(r"argus.db.lock \(Permission denied\)", use)
            self.same(store.prices("SPY"), made(60))

    def test_a_note_too_big_to_be_true_is_not_believed(self):
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        for text in ("9" * 18, "9" * 13, str(store.MOST)):
            store.lock(truth()).write_text(f"{text} {text}")
            store.restore(saved, NOW)
            self.assertLess(self.save(made(60)), 9)
            self.assertLess(store.marked(store.lock(truth())), 9)

    def test_a_file_from_elsewhere_keeps_its_own_count(self):
        """It may have gone further than the numbers still in it."""
        self.fill()
        mine = home() / "mine.bak"
        shutil.copy(truth(), mine)
        con = sqlite3.connect(mine, autocommit=True)
        con.execute("insert or replace into about values('numbered_upto', '600')")
        con.close()
        store.restore(mine, NOW)
        self.assertEqual(self.save(made(60)), 601)

    def test_one_damaged_backup_stops_nothing(self):
        """A byte in the list of tables that isn't text makes Python itself raise."""
        self.fill()
        bad = store.backup(date(2030, 1, 1))
        self.fill()
        good = store.backup(date(2030, 1, 2))
        bad.write_bytes(bad.read_bytes().replace(b"fetch_of", b"fet\xb1h_of"))
        self.assertIsNone(store.fetches(bad))
        whole = good.read_bytes()
        for word in (b"triggerprice_no_replace", b"CREATE TRIGGER price_no", b"CREATE TABLE price", b"dividends"):          # Python can fail at the list itself, or at saying what's wrong with it
            worse = home() / "worse.db"
            worse.write_bytes(whole.replace(word, word[:-1] + (b"z" if word == b"dividends" else b"\xb1")))
            self.assertNotEqual(worse.read_bytes(), whole)
            self.refused("worse.db is damaged, so it wasn't used", lambda: store.restore(worse, NOW))
        self.refused(f"{bad.name} is damaged, so it wasn't used", lambda: store.restore(bad, NOW))
        store.backup(date(2030, 1, 3))
        whole = truth().read_bytes()
        truth().unlink()
        self.refused("--restore .*argus-2030-01-03.db", store.held)
        for lose in (lambda: None, lambda: truth().write_bytes(whole.replace(b"fetch_of", b"fet\xb1h_of")), lambda: truth().write_bytes(whole.replace(b"currency text", b"currencz text"))):
            lose()
            if truth().exists():
                for use in (store.held, self.fill, lambda: store.backup(date(2030, 1, 4))):
                    self.refused(r"data file .*argus.db is damaged(, so it wasn't backed up| \(SQLite said: .*\))?. Put .*argus-2030-01-03.db$", use)
            store.restore(good, NOW)
            self.same(store.prices("SPY"), made(60))

    def test_what_a_caller_gives_is_never_called_damage(self):
        self.save(made(60))
        with self.assertRaises(UnicodeEncodeError):
            store.save_prices("ODD", made(), facts() | {"name": "\ud83d"}, NOW)
        with self.assertRaises(UnicodeEncodeError):
            store.latest("\ud83d")
        for version, found in ((2**70, 1), (-2**70, None)):
            fetch = store.newest("SPY", "prices", version)
            self.assertEqual((fetch and fetch.id, len(store.prices("SPY", version)) > 0, len(store.closes("SPY", version)) > 0), (found, bool(found), bool(found)))

    def test_a_missing_column_is_said_in_sqlites_words_too(self):
        """As it could be Argus's own mistake."""
        self.save(made(60))
        with self.assertRaisesRegex(store.Damaged, r"is damaged \(SQLite said: no such column: odd\)\. There's no backup\."):
            store.ask("select odd from fetch")

    def test_figures_that_make_no_sense_are_said(self):
        """Damage that SQLite can't see."""
        self.fill()
        store.save_reply("SPY", {"a": 1}, NOW)
        whole = truth().read_bytes()
        reads = (store.held, store.fetched, store.jobs, lambda: store.latest("SPY"), lambda: store.prices("SPY"), lambda: store.closes("SPY"), self.fill)
        for find, put in ((b"2030-01-01T", b"2030-91-01T"), (b"2030-01-01T", b"2030\xb101-01T"), (b"America/New", b"America\xb1New"), (b"[]", b"[!")):
            self.assertIn(find, whole)
            truth().write_bytes(whole.replace(find, put))
            for n, read in enumerate(reads):
                with self.subTest(put, n=n):
                    if n == 2:          # a to-do list, which has no seal
                        read()
                    else:
                        with self.assertRaisesRegex(store.Damaged, r"is damaged\. "):
                            read()

    def spoil(self, change, path=None):
        """Change a file behind Argus's back, leaving SQLite nothing to notice."""
        con = sqlite3.connect(path or truth(), autocommit=True)
        self.addCleanup(con.close)
        rules = con.execute("select name, sql from sqlite_master where type = 'trigger'").fetchall()
        for name, _ in rules:
            con.execute(f"drop trigger {name}")
        self.assertGreater(con.execute(change).rowcount, 0)
        for _, sql in rules:
            con.execute(sql)

    def test_no_changed_byte_gives_a_wrong_figure(self):
        frame = made(40)
        self.save(frame)
        self.save(frame.iloc[1:] * 1.01, LATER)
        self.save(None, LATER, said=["A note."])
        store.save_closes("SPY", frame.Close.iloc[:3] * 2, facts(), LATER)
        store.save_reply("SPY", {"a": 1}, NOW)
        store.save_prices("A", frame, facts(), NOW)
        reads = [store.held, store.fetched, lambda: store.reply("SPY"), lambda: store.as_of("SPY", NOW.date()), lambda: store.prices("SPY", gone=True).to_csv(),
                 *(partial(lambda read, n: (got := read("SPY", n)) is not None and getattr(got, "to_csv", lambda: got)(), read, n)
                   for read in (store.prices, store.closes, lambda ticker, n: store.newest(ticker, "prices", n)) for n in (None, 1, 2, 3))]
        whole, right, said = truth().read_bytes(), [read() for read in reads], 0
        for at in range(3, len(whole), 211):
            truth().write_bytes(whole[:at] + bytes([whole[at] ^ 1 << at % 8]) + whole[at + 1:])
            for n, read in enumerate(reads):
                try:
                    self.assertEqual(read(), right[n], (at, n))
                except store.Damaged:
                    said += 1
        self.assertGreater(said, 100)

    def test_a_changed_figure_is_never_read_saved_over_or_passed_on(self):
        self.fill()
        self.save(made(60) * 1.01, LATER)
        store.backup(date(2030, 1, 1))
        whole, bad = truth().read_bytes(), home() / "bad.db"
        for change in ("update price set close = close + 1e-9 where fetch = 2 and day = (select min(day) from price)", "update price set day = '1999-01-04' where fetch = 2 and day = (select max(day) from price)",
                       "delete from price where fetch = 2 and day = (select max(day) from price)", "update fetch set currency = 'GBP' where id = 2", "update fetch set ticker = 'SPX' where id = 2",
                       "update seal set days = 59 where fetch = 2", "delete from seal where fetch = 2", "update seal set at = '2031' || substr(at, 5) where fetch = 2"):
            with self.subTest(change):
                truth().write_bytes(whole)
                self.spoil(change)
                bad.write_bytes(truth().read_bytes())
                uses = [lambda: store.prices("SPY"), lambda: self.save(made(60), LATER), lambda: store.save_closes("SPY", made(60).Close, facts(), LATER)]
                rows = " price " in change
                if rows:
                    self.same(store.prices("SPY", 1), made(60))         # what isn't damaged can still be read
                    self.save(None, LATER)          # sealed as it should be, not as it is
                for use in uses + [lambda: self.save(None, LATER)] * (not rows) + [lambda: store.copy(home() / "copy.db", NOW)]:
                    self.refused(r"data file .*argus.db is damaged\. ", use)
                self.refused("argus.db is damaged, so it wasn't backed up. Put .*argus-2030-01-01.db$", lambda: store.backup(date(2030, 1, 2)))
                self.refused("bad.db is damaged, so it wasn't used", lambda: store.restore(bad, NOW))
        truth().write_bytes(whole)
        self.spoil("update price set high = 9 where fetch = 1 and day = (select min(day) from price)")
        self.same(store.prices("SPY"), made(60) * 1.01)
        self.refused("is damaged", lambda: store.prices("SPY", 1))

    def test_nothing_and_minus_zero_are_the_same_read_back(self):
        frame = made(60)
        frame.iloc[5, 4], frame.iloc[6, 0] = -0.0, -np.nan
        self.save(frame)
        self.same(store.prices("SPY"), frame)

    def test_a_file_damaged_into_read_only_can_be_replaced(self):
        """Byte 18 says which SQLite may write to it."""
        self.fill()
        saved, whole = store.backup(date(2030, 1, 1)), truth().read_bytes()
        truth().write_bytes(whole[:18] + b"\x07" + whole[19:])
        with self.assertRaises(store.Damaged):
            self.fill()
        store.restore(saved, NOW)
        self.fill()
        self.same(store.prices("SPY"), made(60))

    def test_a_damaged_file_never_pushes_out_good_backups(self):
        for day in range(1, 8):
            self.fill()
            store.backup(date(2030, 1, day))
        good = self.names()
        self.spoil("update price set volume = 1 where day = (select min(day) from price)")
        for day in range(8, 18):
            self.refused("wasn't backed up", lambda: store.backup(date(2030, 1, day)))
        self.assertEqual([name for name in self.names() if not name.endswith(".refused")], good)
        self.assertRegex(store.refused(), "^The backup on 17 January 2030 was refused. The data file .* is damaged, so it wasn't backed up. Put .*argus-2030-01-07.db$")
        store.restore(home() / "backups/argus-2030-01-07.db", NOW)
        self.assertIsNone(store.refused())
        self.same(store.prices("SPY"), made(60))

    def test_reads_and_saves_go_on_while_a_file_is_checked(self):
        self.fill()
        saved, real, during = store.backup(date(2030, 1, 1)), store.history, []

        def history(con, *rest):
            if not during:
                during.append(1)            # before the save, which looks here too
                with mock.patch.object(store, "WAIT", 0.2):
                    self.save(made(60), LATER)
                    during.append(store.latest("SPY").at)
            return real(con, *rest)
        for use in (lambda: store.backup(date(2030, 1, 2)), lambda: store.copy(home() / "copy.db", NOW), lambda: store.restore(saved, NOW)):
            during.clear()
            with mock.patch.object(store, "history", history):
                use()
            self.assertEqual(during, [1, LATER])

    def test_the_smallest_change_is_noticed(self):
        self.fill()
        store.save_closes("SPY", pd.Series([5.0], pd.DatetimeIndex(["1999-01-04"])), facts(), NOW)
        whole, last = truth().read_bytes(), "where day = (select max(day) from price)"
        for change, uses in ((f"update price set day = '2199-01-01' {last}", (lambda: store.prices("SPY"), lambda: store.closes("SPY"))),
                             (f"update price set open = open + 1e-9 {last}", (lambda: store.prices("SPY"), self.fill)),       # less than rounding noise, so a save would keep it
                             ("update price set close = close + 1e-9 where fetch = 2", (lambda: store.closes("SPY"), self.fill, lambda: store.backup(date(2030, 1, 1)))),
                             ("update fetch set at = '2031' || substr(at, 5)", (lambda: store.as_of("SPY", NOW.date()),)),
                             ("update seal set at = '2029' || substr(at, 5)", (lambda: store.as_of("SPY", date(2029, 6, 1)),))):
            truth().write_bytes(whole)
            self.spoil(change)
            for n, use in enumerate(uses):
                with self.subTest(change, n=n):
                    self.refused("is damaged", use)

    def test_a_changed_reply_is_said(self):
        store.save_reply("SPY", {"a": 1}, NOW)
        store.save_reply("A", {"a": 2}, NOW)
        whole = truth().read_bytes()
        for change in ("update reply set form = 'facts'", "update reply set body = (select body from reply where fetch = 2) where fetch = 1"):
            with self.subTest(change):
                truth().write_bytes(whole)
                self.spoil(change)
                self.refused("company reply saved for SPY is damaged", lambda: store.reply("SPY"))
                self.refused("is damaged", lambda: store.backup(date(2030, 1, 1)))

    def test_a_day_that_is_there_twice_is_damage(self):
        with self.assertRaisesRegex(store.Damaged, "is damaged"):
            store.table([("2030-01-01", *[1.0] * 7)] * 2)

    def test_a_lock_is_let_go_though_a_child_still_has_it(self):
        self.fill()
        held = []
        def kept(*args, real=os.open):
            held.append(os.dup(got := real(*args)))         # as a program forked meanwhile would
            return got
        with mock.patch.object(store.os, "open", kept):
            store.prices("SPY")
        self.addCleanup(lambda: [os.close(each) for each in held])
        self.assertTrue(held)
        with mock.patch.object(store, "WAIT", 0.05), store.turn(store.lock(truth())):
            pass

    def test_a_number_read_from_a_damaged_file_is_not_trusted(self):
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        self.fill(8)
        whole = truth().read_bytes()
        for find, put in ((b"CREATE TABLE fetch", b"\xc7REATE TABLE fetch"), (b"America/New_York", b"America/New\xc7York")):
            with self.subTest(put):
                self.assertTrue(find in whole)
                truth().write_bytes(whole.replace(find, put))
                store.restore(saved, NOW)
                self.assertGreater(self.save(made(60)), 9)
        truth().write_bytes(whole)          # now its last rows are lost, and only the index still has them
        con = sqlite3.connect(truth(), autocommit=True)
        con.execute("drop trigger fetch_no_delete")
        root = con.execute("select rootpage from sqlite_master where name = 'fetch_of'").fetchone()[0]
        size = con.execute("pragma page_size").fetchone()[0]
        con.close()
        spot = slice((root - 1) * size, root * size)
        index = truth().read_bytes()[spot]
        con = sqlite3.connect(truth(), autocommit=True)
        con.execute("delete from fetch where id > 5")
        con.close()
        left = bytearray(truth().read_bytes())
        left[spot] = index
        truth().write_bytes(left)
        store.lock(truth()).write_bytes(b"")
        for path in home().glob("argus.replaced-*"):
            path.unlink()
        with mock.patch.object(store, "seconds", return_value=5000):
            store.restore(saved, NOW)
        self.assertEqual(self.save(made(60)), 5001)

    def test_every_file_kept_counts_towards_the_next_number(self):
        """Whatever way a file came to hold less than was given out, what else is there says so."""
        self.fill()
        early, saved = truth().read_bytes(), store.backup(date(2030, 1, 1))
        self.fill(6)
        for folder, name in ((home() / "backups", "argus-2030-01-02.db"), (home() / "backups", "argus-2030-01-02.kept-2030-01-03-120000.db"),
                             (home(), "argus.replaced-2030-01-03-120000-2.db")):
            with self.subTest(name):
                full = truth().read_bytes()
                (folder / name).write_bytes(full)
                highest = self.sql("select max(id) from fetch")[0][0]
                truth().write_bytes(early)          # as if copied over by hand
                store.lock(truth()).write_bytes(b"")
                with mock.patch.object(store, "seconds", return_value=highest + 50):
                    store.restore(saved, NOW)
                self.assertEqual(self.save(made(60)), highest + 51)

    def test_losses_are_counted_in_downloads_not_numbers(self):
        self.fill()
        saved = store.backup(date(2030, 1, 1))
        truth().unlink()
        store.restore(saved, NOW)
        self.fill(2)
        store.backup(date(2030, 1, 2))
        full = truth().read_bytes()
        store.restore(saved, NOW)
        self.fill()         # a higher number than the last, on fewer downloads
        self.assertEqual(store.fetches(truth()), 2)
        (home() / "backups" / "argus-2030-01-02.db").write_bytes(full)
        self.refused("holds 2 downloads, but argus-2030-01-02.db has 3", lambda: store.backup(date(2030, 1, 3)))

    def test_a_set_aside_files_journal_is_left_alone(self):
        self.test_a_journal_left_behind_never_reaches_the_restored_file()
        journals = {path: path.read_bytes() for path in home().glob("*-journal")}
        self.assertEqual(len(journals), 2)
        store.restore(home() / "backups" / "argus-2030-01-01.db", NOW)
        self.assertEqual({path: path.read_bytes() for path in home().glob("*-journal")}, journals)

    def test_a_name_whose_journal_is_there_is_not_used(self):
        """SQLite would play that journal into what's moved there."""
        first = store.spare(truth(), "replaced", NOW)
        Path(f"{first}-journal").touch()
        self.assertNotEqual(store.spare(truth(), "replaced", NOW), first)

    def test_a_copy_never_lands_on_a_file_made_meanwhile(self):
        self.fill()
        mine = home() / "mine.db"
        for links in (True, False):         # some disks have no hard links
            def link(new, path, real=os.link):
                mine.write_text("mine")
                if links:
                    real(new, path)
                raise OSError(45, "Operation not supported")
            with self.subTest(links), mock.patch.object(store.os, "link", link), self.assertRaisesRegex(store.Damaged, "already exists"):
                store.copy(mine, NOW)
            self.assertEqual(mine.read_text(), "mine")
            mine.unlink()
        with mock.patch.object(store.os, "link", side_effect=OSError(45, "Operation not supported")):
            store.copy(mine, NOW)
        self.assertEqual(store.fetches(mine), 1)

    def test_what_a_killed_backup_left_is_cleared_a_day_later(self):
        self.fill()
        folder = home() / "backups"
        folder.mkdir()
        old, new = [".argus.abcd_123.tmp", ".argus.abcd_123.tmp-journal"], [".argus.wxyz_789.tmp"]
        others = [".argus.notes.tmp", "argus.abcd_123.tmp", ".argus.abcd_123.tmp.db"]
        for name in old + new + others:
            (folder / name).touch()
            if name not in new:
                os.utime(folder / name, (0, 0))
        store.backup(date(2030, 1, 1))
        self.assertEqual(self.names(), sorted([*new, *others, "argus-2030-01-01.db"]))

    def test_a_backups_folder_that_is_not_one(self):
        self.fill()
        folder = home() / "backups"
        for make in (folder.touch, lambda: folder.symlink_to(home() / "unplugged")):
            make()
            self.refused("backups should be a folder", lambda: store.backup(date(2030, 1, 1)))
            whole = truth().read_bytes()
            truth().unlink()
            self.refused("backups should be a folder", store.held)      # there may be backups, so it isn't started afresh
            truth().write_bytes(whole)
            folder.unlink()


if __name__ == "__main__":
    unittest.main()
