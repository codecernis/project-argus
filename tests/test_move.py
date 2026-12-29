import errno
import json
import multiprocessing
import os
import shutil
import signal
import sqlite3
import unittest
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from argus import attempt, collect, company, compare, daily, data, move, rates, store
from argus.files import command, home, truth, write_json
from tests import test_report
from tests.test_data import facts, made, put

DAY = datetime(2026, 3, 2, 9, 30, 15, 123456, tzinfo=timezone.utc)      # before today, or it would count as the future
NEW = multiprocessing.get_context("spawn")      # a fresh Python, with this test's own folder
FIGURES = {"date": "2026-02-27", "size": 5e9, "about": "Makes “things”.", "years": [{"end": "2025-09-30", "sales": 9e8, "pe": None}]}


def old_prices(ticker, frame, at=DAY, said=(), **changes):
    """As Argus wrote them before the store."""
    folder = home() / "tickers" / ticker
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / "prices.csv")
    write_json(folder / "info.json", facts() | {"checked": at.isoformat(), "said": list(said)} | changes)


def old_rates(currency, close, at=DAY):
    write_json(home() / f"rates/{currency}.json", {"checked": at.isoformat(), "dates": [str(d.date()) for d in close.index], "close": close.tolist()})


def old_figures(ticker, figures=FIGURES):
    write_json(home() / "tickers" / ticker / "facts.json", figures)


def old_home():
    """Two tickers, one of them a currency that was also converted, and one company's figures."""
    old_prices("SPY", awkward(), said=["A note."])
    old_prices("MYR=X", made(1390, seed=2), DAY - timedelta(days=9), kind="CURRENCY", currency="MYR", timezone="Europe/London")
    old_rates("MYR", made(seed=2).Close, DAY + timedelta(hours=1))
    old_rates("SGD", made(300, seed=3).Close / 80, DAY + timedelta(hours=2))
    old_figures("SPY")


def awkward():
    """Figures that are easily rounded or lost on the way."""
    frame = made()
    put(frame, 700, "Close", np.nan)
    put(frame, 900, "Dividends", 0.1 + 0.2)
    put(frame, 901, "Volume", 123456789012345.0)
    put(frame, 902, "Low", 1.2345678901234567e-7)
    return frame


def files():
    """Every old file, with its bytes and when it was changed."""
    return {path: (path.read_bytes(), path.stat().st_mtime_ns) for folder in ("tickers", "rates") for path in (home() / folder).rglob("*") if path.is_file()}


def die_moving(ticker):
    """Killed with some of the prices in the file."""
    real = store.add_rows

    def add_rows(con, which, *rest):
        con.execute("pragma cache_size=5")
        real(con, which, *rest)
        if which == ticker:
            os.kill(os.getpid(), signal.SIGKILL)
    with mock.patch.object(store, "add_rows", add_rows):
        store.latest("SPY")


def look(start, found):
    start.wait()
    found.put(len(store.prices("SPY")))


class Old(test_report.Home):
    def sql(self, text):
        con = sqlite3.connect(truth(), autocommit=True)
        try:
            return con.execute(text).fetchall()
        finally:
            con.close()

    def same(self, got, frame):
        pd.testing.assert_frame_equal(got, frame, check_exact=True, check_freq=False)

    def check(self, *lines):
        """What the command says, and how it ends."""
        self.said.clear()
        self.assertEqual((self.argus("data", "--check-move"), self.said), (1 if lines else 0, list(lines) or ["Everything matches."]))

    def moved(self):
        """What was fetched, in order."""
        return self.sql("select what, ticker from fetch order by id")


class Moving(Old):
    def test_everything_moves_with_its_own_date(self):
        old_home()
        self.same(store.prices("SPY"), awkward())
        self.same(store.prices("MYR=X"), made(1390, seed=2))
        self.assertEqual(store.closes("MYR=X").to_dict(), made(seed=2).Close.to_dict())
        self.assertEqual(store.closes("SGD=X").to_dict(), (made(300, seed=3).Close / 80).to_dict())
        fetch, form, reply = store.reply("SPY")
        self.assertEqual((fetch.at, form, reply), (datetime(2026, 2, 27, tzinfo=timezone.utc), "facts", FIGURES))
        spy, coin = store.latest("SPY"), store.latest("MYR=X")
        self.assertEqual((spy.at, spy.said, spy.name, spy.kind, spy.currency, spy.timezone), (DAY, ["A note."], *facts().values()))
        self.assertEqual((coin.at, coin.kind), (DAY - timedelta(days=9), "CURRENCY"))
        self.assertEqual([store.latest(t, "closes").at for t in ("MYR=X", "SGD=X")], [DAY + timedelta(hours=n) for n in (1, 2)])
        self.assertEqual(self.moved(), [("closes", "SGD=X"), ("prices", "MYR=X"), ("prices", "SPY"), ("reply", "SPY"), ("closes", "MYR=X")])
        self.check()

    def test_a_currencys_newest_download_is_its_newest(self):
        """Whichever of its rates and its prices that was, to the last digit."""
        whole, bare = made(seed=2), made(1405, seed=2).Close.iloc[5:]
        bare.iloc[1390] *= 1.01         # a correction
        bare.iloc[1391] *= 1 + 3e-8     # what the store would call rounding noise
        for hours, newest, older, order in ((1, bare, whole.Close, ["prices", "closes"]), (0, whole.Close, bare, ["closes", "prices"]), (-1, whole.Close, bare, ["closes", "prices"])):
            with self.subTest(hours):
                old_prices("MYR=X", whole, kind="CURRENCY")
                old_rates("MYR", bare, DAY + timedelta(hours=hours))
                self.assertEqual(store.closes("MYR=X").to_dict(), newest.combine_first(older).to_dict())
                self.same(store.prices("MYR=X"), whole)
                self.assertEqual([what for what, _ in self.moved()], order)
                self.check()
                truth().unlink()

    def test_old_files_are_not_touched(self):
        old_home()
        before = files()
        self.check()
        store.save_prices("SPY", made(), facts(), DAY + timedelta(days=1))
        self.assertEqual(files(), before)
        self.assertEqual(sorted(p.name for p in home().iterdir()), ["argus.db", "argus.db.lock", "rates", "tickers"])

    def test_one_damaged_ticker_does_not_stop_the_rest(self):
        old_home()
        for ticker in ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF"):
            old_prices(ticker, made())
        folder = home() / "tickers"
        (folder / "AAA/prices.csv").write_text("Date,Open\nx,1\n")
        (folder / "BBB/info.json").write_bytes(b"\xff\xfe{half")
        (folder / "CCC/prices.csv").unlink()
        (folder / "DDD/info.json").unlink()
        old_prices("EEE", pd.concat([made(), made().iloc[-1:]]))        # the same day twice
        (folder / "FFF/prices.csv").unlink()
        (folder / "FFF/prices.csv").mkdir()
        old_figures("AAA", [])
        old_figures("BBB")
        old_figures("CCC", {"size": 1})
        (home() / "rates/EUR.json").write_text("[]")
        (home() / "rates/GBP.json").write_text('{"checked": 3}')
        self.same(store.prices("SPY"), awkward())
        self.assertEqual(len(self.moved()), 6)
        self.assertEqual(store.reply("BBB")[2], FIGURES)
        self.check("EUR's old rates couldn't be read, so they weren't moved.", "GBP's old rates couldn't be read, so they weren't moved.",
                   *(f"{ticker}'s old prices couldn't be read, so they weren't moved." for ticker in ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")),
                   *(f"{ticker}'s old company figures couldn't be read, so they weren't moved." for ticker in ("AAA", "CCC")))

    def test_what_moved_is_sealed_too(self):
        old_home()
        self.same(store.prices("SPY"), awkward())
        con = sqlite3.connect(truth(), autocommit=True)
        self.addCleanup(con.close)
        con.execute("drop trigger price_no_update")
        con.execute("update price set close = close + 1e-9 where day = (select max(day) from price where ticker = 'SGD=X') and ticker in ('SPY', 'SGD=X')")
        for read in (lambda: store.closes("SGD=X"), lambda: store.prices("SPY")):
            with self.assertRaisesRegex(store.Damaged, "is damaged"):
                read()
        self.assertGreater(len(store.prices("MYR=X")), 0)

    def test_half_an_emoji_in_a_name_stops_nothing(self):
        for ticker in ("A", "ODD", "Z"):
            old_prices(ticker, made(), **{"name": "Odd \ud83d", "said": ["A \ud83d note."]} if ticker == "ODD" else {})
        self.assertEqual(move.check(home()) if store.latest("A") else None, [])
        self.assertEqual([row["ticker"] for row in store.held()], ["A", "ODD", "Z"])
        self.assertEqual((store.latest("ODD").name, store.latest("ODD").said), ("Odd ?", ["A ? note."]))

    def test_a_surprise_in_one_ticker_leaves_none_of_it(self):
        old_home()
        old_prices("AAA", made())
        real = store.add_rows
        for error in (OverflowError("too big"), sqlite3.IntegrityError("no"), sqlite3.ProgrammingError("no")):
            def add_rows(con, ticker, fetch, frame):
                real(con, ticker, fetch, frame.iloc[:700])
                if ticker == "AAA":
                    raise error
                real(con, ticker, fetch, frame.iloc[700:])
            with self.subTest(error), mock.patch.object(store, "add_rows", add_rows):
                self.same(store.prices("SPY"), awkward())
            self.assertEqual((store.latest("AAA"), len(store.prices("AAA")), len(self.moved())), (None, 0, 5))
            self.assertEqual(self.sql("select count(*) from price where ticker = 'AAA'"), [(0,)])
            self.check("AAA's old prices weren't moved.")
            truth().unlink()

    def stops(self, words):
        """The move ends in one plain sentence for every way in, and nothing is kept."""
        before = files()
        for use in (lambda: store.latest("SPY"), lambda: store.save_prices("QQQ", made(), facts(), DAY)):
            with self.assertRaisesRegex(store.Damaged, words) as caught:
                use()
            self.assertEqual(str(caught.exception).count(". "), 0)
        self.assertEqual(self.argus("remove", "SPY"), 1)
        self.assertRegex(self.said[-1], words)
        self.assertEqual(self.argus("data", "--check-move"), 1)
        self.assertRegex(self.said[-1], words)
        self.assertEqual(files(), before)
        self.assertEqual(self.sql("select name from sqlite_master"), [])

    def test_a_full_disk_stops_it_all(self):
        old_home()

        class Small(sqlite3.Connection):
            def __init__(self, *args, **kw):
                super().__init__(*args, **kw)
                self.execute("pragma max_page_count=40")
        with mock.patch.object(store.sqlite3, "connect", partial(sqlite3.connect, factory=Small)):
            self.stops("^The disk is full, so nothing was saved.$")
        self.same(store.prices("SPY"), awkward())
        self.check()

    def test_no_permission_stops_it_all(self):
        old_home()
        real, listdir = Path.read_text, os.listdir

        def barred(path, *args, **kw):
            if path.name == "info.json" and path.parent.name == "SPY":
                raise PermissionError(13, "Permission denied", str(path))
            return real(path, *args, **kw)
        with mock.patch.object(Path, "read_text", barred):          # root never sees the real thing
            self.stops("^Argus couldn't open .*SPY/info.json, so check its permissions and try again.$")

        def hidden(path):
            if Path(path).name == "tickers":
                raise PermissionError(13, "Permission denied")
            return listdir(path)
        with mock.patch.object(move.os, "listdir", hidden), self.assertRaisesRegex(store.Damaged, "tickers, so check its permissions"):
            store.latest("SPY")
        self.same(store.prices("SPY"), awkward())

    def failing(self, error, name="prices.csv"):
        """One of SPY's files can't be read, for this reason."""
        real, read_csv = Path.read_text, pd.read_csv

        def reading(real):
            def read(path, *args, **kw):
                if Path(path).parts[-2:] == ("SPY", name):
                    raise error
                return real(path, *args, **kw)
            return read
        return mock.patch.multiple(Path, read_text=reading(real)), mock.patch.object(pd, "read_csv", reading(read_csv))

    def test_a_fault_that_can_pass_stops_it_all(self):
        old_home()
        for code in (errno.EMFILE, errno.ENOSPC, errno.ETIMEDOUT, errno.EDEADLK, errno.EAGAIN):
            for name in ("prices.csv", "info.json", "facts.json"):
                text, csv = self.failing(OSError(code, os.strerror(code), f"SPY/{name}"), name)
                with self.subTest(errno.errorcode[code], name=name), text, csv:
                    self.stops(f"^Argus couldn't read SPY/{name} .*, so try again soon.$")
        text, csv = self.failing(MemoryError())
        with text, csv:
            self.stops("^Argus ran out of memory, so try again soon.$")
        with mock.patch.object(store, "add_rows", side_effect=MemoryError):
            self.stops("^Argus ran out of memory, so try again soon.$")
        self.same(store.prices("SPY"), awkward())
        self.check()

    def test_a_bad_file_or_folder_blocks_no_other(self):
        listdir = os.listdir

        def bad(path):
            if Path(path).name == "SPY":
                raise OSError(errno.EIO, "Input/output error")
            return listdir(path)
        for code in (errno.EIO, errno.ELOOP):
            old_home()
            text, csv = self.failing(OSError(code, os.strerror(code)))
            with self.subTest(errno.errorcode[code]), text, csv:
                self.assertEqual(len(store.prices("MYR=X")), 1390)
                self.assertIsNone(store.latest("SPY"))
                self.check("SPY's old prices couldn't be read, so they weren't moved.")
            truth().unlink()
        (home() / "tickers/LOOP").symlink_to(home() / "tickers/LOOP")
        text, csv = self.failing(OSError(errno.EIO, "Input/output error"))
        with text, csv, mock.patch.object(move.os, "listdir", bad):
            self.check("LOOP's old prices couldn't be read, so they weren't moved.", "SPY's old prices couldn't be read, so they weren't moved.",
                       "LOOP's old company figures couldn't be read, so they weren't moved.")
        truth().unlink()

        def worse(path):
            if Path(path).name == "tickers":
                raise OSError(errno.EIO, "Input/output error", str(path))
            return listdir(path)
        with mock.patch.object(move.os, "listdir", worse), self.assertRaisesRegex(store.Damaged, "couldn't read .*tickers"):
            store.latest("SPY")         # nothing is known of any ticker, so none can be named

    def test_files_argus_never_wrote_are_not_taken(self):
        ends = {"CUT": lambda text: text[:-9], "MORE": lambda text: "\n".join(line + ",1" for line in text.splitlines()) + "\n",
                "LESS": lambda text: "\n".join(line.rsplit(",", 1)[0] for line in text.splitlines()) + "\n"}
        for ticker, change in ends.items():
            old_prices(ticker, made())
            path = home() / "tickers" / ticker / "prices.csv"
            path.write_text(change(path.read_text()))
        for field in ("name", "kind", "currency", "timezone", "checked", "said"):
            old_prices(f"NO{field.upper()}", made())
            path = home() / f"tickers/NO{field.upper()}/info.json"
            path.write_text(json.dumps({key: value for key, value in json.loads(path.read_text()).items() if key != field}))
        old_prices("SPY", awkward())
        self.same(store.prices("SPY"), awkward())
        self.assertEqual(self.moved(), [("prices", "SPY")])
        self.check(*(f"{ticker}'s old prices couldn't be read, so they weren't moved."
                     for ticker in sorted([*ends, "NONAME", "NOKIND", "NOCURRENCY", "NOTIMEZONE", "NOCHECKED", "NOSAID"])))

    def test_killed_while_moving_starts_again(self):
        old_home()
        for ticker in ("MYR=X", "SPY"):
            child = NEW.Process(target=die_moving, args=(ticker,))
            child.start()
            child.join()
            self.assertEqual(child.exitcode, -signal.SIGKILL)
            self.assertGreater(truth().stat().st_size, 0)
        self.assertEqual(self.sql("select name from sqlite_master"), [])
        self.same(store.prices("SPY"), awkward())
        self.assertEqual(len(self.moved()), 5)
        self.check()

    def test_programs_at_the_same_moment_move_it_once(self):
        old_home()
        start, found = NEW.Barrier(4), NEW.Queue()
        children = [NEW.Process(target=look, args=(start, found)) for _ in range(4)]
        for child in children:
            child.start()
        self.assertEqual([found.get(timeout=60) for _ in children], [1400] * 4)
        for child in children:
            child.join()
        self.assertEqual(len(self.moved()), 5)

    def test_a_home_with_nothing_moves_nothing(self):
        for name in ("rates", "tickers/SPY", "tickers/.hidden"):
            (home() / name).mkdir(parents=True)
        for name in ("tickers/index.json", "tickers/SPY/result.json", "tickers/.DS_Store", "tickers/.hidden/prices.csv", "rates/.MYR.json.abc.tmp"):
            (home() / name).write_text("{}")
        self.check()
        self.assertIsNone(store.latest("SPY"))
        self.assertFalse(truth().exists())
        store.save_prices("SPY", made(), facts(), DAY)
        self.assertEqual(self.moved(), [("prices", "SPY")])
        self.check()

    def test_any_first_use_moves_it(self):
        old_home()
        new = DAY + timedelta(days=1)
        uses = {"reading": lambda: self.same(store.prices("SPY"), awkward()), "held": lambda: self.assertEqual(len(store.held()), 2),
                "a reply": lambda: self.assertEqual(store.reply("SPY")[2], FIGURES),
                "figures": lambda: self.assertEqual(company.get("SPY", "EQUITY", made()), FIGURES),
                "saving prices": lambda: store.save_prices("QQQ", made(), facts(), new), "saving closes": lambda: store.save_closes("EUR=X", made().Close, facts(), new),
                "saving a reply": lambda: store.save_reply("QQQ", {}, new)}
        for name, use in uses.items():
            with self.subTest(name):
                use()
                self.assertEqual(len(self.moved()), 6 if name.startswith("saving") else 5)
                self.check()
                truth().unlink()

    def test_an_empty_file_left_by_a_stopped_save_is_no_reason_not_to(self):
        old_home()
        truth().touch()
        self.same(store.prices("SPY"), awkward())

    def test_a_refused_save_does_not_undo_it(self):
        old_home()
        with self.assertRaises(store.Late):
            store.save_prices("SPY", made(60), facts(), DAY - timedelta(days=1))
        self.assertEqual(len(self.moved()), 5)
        self.check()

    def test_only_the_homes_own_file_takes_them(self):
        old_home()
        with mock.patch.dict(os.environ, ARGUS_STORE=str(home() / "other.db")):
            self.assertIsNone(store.latest("SPY"))
            self.assertFalse(truth().exists())
            store.save_prices("QQQ", made(), facts(), DAY)
            self.assertEqual(self.moved(), [("prices", "QQQ")])
            self.check(f"The old files weren't moved into {truth()}, so there's nothing to compare.")
        self.assertEqual(len(store.prices("SPY")), 1400)
        self.check()

    def test_the_homes_own_file_by_another_name_takes_them(self):
        """Or it would be made without them, and they'd never move."""
        old_home()
        with mock.patch.dict(os.environ, ARGUS_STORE=str(home() / "rates" / ".." / "argus.db")):
            self.same(store.prices("SPY"), awkward())

    def test_a_time_without_a_zone_is_utc(self):
        old_prices("SPY", made(), DAY.replace(tzinfo=None))
        old_rates("MYR", made().Close, DAY.replace(tzinfo=None))
        self.assertEqual((store.latest("SPY").at, store.latest("MYR=X", "closes").at), (DAY, DAY))
        self.check()

    def test_a_time_with_another_zone_is_the_same_moment(self):
        old_prices("SPY", made(), DAY.astimezone(timezone(timedelta(hours=8))))
        self.assertEqual(store.latest("SPY").at, DAY)
        self.check()

    def test_a_time_in_the_future_becomes_now(self):
        old_prices("SPY", made(), datetime(2099, 5, 3, 14, 5, tzinfo=timezone.utc))
        old_prices("QQQ", made())
        before = datetime.now(timezone.utc)
        at = store.latest("SPY").at
        self.assertTrue(before <= at <= datetime.now(timezone.utc))
        store.save_prices("SPY", made(), facts(), datetime.now(timezone.utc))       # so a new download isn't refused
        self.check(f"SPY's old prices are dated 3 May 2099 14:05 UTC, but are held as from {data.day(at)} {at:%H:%M} UTC.")


class Checking(Old):
    def test_it_still_works_weeks_later(self):
        old_home()
        store.latest("SPY")
        later = DAY + timedelta(days=30)
        store.save_prices("SPY", made(1420) * 1.5, facts() | {"name": "New Name"}, later)
        store.save_prices("MYR=X", made(1420, seed=5), facts(), later)
        store.save_closes("SGD=X", made(320).Close, facts(), later)
        store.save_closes("MYR=X", made(320).Close, facts(), later)
        store.save_reply("SPY", {"info": {}}, later)
        self.check()

    def test_a_ticker_removed_since_is_no_difference(self):
        old_home()
        old_prices("AAA", made())
        self.assertEqual(self.argus("remove", "SPY"), 0)
        self.check()

    def test_each_difference_is_said(self):
        old_home()
        old_prices("AAA", made())
        old_prices("BBB", made())
        store.latest("SPY")
        frame = awkward()
        put(frame, 3, "High", 1.0)
        old_prices("SPY", frame.drop(frame.index[[7, 8]]), said=["A note."])
        old_prices("AAA", made(), said=["Another."])
        (home() / "tickers/BBB/prices.csv").write_text("")
        old_prices("CCC", made())
        old_rates("SGD", made(300, seed=3).Close / 80 + np.eye(300)[4] * 1e-9, DAY + timedelta(hours=2))
        old_figures("SPY", FIGURES | {"size": 1.0})
        self.check("SGD's old rates differ from those held on 1 day.", "AAA's old name, kind, currency, time zone or notes differ from those held.",
                   "BBB's old prices can't be read any more, so they weren't compared.", "CCC's old prices weren't moved.",
                   "SPY's old prices differ from those held on 3 days.", "SPY's old company figures differ from those held.")

    def test_a_folder_that_is_not_a_ticker_is_said(self):
        old_home()
        shutil.copytree(home() / "tickers/SPY", home() / "tickers/SPY copy")
        self.check("SPY copy's old prices couldn't be read, so they weren't moved.", "SPY copy's old company figures couldn't be read, so they weren't moved.")
        self.assertEqual(len(self.moved()), 5)


class Collecting(Old):
    def collect(self, sent, *tickers):
        """Collect them, and give what was downloaded."""
        asked = []

        def download(ticker):
            self.assertEqual(self.moved()[:5], [("closes", "SGD=X"), ("prices", "MYR=X"), ("prices", "SPY"), ("reply", "SPY"), ("closes", "MYR=X")])
            asked.append(ticker)
            return sent.copy(), facts("INDEX")
        collect.queue(tickers)
        collect.run(download, company.nothing, None, lambda seconds: None, self.said.append)
        return asked

    def test_old_prices_move_first_and_are_compared_with_new_ones(self):
        new = awkward()
        new.iloc[10:13, new.columns.get_loc("Close")] *= 1.02
        for sent, note, held in ((new, "Yahoo has changed 3 old closing prices, and the new ones are used.", new), (awkward().iloc[5:], "Yahoo sent fewer days than before", awkward())):
            with self.subTest(note):
                old_home()
                self.assertEqual(self.collect(sent, "SPY"), ["SPY"])
                fetch = store.latest("SPY")
                self.assertEqual([job.state for job in store.jobs()], ["done"])
                self.assertGreater(fetch.at, DAY)
                self.assertIn(note, fetch.said[0])
                self.same(store.prices("SPY"), held)
                self.same(store.prices("SPY", store.moved_upto()), awkward())
                self.check()
                truth().unlink()

    def test_moved_tickers_are_counted_and_collected(self):
        old_home()
        old_prices("ZZZ", made())
        write_json(home() / "tickers/ZZZ/result.json", {"format": 1, "ticker": "ZZZ", "name": "Z", "through": "2026-02-27", "years": 6.0, "short": True, "strategies": []})
        self.said.clear()
        with mock.patch.object(daily, "status", lambda: None):          # test_daily has that
            self.assertEqual(self.argus("data"), 0)
        self.assertRegex(self.said[0], "^Prices for 3 tickers, in ")
        self.assertEqual(self.said[1:], ["Newest download: ZZZ, 2 March 2026. Oldest: MYR=X, 21 February 2026.", "No backup yet. To make one: " + command("backup")])
        truth().unlink()
        with mock.patch.object(collect.search, "find", side_effect=ConnectionError("no network")), mock.patch.object(collect.search, "quiet"):
            collect.queue_all(lambda seconds: None, self.said.append)
        queued = {job.ticker for job in store.jobs("waiting")}
        self.assertEqual((len(queued), "ZZZ" in queued), (56, True))
        self.assertEqual(len(store.prices("ZZZ")), 1400)

    def test_checking_the_move_and_collecting_are_asked_for_apart(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            self.argus("data", "--check-move", "--collect", "SPY")


class Removing(Old):
    def test_what_never_moved_is_left(self):
        for ticker in ("AAA", "BBB", "CCC", "DDD"):
            self.argus("run", ticker)
            old_prices(ticker, made())
            old_figures(ticker)
        truth().unlink()
        for name in ("AAA/prices.csv", "BBB/facts.json", "CCC/info.json", "CCC/facts.json"):
            (home() / "tickers" / name).write_text("{half")
        (home() / "tickers/DDD/info.json").unlink()
        kept = {"AAA": ["info.json", "prices.csv"], "BBB": ["facts.json"], "CCC": ["facts.json", "info.json", "prices.csv"], "DDD": ["prices.csv"]}
        words = {"AAA": "info.json and prices.csv", "BBB": "facts.json", "CCC": "facts.json, info.json and prices.csv", "DDD": "prices.csv"}
        before = files()
        self.said.clear()
        self.argus("data", "--check-move")
        named = list(self.said)
        for ticker, names in kept.items():
            with self.subTest(ticker):
                self.said.clear()
                self.assertEqual((self.argus("remove", ticker), self.said), (0, [f"Removed {ticker}, but kept old files that aren't in Argus's data: {words[ticker]}."]))
                self.assertEqual({path.name: path.read_bytes() for path in (home() / "tickers" / ticker).iterdir()},
                                 {name: before[home() / "tickers" / ticker / name][0] for name in names})
                self.assertNotIn(ticker, [t["ticker"] for t in self.read("index.json")["tickers"]])
                self.argus("list")
                self.assertNotIn(ticker, " ".join(self.said[1:]))
                self.assertIsNone(compare.Books().get(ticker))
                self.assertEqual(self.argus("remove", ticker), 1)
                self.assertEqual(self.said[-1], f"{ticker} hasn't been tested.")
        self.check(*named)

    def test_what_was_written_since_is_left(self):
        """As by an older Argus that's still running."""
        def prices():
            old_prices("SPY", made(1405), DAY + timedelta(days=5))

        def figures():
            old_figures("SPY", FIGURES | {"size": 1.0})

        def notes():
            old_prices("SPY", awkward(), said=["Another."])

        def cut():
            (home() / "tickers/SPY/facts.json").write_text("{half")
        for change, kept in ((prices, ["info.json", "prices.csv"]), (figures, ["facts.json"]), (notes, ["info.json", "prices.csv"]), (cut, ["facts.json"])):
            with self.subTest(change.__name__):
                old_home()
                (home() / "tickers/SPY/result.json").write_text("{}")
                store.latest("SPY")
                change()
                before = files()
                self.assertEqual(self.argus("remove", "SPY"), 0)
                self.assertEqual(self.said[-1], f"Removed SPY, but kept old files that aren't in Argus's data: {' and '.join(kept)}.")
                left = {path: held for path, held in files().items() if path.parent.name == "SPY"}
                self.assertEqual(left, {path: before[path] for path in (home() / "tickers/SPY" / name for name in kept)})
                truth().unlink()
                shutil.rmtree(home() / "tickers/SPY")

    def test_a_time_that_was_put_right_keeps_nothing(self):
        old_prices("SPY", made(), datetime(2099, 5, 3, tzinfo=timezone.utc))
        self.assertEqual((self.argus("remove", "SPY"), self.said), (0, ["Removed SPY."]))
        self.assertFalse((home() / "tickers/SPY").exists())

    def test_a_folder_in_lower_case_is_left_on_a_disk_that_ignores_case(self):
        old_prices("spy", made())
        (home() / "tickers/spy/result.json").write_text("{}")
        with mock.patch.object(data, "folder", lambda ticker: home() / "tickers" / ticker.lower()):       # as a Mac finds it
            self.assertEqual(self.argus("remove", "SPY"), 0)
        self.assertEqual(sorted(path.name for path in (home() / "tickers/spy").iterdir()), ["info.json", "prices.csv"])

    def test_a_hidden_file_does_not_look_like_a_test(self):
        old_prices("SPY", made())
        for name in ("info.json", ".DS_Store"):
            (home() / "tickers/SPY" / name).write_text("{half")
        self.assertEqual((self.argus("remove", "SPY"), self.said), (1, ["SPY hasn't been tested."]))
        self.assertEqual(len(files()), 3)

    def test_one_tested_again_since_still_keeps_them(self):
        old_prices("AAA", made())
        (home() / "tickers/AAA/info.json").write_text("{half")
        self.check("AAA's old prices couldn't be read, so they weren't moved.")
        self.argus("run", "AAA")
        self.assertEqual(self.argus("remove", "AAA"), 0)
        self.assertEqual(sorted(path.name for path in (home() / "tickers/AAA").iterdir()), ["info.json", "prices.csv"])
        self.check("AAA's old prices couldn't be read, so they weren't moved.")
        self.assertEqual(self.argus("run", "AAA"), 0)
        self.assertEqual([t["ticker"] for t in self.read("index.json")["tickers"]], ["AAA"])

    def test_the_old_prices_move_first(self):
        old_home()
        self.assertEqual(self.argus("remove", "SPY"), 0)
        self.assertFalse((home() / "tickers/SPY").exists())
        self.same(store.prices("SPY"), awkward())

    def test_refused_when_they_cannot_go_in(self):
        old_home()
        (home() / "tickers/NEW").mkdir()
        before = files()
        with mock.patch.dict(os.environ, ARGUS_STORE=str(home() / "other.db")):
            self.assertEqual(self.argus("remove", "SPY"), 1)
            self.assertRegex(self.said[-1], "^SPY's old files haven't been moved into .*other.db, so it wasn't removed.$")
            self.assertEqual(self.argus("remove", "NEW"), 0)
        self.assertEqual(files().keys(), before.keys() | {home() / "tickers/index.json"})


class Before(Old):
    """A home made before the store, results and all, used with the network down."""
    def setUp(self):
        super().setUp()
        feeds = {"AAA": made(1600), "BBB": made(1600, seed=2)}
        for ticker, frame in feeds.items():
            self.argus("run", ticker, download=lambda _, frame=frame, ticker=ticker: (frame.copy(), facts() | {"currency": "MYR" if ticker == "BBB" else "USD"}))
            old_prices(ticker, frame, currency="MYR" if ticker == "BBB" else "USD")
            path = home() / f"tickers/{ticker}/result.json"
            write_json(path, {key: value for key, value in json.loads(path.read_text()).items() if key != "data"})      # they named no version then
        truth().unlink()
        old_rates("MYR", made(1600, seed=4).Close / 25)
        self.said.clear()

    def test_compare_answers_as_it_did_after_a_corrected_rate(self):
        close = made(1600, seed=4) / 25
        old_prices("MYR=X", close, DAY - timedelta(days=5), kind="CURRENCY", currency="MYR", timezone="Europe/London")
        right = close.Close.copy()
        right.iloc[-30] *= 1.01         # Yahoo put it right after the currency was tested
        old_rates("MYR", right)

        class Files(rates.Rates):
            """The rates as Argus read them before the store, offline."""
            def per_dollar(self, currency, now):
                self.failed[currency] = now
                return rates.tidy(right)
        for currency in ("MYR", "USD"):
            for name in compare.RANGES:
                was, now = (compare.answer({"tickers": ["AAA", "BBB"], "currency": currency, "range": name}, compare.Books(), kind(data.saved_only))
                            for kind in (Files, rates.Rates))
                self.assertIsNone(was["trouble"])
                self.assertEqual(now, was)
        self.check()

    def sliders(self, *kept):
        """What they answer for each result, from one place that stays open, or afresh."""
        return [attempt.answer({"ticker": ticker, "through": self.read(f"{ticker}/result.json")["through"], **more}, *kept or [attempt.Prices()])
                for ticker in ("AAA", "BBB") for more in ({"years": 2}, {"strategy": "momentum", "values": [63]})]

    def test_sliders_answer_from_the_old_prices_after_a_new_day(self):
        kept, was = attempt.Prices(), self.sliders()
        self.assertEqual([got["trouble"] for got in was], [None] * 4)
        self.sliders(kept)
        for ticker, seed in (("AAA", 1), ("BBB", 2)):
            store.save_prices(ticker, made(1601, seed=seed), facts(), DAY + timedelta(days=9))
        self.assertEqual((self.sliders(), self.sliders(kept)), (was, was))

    def test_sliders_answer_from_the_old_prices_after_an_old_one_is_corrected(self):
        """The days are the same, so nothing would show that the figures were another's."""
        kept, was = attempt.Prices(), self.sliders()
        self.sliders(kept)
        for ticker, seed in (("AAA", 1), ("BBB", 2)):
            frame = made(1600, seed=seed)
            frame.iloc[-300, :4] *= 1.02
            store.save_prices(ticker, frame, facts(), DAY + timedelta(days=9))
        self.assertEqual((self.sliders(), self.sliders(kept)), (was, was))

    def test_a_result_from_before_still_opens(self):
        self.assertEqual(self.argus("list"), 0)
        self.assertEqual([line.split()[0] for line in self.said[:2]], ["AAA", "BBB"])
        through = self.read("AAA/result.json")["through"]
        tried = attempt.answer({"ticker": "AAA", "through": through, "years": 2}, attempt.Prices())
        self.assertIsNone(tried["trouble"])
        got = compare.answer({"tickers": ["AAA", "BBB"], "currency": "MYR", "range": "1Y"}, compare.Books(), rates.Rates(data.saved_only))
        self.assertIsNone(got["trouble"])
        self.assertEqual(self.argus("run", "AAA", download=data.saved_only), 0)
        self.assertIn("Couldn't reach Yahoo, so this uses the prices saved on 2 March 2026.", self.said)
        self.check()


if __name__ == "__main__":
    unittest.main()
