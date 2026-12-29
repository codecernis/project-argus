import fcntl
import multiprocessing
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pandas as pd

from argus import basket, cli, collect, company, daily, data, report, search, store
from argus.files import command, home, truth
from tests import test_data, test_report
from tests.test_data import LATER, NOW, facts, made, put

NEW = multiprocessing.get_context("spawn")      # a fresh Python, with this test's own folder
TEN = [f"T{n}" for n in range(10)]
REPLY = {"info": {"currency": "USD", "quoteType": "EQUITY"}, "years": []}


class Yahoo:
    """Pretend Yahoo. Each ticker's answers are used in turn, and the last one again and again."""
    def __init__(self, kind="FUTURE", **answers):
        self.kind, self.answers, self.asked, self.figured = kind, {k: v if isinstance(v, list) else [v] for k, v in answers.items()}, [], []

    def __call__(self, ticker):
        self.asked.append(ticker)
        turns = self.answers.get(ticker, [made()])
        got = turns.pop(0) if len(turns) > 1 else turns[0]
        if isinstance(got, Exception):
            raise got
        return got if isinstance(got, tuple) else (got.copy(), facts(self.kind))

    def figures(self, ticker):
        self.figured.append(ticker)
        return REPLY


def collector(log, deadly):
    """Killed as it starts its fourth download, or once its third is saved but not yet ticked off."""
    def download(ticker):
        with open(log, "a") as file:
            file.write(f"{ticker}\n")
        with open(log) as file:
            if deadly == "downloading" and len(file.readlines()) == 4:
                os.kill(os.getpid(), signal.SIGKILL)
        return made(), facts("FUTURE")

    def finish(ticker, *rest, real=store.finish):
        if deadly == "saved" and ticker == "T2":
            os.kill(os.getpid(), signal.SIGKILL)
        real(ticker, *rest)
    with mock.patch.object(store, "finish", finish):
        collect.run(download, company.nothing, NOW, lambda seconds: None, lambda text: None)


class Home(test_data.Home):
    def setUp(self):
        super().setUp()
        self.slept, self.said = [], []

    def run_all(self, yahoo, now=NOW):
        return collect.run(yahoo, yahoo.figures, now, self.slept.append, self.said.append)

    def collect(self, yahoo, *tickers, now=NOW):
        collect.queue(tickers)
        return self.run_all(yahoo, now)

    def job(self, ticker, what="prices"):
        return next((job for job in store.jobs() if (job.ticker, job.what) == (ticker, what)), None)

    def counts(self, done=0, failed=0, waiting=0):
        return {"done": done, "failed": failed, "waiting": waiting}


class Basket(unittest.TestCase):
    def test_the_basket_is_48_with_16_reserved(self):
        kinds = {"Shares": 0, "Foreign": 0, "Commodities": 0, "Funds": 0, "Crypto": 0, "Currencies": 0}
        self.assertEqual((len(basket.OPEN), len(basket.RESERVED), len(basket.CONTEXT)), (32, 16, 7))
        everything = [*basket.OPEN, *basket.RESERVED, *basket.CONTEXT]
        self.assertEqual(len(set(everything)), 55)
        self.assertEqual([data.clean(t) for t in everything], everything)
        for ticker in everything[:48]:
            kinds["Currencies" if ticker.endswith("=X") else "Crypto" if ticker.endswith("-USD") else "Foreign" if "." in ticker
                  else "Commodities" if ticker in "GLD USO DBC UNG DBA SLV CPER PPLT".split()
                  else "Funds" if ticker in "SPY QQQ EEM TLT VNQ IWM EFA LQD".split() else "Shares"] += 1
        self.assertEqual(set(kinds.values()), {8})


class Queue(Home):
    def test_the_same_ticker_waits_once(self):
        collect.queue([" spy ", "SPY", "GLD"])
        collect.queue(["SPY"])
        self.assertEqual([(j.ticker, j.what, j.state) for j in store.jobs()], [("GLD", "prices", "waiting"), ("SPY", "prices", "waiting")])

    def test_one_bad_ticker_queues_none(self):
        with self.assertRaisesRegex(data.NoData, "isn't a ticker"):
            collect.queue(["SPY", "../x"])
        with self.assertRaises(ValueError):
            collect.queue(["SPY"], "closes")
        self.assertEqual(store.jobs(), [])

    def test_a_failed_one_waits_again(self):
        self.collect(Yahoo(BAD=data.unknown("BAD")), "BAD")
        self.assertEqual((self.job("BAD").state, self.job("BAD").tried), ("failed", NOW))
        collect.queue(["BAD"])
        self.assertEqual((self.job("BAD").state, self.job("BAD").said, self.job("BAD").tried), ("waiting", None, NOW))


class Run(Home):
    def test_it_collects_slowly(self):
        yahoo = Yahoo()
        self.assertEqual(self.collect(yahoo, *TEN), self.counts(done=10))
        self.assertEqual((yahoo.asked, self.slept), (TEN, [2] * 9))
        self.assertEqual([len(store.prices(t)) for t in TEN], [1400] * 10)

    def test_it_carries_on_after_being_stopped(self):
        for deadly, begun in (("downloading", TEN[:4]), ("saved", TEN[:3])):
            with self.subTest(deadly), tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, ARGUS_HOME=folder):
                collect.queue(TEN)
                log = os.path.join(folder, "log")
                process = NEW.Process(target=collector, args=(log, deadly))
                process.start()
                process.join()
                self.assertEqual(process.exitcode, -signal.SIGKILL)
                with open(log) as file:
                    self.assertEqual(file.read().split(), begun)
                done = 3 if deadly == "downloading" else 2
                self.assertEqual({j.ticker for j in store.jobs("done")}, set(TEN[:done]))
                yahoo = Yahoo()
                self.assertEqual(self.run_all(yahoo, NOW + timedelta(hours=1)), self.counts(done=10 - done))
                self.assertEqual(yahoo.asked, TEN[4:] + ["T3"] if deadly == "downloading" else TEN[3:])         # the one it stopped on goes last
                self.assertEqual([len(store.prices(t)) for t in TEN], [1400] * 10)

    def test_it_waits_when_told_to_slow_down(self):
        yahoo = Yahoo(A=data.Busy("slow down"))
        self.assertEqual(self.collect(yahoo, "A", "B"), self.counts(waiting=2))
        self.assertEqual((self.slept, yahoo.asked), ([60, 300, 1800], ["A"] * 4))

    def test_it_carries_on_once_the_wait_is_over(self):
        yahoo = Yahoo(A=[data.Busy("slow down"), made()])
        self.assertEqual(self.collect(yahoo, "A", "B"), self.counts(done=2))
        self.assertEqual((self.slept, yahoo.asked), ([60, 2], ["A", "A", "B"]))

    def test_no_network_stops_early(self):
        yahoo = Yahoo(**dict.fromkeys(TEN, data.Offline("no network")))
        self.assertEqual(self.collect(yahoo, *TEN), self.counts(waiting=10))
        self.assertEqual(yahoo.asked, TEN[:3])
        self.assertIn("network", self.said[-1])

    def test_one_that_cannot_be_reached_is_left_for_next_time(self):
        lost = data.Offline("no network")
        yahoo = Yahoo(T0=lost, T1=lost, T3=lost, T4=lost)
        self.assertEqual(self.collect(yahoo, *TEN), self.counts(done=6, waiting=4))
        self.assertEqual(yahoo.asked, TEN)

    def test_lost_connections_are_counted_again_after_a_slow_down(self):
        lost = data.Offline("no network")
        yahoo = Yahoo(A=lost, B=lost, C=[data.Busy("slow down"), lost], D=lost)
        self.assertEqual(self.collect(yahoo, "A", "B", "C", "D", "E"), self.counts(done=1, waiting=4))
        self.assertEqual(yahoo.asked, ["A", "B", "C", "C", "D", "E"])

    def test_lost_ones_go_behind_the_untried(self):
        yahoo = Yahoo(**dict.fromkeys(TEN[:3], data.Offline("no network")))
        self.collect(yahoo, *TEN)
        self.assertEqual([j.ticker for j in store.jobs()], TEN[3:] + TEN[:3])
        self.assertEqual(self.collect(yahoo, *TEN, now=LATER), self.counts(done=7, waiting=3))
        self.assertEqual(yahoo.asked, TEN[:3] + TEN[3:] + TEN[:3])

    def test_runs_cut_off_early_take_turns(self):
        names = [f"T{n:02}" for n in range(60)]
        dead = {"T10", "T11", "T12"}
        for by_name in (True, False):
            with self.subTest(by_name=by_name), tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, ARGUS_HOME=folder):
                got = {name: [] for name in names}
                for day in range(8):
                    now, left = NOW + timedelta(days=day), [45]

                    def download(ticker):
                        left[0] -= 1
                        if left[0] < 0 or ticker in dead:
                            raise data.Offline("no network")
                        got[ticker].append(day)
                        return made(3), facts("FUTURE")
                    if by_name:
                        collect.queue(names)
                    else:
                        store.queue(names, "prices", now)
                    collect.run(download, company.nothing, now, lambda seconds: None, lambda text: None)
                for name in set(names) - dead:
                    days = [-1, *got[name], 8]
                    self.assertLessEqual(max(b - a for a, b in zip(days, days[1:])), 3, name)

    def test_one_queued_by_name_goes_to_the_front(self):
        store.queue(["A", "B", "C"], "prices", NOW)
        self.run_all(Yahoo())
        store.queue(["A", "B", "C", "D"], "prices", LATER)
        collect.queue(["C"])
        yahoo = Yahoo(C=data.Offline("no network"))
        self.run_all(yahoo, LATER)
        self.assertEqual(yahoo.asked, ["C", "D", "A", "B"])
        self.assertEqual(self.run_all(yahoo, LATER), self.counts(waiting=1))

    def test_names_and_the_rest_take_turns(self):
        store.queue(["A", "B", "C"], "prices", NOW)
        collect.queue(["X", "Y", "Z", "ZZ"])
        yahoo = Yahoo()
        self.run_all(yahoo)
        self.assertEqual(yahoo.asked, ["X", "A", "Y", "B", "Z", "C", "ZZ"])

    def test_asking_by_name_all_day_cannot_hold_back_the_rest(self):
        names, rest = ([f"{letter}{n:02}" for n in range(45)] for letter in "NR")
        got = {name: [] for name in names + rest}
        for day in range(10):
            now, left = NOW + timedelta(days=day), [45]

            def download(ticker):
                left[0] -= 1
                if left[0] < 0:
                    raise data.Offline("no network")
                got[ticker].append(day)
                return made(3), facts("FUTURE")
            store.queue(rest, "prices", now)
            collect.queue(names)
            collect.run(download, company.nothing, now, lambda seconds: None, lambda text: None)
        for name, days in got.items():
            days = [-1, *days, 10]
            self.assertLessEqual(max(b - a for a, b in zip(days, days[1:])), 4, name)

    def test_company_figures_wait_for_their_prices(self):
        order = []
        yahoo = Yahoo("EQUITY")
        yahoo.figures = mock.Mock(side_effect=data.Offline("no network"))
        self.collect(yahoo, "A")
        self.assertEqual(self.job("A", "reply").state, "waiting")

        def download(ticker):
            order.append((ticker, "prices"))
            if ticker == "B":
                raise data.unknown(ticker)
            return made(), facts("EQUITY")

        def figures(ticker):
            order.append((ticker, "reply"))
            return REPLY
        store.save_prices("B", made(), facts(), NOW)
        collect.queue(["A", "B"], "reply")
        store.queue(["A", "B"], "prices", LATER)
        collect.run(download, figures, LATER, self.slept.append, self.said.append)
        for ticker in "AB":
            self.assertEqual([what for name, what in order if name == ticker], ["prices", "reply"])
        self.assertGreater(store.latest("A", "reply").id, store.latest("A").id)

    def test_figures_for_a_name_are_asked_for_by_name_too(self):
        store.queue([f"R{n}" for n in range(9)], "prices", NOW)
        yahoo = Yahoo("EQUITY")
        collect.queue(["A"])
        yahoo.figures = lambda ticker: yahoo.asked.append(f"{ticker} figures") or REPLY
        self.run_all(yahoo)
        self.assertLess(yahoo.asked.index("A figures"), 4)
        with mock.patch.object(store, "finish"), mock.patch.object(store, "queue") as queued:          # as it asks, whatever the dates
            store.save_prices("Z", made(), facts("EQUITY"), NOW)
            one = collect.Collector(yahoo, yahoo.figures, NOW, self.slept.append, self.said.append)
            with mock.patch.object(store, "begin_job"):
                one.do(store.Job("Z", "prices", "waiting", NOW, None, None, True, True))
        self.assertEqual((queued.call_args.args[:2], queued.call_args.kwargs), ((["Z"], "reply"), {"named": True, "daily": True}))

    def test_old_figures_do_not_count_as_fresh(self):
        store.save_prices("A", made(), facts(), NOW)
        store.save_reply("A", {"date": "2030-01-01", "years": []}, NOW, form="facts")
        yahoo = Yahoo("EQUITY")
        self.collect(yahoo, "A")
        self.assertEqual((yahoo.asked, yahoo.figured), ([], ["A"]))
        self.collect(yahoo, "A", now=LATER)
        self.assertEqual(yahoo.figured, ["A"])

    def test_one_cancelled_in_the_pause_is_not_downloaded(self):
        yahoo = Yahoo()
        collect.queue(["A", "B"])
        collect.run(yahoo, yahoo.figures, NOW, lambda seconds: store.cancel(["B"], NOW), self.said.append)
        self.assertEqual((yahoo.asked, self.job("B")), (["A"], None))

    def test_a_name_stays_one_when_the_daily_list_asks_too(self):
        collect.queue(["A"])
        store.queue(["A"], "prices", LATER)
        self.assertEqual((self.job("A").named, self.job("A").daily), (True, True))
        self.collect(Yahoo("EQUITY"), "A")
        self.assertTrue(self.job("A", "reply").daily)

    def test_short_runs_reach_the_daily_list_too(self):
        got = []
        for day in range(20):
            now, left = NOW + timedelta(days=day), [1]

            def download(ticker):
                left[0] -= 1
                if left[0] < 0:
                    raise data.Offline("no network")
                got.append(ticker)
                return made(3), facts("FUTURE")
            store.queue([f"R{n}" for n in range(5)], "prices", now)
            collect.queue([f"N{n}" for n in range(5)])
            collect.run(download, company.nothing, now, self.slept.append, self.said.append)
        self.assertIn(sum(ticker < "O" for ticker in got), range(8, 13), got)

    def test_half_an_emoji_in_an_error_stops_nothing(self):
        self.collect(Yahoo(A=data.Garbled("odd \ud83d")), "A", "B")
        self.assertEqual((self.job("A").state, self.job("B").state), ("failed", "done"))
        self.assertTrue(self.job("A").said.endswith("odd ?"))
        "".join(self.said).encode()

    def test_one_that_crashes_the_collector_goes_last(self):
        for name in ("fresh", "outcome"):
            with self.subTest(name):
                bad, good = f"A{name}".upper(), [f"B{name}{n}".upper() for n in range(3)]
                real, seen = getattr(collect, name), []

                def broken(job, *rest):
                    ticker = getattr(job, "ticker", job)
                    seen.append(ticker)
                    if ticker == bad:
                        raise SystemExit
                    return real(job, *rest)
                store.note("turn", None)
                collect.queue([bad])
                store.queue(good, "prices", NOW)
                with mock.patch.object(collect, name, broken):
                    for _ in range(2):
                        with self.assertRaises(SystemExit):
                            self.run_all(Yahoo())
                        collect.queue([bad])            # asking again doesn't bring it forward
                self.assertEqual(list(dict.fromkeys(seen)), [bad, *good])
                self.assertEqual([self.job(ticker).state for ticker in [bad, *good]], ["waiting", "done", "done", "done"])
                self.run_all(Yahoo())
                self.assertEqual(self.job(bad).state, "done")

    def runs(self, hours, count, bad=(), cut=99, again=(), daily=()):
        """What each run asked for, with runs that end after so many downloads, and tickers that crash them."""
        now, got = [NOW], []
        with mock.patch.object(collect, "clock", lambda: now[0]):
            for n in range(count):
                now[0], asked = now[0] + timedelta(hours=hours), []

                def download(ticker):
                    if len(asked) == cut:
                        raise data.Offline("no network")
                    asked.append(ticker)
                    if ticker in bad:
                        raise SystemExit
                    return made(3), facts("FUTURE")
                store.queue(list(daily), "prices", now[0])
                collect.queue(again)
                try:
                    collect.run(download, company.nothing, now[0], self.slept.append, self.said.append)
                except SystemExit:
                    pass
                got.append(asked)
        return got

    def test_one_cut_off_does_not_wait_behind_one_that_always_crashes(self):
        collect.queue(["BAD", "GOOD"])
        store.begin_job("BAD", "prices", NOW)
        store.begin_job("GOOD", "prices", NOW + timedelta(seconds=1))         # a power cut
        self.assertEqual(self.runs(8, 2, bad=["BAD"]), [["BAD"], ["GOOD", "BAD"]])

    def test_one_cut_off_gets_its_turn_again_though_runs_are_short(self):
        for again in ([], ["GOOD"]):
            with self.subTest(again), tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, ARGUS_HOME=folder):
                collect.queue(["GOOD"])
                store.begin_job("GOOD", "prices", NOW)
                got = self.runs(24, 10, cut=5, again=again, daily=TEN)
                self.assertIn("GOOD", sum(got[:3], []))

    def test_ones_that_crash_it_cannot_hold_back_the_rest(self):
        bad, many = ["B1", "B2"], [f"R{n}" for n in range(30)]
        for hours, cut, rest, least in ((24, 99, TEN, 28), (24, 5, TEN, 6), (25, 5, TEN, 6), (1, 1, many, 0)):         # with many, some are always due
            with self.subTest(hours=hours, cut=cut), tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, ARGUS_HOME=folder):
                got = self.runs(hours, 30, bad, cut, bad, [*rest, *bad])
                for one, after in zip(got, got[1:]):
                    self.assertTrue(set(one + after) & set(rest), got)
                self.assertGreaterEqual(min(sum(ticker in asked for asked in got) for ticker in rest[:10]), least, got)
                if hours == 1:
                    self.assertLessEqual(sum(asked[0] in bad for asked in got[:24]), 2, got)            # once a day each

    def test_a_mark_from_a_clock_set_wrong_does_not_last(self):
        collect.queue(["A"])
        store.begin_job("A", "prices", NOW + timedelta(days=30))
        self.assertIn("A", sum(self.runs(24, 3, cut=5, daily=TEN), []))

    def test_a_slow_down_never_lasts_longer_than_the_longest(self):
        store.note("slow_until", (collect.clock() + timedelta(days=30)).isoformat())
        self.assertEqual(collect.slow(), 30)

    def test_a_damaged_slow_down_is_said(self):
        store.note("slow_until", "2030-91-01")
        with self.assertRaisesRegex(store.Damaged, "is damaged"):
            collect.slow()

    def test_a_slow_down_is_noted_until_yahoo_answers(self):
        until, yahoo = [], Yahoo(A=[data.Busy("slow down"), made()])
        collect.queue(["A"])
        collect.run(yahoo, yahoo.figures, NOW, lambda seconds: until.append(collect.slow()), self.said.append)
        self.assertEqual((until, collect.slow()), ([1], 0))
        self.collect(Yahoo(B=data.Busy("slow down")), "B")
        self.assertEqual(collect.slow(), 30)

    def test_others_wait_for_one_that_only_does_a_few(self):
        """It won't get to theirs, so they can't leave it to it."""
        collect.queue(["A"])
        few, slept = collect.alone(few=True), []
        self.assertTrue(few.__enter__())

        def sleep(seconds):
            slept.append(seconds)
            if len(slept) == 3:
                few.__exit__(None, None, None)
        yahoo = Yahoo()
        self.assertEqual(collect.run(yahoo, yahoo.figures, NOW, sleep, self.said.append), self.counts(done=1))
        self.assertEqual(slept, [collect.PAUSE] * 3)
        self.assertEqual(self.said, ["Argus is already collecting a few tickers, so this waits for that.", "Getting prices for A"])
        with collect.alone():           # and once that's over, it's forgotten
            self.collect(yahoo, "B")
        self.assertEqual(self.said[-1], "Argus is already collecting, and will get to these too.")

    def test_stopping_it_by_hand_is_not_a_crash(self):
        stop = mock.Mock(side_effect=KeyboardInterrupt)
        for download in (stop, Yahoo(A=data.Busy("slow down"))):        # in a download, and in a wait
            with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, ARGUS_HOME=folder):
                collect.queue(["A", "B"])
                with self.assertRaises(KeyboardInterrupt):
                    collect.run(download, company.nothing, NOW, stop, self.said.append)
                self.assertEqual((store.noted("doing"), [job.begun for job in store.jobs()]), (None, [None, None]))
                self.run_all(after := Yahoo())
                self.assertEqual(after.asked, ["A", "B"])

    def test_a_slow_down_still_in_force_is_waited_out_first(self):
        store.save_prices("OLD", made(), facts("FUTURE"), NOW)
        store.note("slow_until", (collect.clock() + timedelta(minutes=4, seconds=30)).isoformat())
        self.collect(Yahoo(), "OLD")
        self.assertEqual(self.slept, [])            # it's fresh, so nobody's asked
        yahoo = Yahoo()
        self.collect(yahoo, "A", "B")
        self.assertEqual((yahoo.asked, self.slept), (["A", "B"], [300, collect.PAUSE]))
        self.assertEqual(self.said[0], "Yahoo asked Argus to slow down earlier, so it's waiting 5 minutes first.")
        store.note("slow_until", (collect.clock() + timedelta(minutes=1)).isoformat())
        collect.queue(["C"])
        collect.run(yahoo, yahoo.figures, NOW, lambda seconds: store.cancel(["C"], NOW), self.said.append)
        self.assertEqual(yahoo.asked, ["A", "B"])

    def test_three_that_always_fail_do_not_stop_the_rest(self):
        for error, left in ((data.Garbled("ValueError: odd"), "failed"), (data.Offline("no network"), "waiting")):
            with self.subTest(left), tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, ARGUS_HOME=folder):
                yahoo = Yahoo(**dict.fromkeys(TEN[:3], error))
                for day in (NOW, LATER):
                    self.collect(yahoo, *TEN, now=day)
                self.assertEqual({t for t, _ in store.fetched()}, set(TEN[3:]))
                self.assertEqual({j.state for j in store.jobs() if j.ticker in TEN[:3]}, {left})
                self.assertEqual({store.latest(t).at for t in TEN[3:]}, {LATER})
        self.assertIn("network", self.said[-1])

    def test_an_answer_that_cannot_be_used_says_why(self):
        self.collect(Yahoo(A=data.Garbled("ValueError: odd")), "A")
        self.assertEqual(self.job("A").said, "Yahoo's answer for A couldn't be used. ValueError: odd")

    def test_a_reply_cut_short_is_not_kept(self):
        for error in (data.Offline("timed out"), data.Busy("slow down")):
            error.came = REPLY
            yahoo = Yahoo("EQUITY")
            yahoo.figures = mock.Mock(side_effect=error)
            self.collect(yahoo, "A")
            self.assertEqual((self.job("A", "reply").state, store.latest("A", "reply")), ("waiting", None))

    def test_figures_yahoo_lacks_are_asked_for_weekly(self):
        yahoo = Yahoo("EQUITY")
        with mock.patch.dict(REPLY, info={}):
            for day in (0, 1, 6, 8):
                self.collect(yahoo, "A", now=NOW + timedelta(days=day))
            self.assertEqual((len(yahoo.asked), len(yahoo.figured)), (4, 2))
            collect.queue(["A"], "reply")
            self.run_all(yahoo, NOW + timedelta(days=9))
        self.assertEqual(len(yahoo.figured), 3)

    def test_figures_that_failed_otherwise_are_asked_for_daily(self):
        yahoo = Yahoo("EQUITY")
        yahoo.figures = mock.Mock(side_effect=data.Garbled("HTTPError: HTTP Error 500"))
        for day in range(3):
            self.collect(yahoo, "A", now=NOW + timedelta(days=day))
        self.assertEqual(yahoo.figures.call_count, 3)

    def test_a_copy_blames_no_ticker(self):
        collect.queue(["A"])
        con = sqlite3.connect(truth(), autocommit=True)
        con.execute("insert into about values('copied_at', ?)", (NOW.isoformat(),))
        con.close()
        with self.assertRaisesRegex(store.Copy, "This is a copy of the data from 1 January 2030"):
            self.run_all(Yahoo())
        self.assertEqual((self.job("A").state, self.job("A").said), ("waiting", None))

    def test_one_queued_as_it_finishes_does_not_wait(self):
        yahoo, real = Yahoo(A=data.unknown("A"), B=data.Offline("no network")), collect.alone
        late = [["A", "C"], ["B"], []]      # one that failed and a new one, then one that's still waiting

        @contextmanager
        def alone(*few):
            with real(*few) as free:
                yield free
                if late:                    # after the last look, before the lock goes
                    collect.queue(late.pop(0))
        with mock.patch.object(collect, "alone", alone):
            self.assertEqual(self.collect(yahoo, "A", "B"), self.counts(done=1, failed=2, waiting=1))
        self.assertEqual(yahoo.asked, ["A", "B", "C", "A", "B"])

    def refused(self, sent, reason, ticker="A"):
        """A held ticker's download fails for a reason, and what's held stays."""
        before = store.latest(ticker), store.prices(ticker), store.closes(ticker)
        self.assertEqual(self.collect(Yahoo(**{ticker: sent}), ticker, now=LATER), self.counts(failed=1))
        self.assertEqual(self.job(ticker).state, "failed")
        self.assertRegex(self.job(ticker).said, reason)
        self.assertEqual(store.latest(ticker), before[0])
        pd.testing.assert_frame_equal(store.prices(ticker), before[1])
        pd.testing.assert_series_equal(store.closes(ticker), before[2])

    def test_a_bad_download_keeps_the_last_good_one(self):
        self.collect(Yahoo(), "A")
        zero = made()
        put(zero, 1000, "Close", 0.0)
        self.refused((made(), facts("FUTURE") | {"currency": "MYR"}), "in MYR, not USD")
        self.refused((made(), facts("FUTURE") | {"currency": ""}), "no currency")
        self.refused(zero, "needs 5 years of daily prices, and has 1.5")
        self.refused(made().iloc[:0], "no daily prices")
        self.refused(data.unknown("A"), "no daily prices")

    def test_a_gap_that_leaves_a_held_ticker_too_short_is_refused(self):
        self.collect(Yahoo(), "A")
        late = made(1420)
        self.refused(late.drop(late.index[1000:1015]), "needs 5 years")

    def test_nonsense_is_refused_with_nothing_held(self):
        for days, day, volume in ((300, 100, 1e6), (300, 100, 0.0), (1400, 1000, 1e6)):
            zero = made(days)
            put(zero, day, "Close", 0.0)
            put(zero, day, "Volume", volume)
            self.assertEqual(self.collect(Yahoo(A=zero), "A"), self.counts(failed=1))
            self.assertIsNone(store.latest("A"))
        gap = made(300)
        put(gap, 50, "Close", 0.0)
        self.assertEqual(self.collect(Yahoo(A=gap.drop(gap.index[100:115])), "A"), self.counts(failed=1))
        self.assertIsNone(store.latest("A"))

    def test_a_young_ticker_is_kept_but_not_tested(self):
        with self.assertRaises(data.NoData) as caught:
            self.get(made(300), ticker="NEW")
        self.assertIsNone(store.latest("NEW"))
        self.assertEqual(self.collect(Yahoo(NEW=made(300)), "NEW"), self.counts(done=1))
        self.assertEqual(len(store.prices("NEW")), 300)
        for when in (NOW, LATER):
            self.assertEqual(self.refused_test("NEW", when), str(caught.exception))
        self.assertEqual(self.collect(Yahoo(NEW=made(301)), "NEW", now=LATER), self.counts(done=1))
        self.assertEqual(len(store.prices("NEW")), 301)

    def refused_test(self, ticker, now):
        with self.assertRaises(data.NoData) as caught:
            self.get(made(300), now, ticker)
        return str(caught.exception)

    def test_a_long_gap_only_makes_it_young(self):
        frame = made()
        frame = frame.drop(frame.index[1000:1015])
        self.assertEqual(self.collect(Yahoo(A=frame), "A"), self.counts(done=1))
        self.assertEqual(len(store.prices("A")), 1385)

    def test_a_short_download_keeps_the_old_prices_and_a_currencys_closes(self):
        self.collect(Yahoo("CURRENCY"), "MYR=X")
        sent = made().iloc[5:]
        put(sent, -1, "Close", 123.0)
        self.assertEqual(self.collect(Yahoo("CURRENCY", **{"MYR=X": sent}), "MYR=X", now=LATER), self.counts(done=1))
        self.assertEqual(len(store.prices("MYR=X")), 1400)
        self.assertIn("fewer days", store.latest("MYR=X").said[0])
        self.assertEqual(store.closes("MYR=X").iloc[-1], 123.0)

    def test_only_what_is_out_of_date(self):
        yahoo = Yahoo("EQUITY")
        for after, prices, replies in ((timedelta(0), 1, 1), (timedelta(hours=11), 1, 1), (timedelta(hours=13), 2, 1), (timedelta(days=6), 3, 1), (timedelta(days=8), 4, 2)):
            with self.subTest(after):
                self.collect(yahoo, "A", now=NOW + after)
                self.assertEqual((len(yahoo.asked), len(yahoo.figured)), (prices, replies))
                self.assertEqual({j.state for j in store.jobs()}, {"done"})

    def test_company_figures_only_for_kinds_that_have_them(self):
        for kind in ("EQUITY", "ETF", "FUTURE", "CURRENCY"):
            yahoo = Yahoo(kind)
            self.collect(yahoo, kind)
            self.assertEqual(yahoo.figured, [kind] if kind in company.KINDS else [])
        collect.queue(["FUTURE", "NONE"], "reply")
        self.assertEqual(self.run_all(yahoo), self.counts(failed=2))
        self.assertIn("no company figures", self.job("FUTURE", "reply").said)
        self.assertIn("needs prices", self.job("NONE", "reply").said)
        self.assertEqual(yahoo.figured, [])

    def test_figures_come_even_when_the_prices_are_refused(self):
        self.collect(Yahoo("EQUITY"), "A")
        yahoo = Yahoo("EQUITY", A=data.unknown("A"))
        self.assertEqual(self.collect(yahoo, "A", now=NOW + timedelta(days=8)), self.counts(done=1, failed=1))
        self.assertEqual(yahoo.figured, ["A"])

    def test_an_empty_reply_fails_and_is_not_kept(self):
        yahoo = Yahoo("EQUITY")
        with mock.patch.dict(REPLY, info={}):
            self.assertEqual(self.collect(yahoo, "A"), self.counts(done=1, failed=1))
        self.assertIsNone(store.latest("A", "reply"))

    def test_a_fault_with_one_ticker_does_not_stop_the_rest(self):
        self.assertEqual(self.collect(Yahoo(A=KeyError("odd")), "A", "B"), self.counts(done=1, failed=1))
        self.assertEqual(self.job("A").said, "Argus hit a fault collecting A. KeyError: 'odd'")

    def test_a_full_disk_stops_it_and_blames_no_ticker(self):
        with mock.patch.object(store, "save_prices", side_effect=store.Damaged("The disk is full, so nothing was saved.")), \
                self.assertRaisesRegex(store.Damaged, "disk is full"):
            self.collect(Yahoo(), "A", "B")
        self.assertEqual([j.state for j in store.jobs()], ["waiting"] * 2)

    def test_a_newer_download_held(self):
        for hours, state in ((1, "done"), (24 * 400, "failed")):       # another program just now, or a clock that was wrong
            def download(ticker):
                store.save_prices(ticker, made(), facts("FUTURE"), NOW + timedelta(hours=hours))
                return made(), facts("FUTURE")
            ticker = f"A{hours}"
            collect.queue([ticker])
            collect.run(download, company.nothing, NOW, self.slept.append, self.said.append)
            self.assertEqual(self.job(ticker).state, state)
        self.assertIn("already has a newer download", self.job(ticker).said)

    def test_two_collectors_do_not_overlap(self):
        second = Yahoo()

        def download(ticker):
            if ticker == "A":
                self.assertEqual(self.collect(second, "B"), self.counts(waiting=2))
            return made(), facts("FUTURE")
        collect.queue(["A"])
        self.assertEqual(collect.run(download, company.nothing, NOW, self.slept.append, lambda text: None), self.counts(done=2))
        self.assertEqual(self.said, ["Argus is already collecting, and will get to these too."])
        self.assertEqual(second.asked, [])
        self.assertEqual(self.job("B").state, "done")

    def test_the_store_is_free_while_it_waits(self):
        def free(*_):
            con = sqlite3.connect(truth(), timeout=0, autocommit=True)
            try:
                con.execute("begin exclusive")
            finally:
                con.close()
            return made(), facts("FUTURE")
        collect.queue(["A", "B"])
        self.assertEqual(collect.run(free, company.nothing, NOW, free, self.said.append), self.counts(done=2))

    def test_the_real_clock_moves_on(self):
        collect.queue(["A", "B"])
        collect.run(Yahoo(), company.nothing, None, self.slept.append, self.said.append)
        self.assertLess(store.latest("A").at, store.latest("B").at)
        self.assertLess(datetime.now(timezone.utc) - store.latest("A").at, timedelta(minutes=5))


class WholeList(Home):
    def setUp(self):
        super().setUp()
        self.shares = {exchange: [f"{'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[n]}{i}" for i in range(60)] for n, exchange in enumerate(search.EXCHANGES)}
        self.down = False
        for name, instead in (("find", self.find), ("quiet", lambda: None)):
            patched = mock.patch.object(search, name, instead)
            patched.start()
            self.addCleanup(patched.stop)

    def find(self, words, exchange, kind):
        if self.down:
            raise ConnectionError("no network")
        return [search.row(t, t, exchange, kind) for t in self.shares[exchange]]

    def queue_all(self):
        collect.queue_all(self.slept.append, self.said.append)
        return {j.ticker for j in store.jobs()}

    def test_200_from_every_exchange_in_turn(self):
        self.shares["NYSE"][:2] = ["AAPL", "bad ticker"]
        with mock.patch.object(report, "results", lambda: [({"ticker": "TESTED"}, [])]):
            got = self.queue_all()
        self.assertEqual(len(got), 200)
        self.assertLessEqual({*basket.OPEN, *basket.RESERVED, *basket.CONTEXT, "TESTED"}, got)
        extra = 200 - 56
        self.assertEqual([len(got & set(names)) - (exchange == "NYSE") for exchange, names in self.shares.items()],
                         [extra // 23 + (n < extra % 23) for n in range(23)])
        self.assertEqual(self.slept, [2] * 22)

    def test_every_ticker_held_is_on_it(self):
        store.save_prices("OLD", made(), facts(), NOW)
        self.assertIn("OLD", self.queue_all())

    def test_it_does_not_drift(self):
        first = self.queue_all()
        self.shares = {exchange: [f"Z{name}" for name in names] for exchange, names in self.shares.items()}
        self.assertEqual(self.queue_all(), first)

    def test_no_network_leaves_the_rest_for_next_time(self):
        self.down = True
        self.assertEqual(len(self.queue_all()), 55)
        self.assertIn("next time (no network)", self.said[-1])
        self.down = False
        self.assertEqual(len(self.queue_all()), 200)

    def test_an_exchange_that_gave_nothing_leaves_it_unfinished(self):
        shares = self.shares
        self.shares = {exchange: names[:2] if exchange != "Korea" else [] for exchange, names in shares.items()}
        self.assertEqual(len(self.queue_all()), 55)
        self.assertIn("nothing from Korea", self.said[-1])
        self.shares["Korea"] = shares["Korea"][:2]
        self.assertEqual(len(self.queue_all()), 55 + 46)
        self.shares = shares
        self.assertEqual(len(self.queue_all()), 55 + 46)

    def test_a_full_list_needs_no_more_exchanges(self):
        self.shares["Korea"] = []
        self.assertEqual(len(self.queue_all()), 200)
        self.assertTrue(store.listed())

    def test_one_yahoo_does_not_know_is_asked_again_weekly(self):
        self.queue_all()
        odd, fault, gone, basket = "A1", "A2", "A3", "SPY"
        store.save_prices(gone, made(), facts(), NOW)
        for day, left in ((0, [odd]), (6, [odd]), (8, [])):
            for ticker, said in ((odd, str(data.unknown(odd))), (fault, "Argus hit a fault."), (gone, str(data.unknown(gone))), (basket, str(data.unknown(basket)))):
                store.finish(ticker, "prices", "failed", said, NOW)
            collect.queue_all(self.slept.append, self.said.append, NOW + timedelta(days=day))
            self.assertEqual([j.ticker for j in store.jobs("failed")], left)
        store.finish(odd, "prices", "failed", str(data.unknown(odd)), NOW)
        collect.queue([odd])
        self.assertEqual(store.jobs("failed"), [])

    def test_everything_waits_again_the_next_day(self):
        self.queue_all()
        with store.saving() as con:
            con.execute("update job set state = 'done'")
        self.queue_all()
        self.assertEqual(len(store.jobs("waiting")), 200)


class Cancel(Home):
    def cancel(self, *tickers, at=None):
        return store.cancel(list(tickers), at or collect.clock())

    def test_only_what_was_asked_for_by_name_goes(self):
        store.queue(["A", "B"], "prices", NOW)
        collect.queue(["A", "X"])
        self.assertEqual(self.cancel("A", "B", "X", "Y"), [("A", "prices", "listed"), ("B", "prices", "listed"), ("X", "prices", "cancelled")])
        self.assertEqual([(j.ticker, j.named) for j in store.jobs()], [("A", False), ("B", False)])

    def test_one_that_could_not_be_reached_can_still_go(self):
        self.collect(Yahoo(A=data.Offline("no network")), "A")
        self.assertEqual(self.cancel("A"), [("A", "prices", "cancelled")])

    def test_too_late(self):
        seen = []

        def download(ticker):
            seen.append(self.cancel("A"))
            seen.append(self.cancel("A", at=collect.clock() + timedelta(hours=1)))       # its collector must have died
            return made(), facts("FUTURE")
        collect.queue(["A"])
        collect.run(download, company.nothing, NOW, self.slept.append, self.said.append)
        self.assertEqual(seen, [[("A", "prices", "late")], [("A", "prices", "cancelled")]])
        self.collect(Yahoo(), "B")
        self.assertEqual(self.cancel("B"), [("B", "prices", "late")])

    def test_one_waiting_out_a_slow_down_can_go(self):
        yahoo, got = Yahoo(A=data.Busy("slow down")), []
        collect.queue(["A"])
        collect.run(yahoo, yahoo.figures, NOW, lambda seconds: got.append(self.cancel("A")), self.said.append)
        self.assertEqual((yahoo.asked, got), (["A"], [[("A", "prices", "cancelled")]]))


CHILD = f"import sys; sys.path.insert(0, {str(Path(__file__).parents[1])!r}); from tests import test_collect; from argus import collect, company, data, store; "        # collects for real, on a pretend Yahoo
PARENT = """
from argus import collect
collect.START = "import os, sys, time; time.sleep(3); print('heard'); open(os.environ['ARGUS_HOME'] + '/done', 'w').write(str(os.getsid(0) == os.getpid()))"
collect.start()
print("parent over")
"""


class Start(Home):
    def test_it_outlives_whoever_started_it_and_holds_nothing_open(self):
        began = time.monotonic()
        got = subprocess.run([sys.executable, "-c", PARENT], capture_output=True, text=True, timeout=60)        # waits for every copy of its pipes to close
        done = home() / "done"
        self.assertEqual((got.stdout, got.stderr), ("parent over\n", ""))
        self.assertFalse(done.exists(), time.monotonic() - began)
        while not done.exists() or not done.read_text():
            self.assertLess(time.monotonic() - began, 60)
            time.sleep(0.1)
        self.assertEqual(done.read_text(), "True")
        self.assertEqual((home() / "collect.log").read_text(), "heard\n")

    def test_the_log_does_not_grow_for_ever(self):
        (home() / "collect.log").write_text("x" * 2_000_000)
        with mock.patch.object(subprocess, "Popen") as popen:
            collect.start()
        self.assertTrue(popen.call_args.kwargs["start_new_session"])
        self.assertEqual((home() / "collect.log").stat().st_size, 0)

    def test_two_moving_the_log_at_once(self):
        log = home() / "collect.log"
        log.write_text("x" * 2_000_000)
        with mock.patch.object(subprocess, "Popen"), mock.patch.object(type(log), "replace", side_effect=FileNotFoundError):
            collect.start()

    def test_a_file_in_the_folder_it_is_run_from_is_not_used(self):
        (home() / "fcntl.py").write_text("raise SystemExit('the wrong one')")
        (home() / "json.py").write_text("raise SystemExit('the wrong one')")
        env = {**os.environ, "PYTHONPATH": str(Path(collect.__file__).parents[1])}
        subprocess.run([sys.executable, "-P", "-c", "from argus import collect; collect.start().process.wait()"], cwd=home(), env=env, timeout=60, check=True)
        self.assertEqual((home() / "collect.log").read_text(), "")

    def main(self, stops=False):
        with mock.patch("builtins.print") as said:
            if stops:
                with self.assertRaises(SystemExit) as got:
                    exec(collect.START)
                self.assertTrue(got.exception.code)
            else:
                exec(collect.START)
        return [call.args[0] for call in said.call_args_list]

    def test_what_it_runs(self):
        collect.queue(["A", "INTC", "XLM-EUR"])
        yahoo = Yahoo("EQUITY")
        with mock.patch.object(data, "yahoo", yahoo), mock.patch.object(company, "yahoo", yahoo.figures), mock.patch.object(time, "sleep"):
            said = self.main()
        self.assertEqual((self.job("A").state, self.job("A", "reply").state, "A" in yahoo.figured), ("done", "done", True))
        self.assertRegex(said[0], r"^\d{4}-\d\d-\d\d \d\d:\d\d Getting prices for A$")
        self.assertNotRegex("".join(said), "INTC|XLM")
        self.assertIn("a ticker kept for judging", "".join(said))

    def test_a_hidden_ticker_keeps_the_full_stop_after_it(self):
        self.assertEqual([collect.unnamed(text) for text in ("Nothing for INTC.", "INTC, INTC- and A.", "Spelt INTC=X.")],
                         ["Nothing for a ticker kept for judging.", "a ticker kept for judging, a ticker kept for judging- and A.", collect.unnamed("Spelt INTC=X") + "."])

    def test_how_it_stops(self):
        collect.queue(["A"])
        with mock.patch.object(collect, "run", side_effect=KeyError("INTC")):
            said = "".join(self.main(stops=True))
        self.assertIn("KeyError", said)
        self.assertNotIn("INTC", said)
        con = sqlite3.connect(truth(), autocommit=True)
        con.execute("insert into about values('copied_at', ?)", (NOW.isoformat(),))
        con.close()
        self.assertRegex(self.main(stops=True)[-1], r"^\S+ \S+ This is a copy of the data from 1 January 2030")
        truth().write_bytes(b"not a database" * 100)
        self.assertIn("damaged", self.main(stops=True)[-1])

    def test_a_full_disk_is_told_even_with_no_room_for_the_log(self):
        collect.queue(["A"])
        wants = CHILD + """
import builtins
def full(*args, **kw): raise OSError(28, "No space left on device")
builtins.print = store.finish = full
def finish(*args):
    with store.plainly(): full()
store.finish, data.yahoo = finish, test_collect.Yahoo()
collect.main()"""
        with mock.patch.object(collect, "START", wants):
            child = collect.start()
            child.process.wait(60)
        self.assertEqual((child.running(), child.trouble()), (False, "The disk is full, so nothing was saved."))

    def test_what_is_told_of_other_ends(self):
        for ends, told in (("raise ValueError('INTC')", "The collector hit a fault (ValueError) and stopped."), ("import os; os.kill(os.getpid(), 9)", "The collector was stopped partway."), ("pass", None)):
            with mock.patch.object(collect, "START", f"from argus import collect\ndef run(*args, **kw): {ends}\ncollect.run = run\ncollect.main()"):
                child = collect.start()
                child.process.wait(60)
            self.assertEqual(child.trouble(), told)

    def test_whether_one_is_collecting(self):
        self.assertFalse(collect.collecting())
        self.assertFalse((home() / "collect.lock").exists())
        with collect.alone() as free:
            self.assertEqual((free, collect.collecting()), (True, True))
        self.assertFalse(collect.collecting())

    def test_looking_does_not_stop_one_from_starting(self):
        with (home() / "collect.lock").open("w") as looking:
            fcntl.flock(looking, fcntl.LOCK_SH)
            threading.Timer(0.1, lambda: fcntl.flock(looking, fcntl.LOCK_UN)).start()
            with collect.alone() as free:
                self.assertTrue(free)


class Together(test_report.Home):
    def test_the_app_can_test_while_it_collects(self):
        tickers, got, half = [f"T{n}" for n in range(6)], [], threading.Event()

        def download(ticker):
            if ticker == "T2":
                half.set()
            return test_report.feed()(ticker)
        collect.queue(tickers)
        thread = threading.Thread(target=lambda: got.append(collect.run(download, lambda t: REPLY, test_report.NOW, lambda s: None, lambda text: None)))
        thread.start()
        half.wait(60)
        for ticker in ("T3", "AAA"):
            self.assertEqual(self.run_one(ticker)["ticker"], ticker)
        thread.join(60)
        self.assertEqual(got, [{"done": 12, "failed": 0, "waiting": 0}])
        self.assertEqual({t["ticker"] for t in store.held()}, {*tickers, "AAA"})


class Command(test_report.Home):
    def argus(self, *words, **kw):
        self.said.clear()
        with mock.patch("time.sleep"), mock.patch.object(daily, "status", lambda: None):        # test_daily has that
            return cli.main(list(words), self.folder, kw.get("download", test_report.feed()), test_report.NOW, self.said.append, lambda ticker: REPLY)

    def test_nothing_held(self):
        self.assertEqual(self.argus("data"), 0)
        self.assertEqual(self.said, ["Nothing collected yet. Try: " + command("data", "--collect")])
        self.assertFalse(truth().exists())

    def test_collecting_and_what_is_held(self):
        def download(ticker):
            if ticker == "BAD":
                raise data.unknown("BAD")
            return test_report.feed()(ticker)
        self.assertEqual(self.argus("data", "--collect", "spy", "bad", download=download), 1)
        self.assertEqual(self.said[-1], "2 done, 1 failed, 0 waiting.")
        self.assertEqual(self.argus("data"), 0)
        self.assertRegex(self.said[0], r"^Prices for 1 ticker, in \d+\.\d MB\.$")
        self.assertEqual(self.said[1:], ["Newest download: SPY, 1 January 2040. Oldest: SPY, 1 January 2040.", "1 failed:", f"  {data.unknown('BAD')}", "No backup yet. To make one: " + command("backup")])

    def test_no_network_is_said(self):
        def down(ticker):
            raise data.Offline("no network")
        why = "Argus couldn't reach Yahoo, so what's waiting will be tried next time."
        self.assertEqual(self.argus("data", "--collect", "A", "B", download=down), 1)
        self.assertEqual(self.said[-2:], [why, "0 done, 0 failed, 2 waiting."])
        self.argus("data", "--collect", "A", "B", "C", download=down)
        self.assertEqual(self.said[-2:], ["Argus couldn't reach Yahoo over the network, so the rest will wait until next time.", "0 done, 0 failed, 3 waiting."])      # once is enough
        self.argus("data", "--collect", "A", "B")
        self.assertNotIn(why, self.said)

    def test_only_those_named_are_collected_and_counted(self):
        store.queue(["A", "OLD"], "prices", NOW)
        collect.queue(["MISSPELT"])
        store.queue(["GLD", "A"], "reply", NOW)
        asked = []

        def download(ticker):
            asked.append(ticker)
            return test_report.feed()(ticker)
        self.assertEqual(self.argus("data", "--collect", "spy", "GLD", download=download), 0)
        self.assertEqual((sorted(asked), self.said[-1]), (["GLD", "SPY"], "4 done, 0 failed, 0 waiting."))
        self.assertEqual({(job.ticker, job.what) for job in store.jobs("waiting")}, {("A", "prices"), ("OLD", "prices"), ("MISSPELT", "prices"), ("A", "reply")})
        self.assertEqual({ticker for ticker, _ in store.fetched()}, {"SPY", "GLD"})

    def test_named_ones_are_left_to_a_collector_that_is_running(self):
        store.queue(["A"], "prices", NOW)
        with collect.alone():
            self.assertEqual(self.argus("data", "--collect", "SPY"), 1)
        self.assertEqual(self.said, ["Argus is already collecting, and will get to these too.", "0 done, 0 failed, 1 waiting."])

    def test_no_tickers_means_the_whole_list(self):
        with mock.patch.object(collect, "queue_all", lambda sleep, say, now: collect.queue(["A", "B"])):
            self.assertEqual(self.argus("data", "--collect"), 0)
        self.assertEqual(self.said[-1], "4 done, 0 failed, 0 waiting.")

    def test_mistakes_and_troubles_are_said(self):
        self.assertEqual(self.argus("data", "--collect", "../x"), 1)
        self.assertIn("isn't a ticker", self.said[0])
        truth().write_bytes(b"not a database" * 100)
        for words in (("data",), ("data", "--collect", "SPY")):
            self.assertEqual(self.argus(*words), 1)
            self.assertRegex(self.said[0], "^The data file .* is damaged")


if __name__ == "__main__":
    unittest.main()
