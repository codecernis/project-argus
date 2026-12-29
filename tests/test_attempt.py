import json
import sqlite3
import threading
import unittest
from datetime import timedelta
from unittest import mock

import numpy as np

from argus import attempt, data, report, store, strategy
from argus.files import write_json
from argus.market import Market
from argus.walk import simulate
from tests.made_up import prices
from tests.test_report import FACTS, NOW, Home, feed

FUND = Market(252, 5)


class Settings(unittest.TestCase):
    def test_a_tested_setting_gives_what_simulate_gives(self):
        df = prices(1600)
        for s in strategy.find()[0]:
            for one in s.settings if s.sliders else []:
                with self.subTest(s.id, setting=one):
                    values = [round(one * 100)] if s.id == "steady_risk" else list(one) if isinstance(one, tuple) else [one]
                    got = attempt.setting(df, FUND, s, values)
                    want = simulate(df, s.position(df, one).iloc[504:], 5)
                    np.testing.assert_allclose(got["balance"], np.append(1, np.cumprod(1 + want.returns)), rtol=1e-5)
                    self.assertEqual(got["position"], round(s.position(df, one).iloc[-1], 4))

    def test_outside_the_slider_is_refused(self):
        momentum = next(s for s in strategy.find()[0] if s.id == "momentum")
        for values in ([5], [400], [], [20, 30]):
            with self.assertRaises(attempt.Trouble):
                attempt.setting(prices(1600), FUND, momentum, values)


class Monthly(unittest.TestCase):
    def test_matches_a_plain_loop(self):
        for freq, days in (("B", 252), ("D", 365)):
            df = prices(1600, freq=freq, start="2020-01-15", drift=-0.0003)
            held, paid, low, seen = 0.0, 0, 0.0, set()
            months = sorted({(d.year, d.month) for d in df.index})[-24:]
            for d, row in df.iterrows():
                key = (d.year, d.month)
                if key in months and key not in seen:
                    seen.add(key)
                    held += (1 - 0.0005) / row.Open
                    paid += 1
                if paid:
                    low = min(low, held * row.Close / paid - 1)
            got = attempt.monthly(df, Market(days, 5), 2)
            self.assertEqual((got["years"], got["paid"], len(got["values"])), (2, 24, 25))
            self.assertAlmostEqual(got["worth"], held * df.Close.iloc[-1])
            self.assertAlmostEqual(got["low"], low)
            self.assertLess(low, 0)

    def test_no_longer_than_there_are_prices(self):
        got = attempt.monthly(prices(1600), FUND, 30)
        self.assertEqual((got["years"], got["most"], got["paid"]), (6, 6, 72))


class Answers(Home):
    def setUp(self):
        super().setUp()
        self.result = self.run_one(days=1600)
        self.ask = {"id": 7, "ticker": "AAA", "through": self.result["through"], "strategy": "momentum", "values": [63]}

    def reply(self, **change):
        return attempt.answer(self.ask | change, attempt.Prices(), self.folder)

    def test_lines_up_with_the_result(self):
        got = self.reply()
        self.assertEqual((got["id"], got["trouble"], len(got["balance"])), (7, None, len(self.result["dates"])))
        self.assertEqual(self.reply(years=3)["paid"], 36)

    def test_trouble_is_one_sentence(self):
        for change, words in (({"through": "2001-01-01"}, "Test it again"), ({"ticker": "ZZZ"}, "Test it again"), ({"strategy": "../momentum"}, "gone"),
                              ({"strategy": "nope"}, "gone"), ({"values": [9999]}, "can't use"), ({"values": "x"}, "didn't work"), ({"ticker": "../x"}, "isn't a ticker")):
            with self.subTest(change):
                got = self.reply(**change)
                self.assertIn(words, got["trouble"])
                self.assertNotIn("\n", got["trouble"])
        self.assertTrue(attempt.answer({}, attempt.Prices())["trouble"])

    def test_nothing_is_written(self):
        before = {p: p.stat().st_mtime_ns for p in self.home.rglob("*")}
        saved = attempt.Prices()
        self.assertIsNone(attempt.answer(self.ask, saved, self.folder)["trouble"])
        self.assertEqual({p: p.stat().st_mtime_ns for p in self.home.rglob("*")}, before)

    def newer(self):
        store.save_prices("AAA", feed(1700)("AAA")[0], FACTS, NOW + timedelta(days=1))

    def test_sliders_use_the_prices_that_were_tested(self):
        before = self.reply()
        self.newer()
        self.assertEqual(self.reply(), before)

    def test_a_result_that_names_no_prices_uses_the_newest(self):
        before, path = self.reply(), self.home / "tickers/AAA/result.json"
        del self.result["data"]
        write_json(path, self.result)
        self.assertEqual(self.reply(), before)
        kept = attempt.Prices()
        with mock.patch.object(store, "prices", wraps=store.prices) as read:
            for _ in range(2):
                self.assertEqual(attempt.answer(self.ask, kept, self.folder), before)
            self.assertEqual(read.call_count, 1)
        self.newer()
        self.assertEqual(attempt.answer(self.ask, kept, self.folder)["trouble"], attempt.STALE)       # while the app is open

    def test_prices_are_read_once_until_the_result_names_others(self):
        saved = attempt.Prices()
        with mock.patch.object(store, "prices", wraps=store.prices) as read:
            for values in ([63], [64], [65]):
                self.assertIsNone(attempt.answer(self.ask | {"values": values}, saved, self.folder)["trouble"])
            self.assertEqual(read.call_count, 1)
            again = report.run("AAA", self.folder, feed(1700), NOW + timedelta(days=1), self.said.append)
            read.reset_mock()
            self.assertEqual(attempt.answer(self.ask, saved, self.folder)["trouble"], attempt.STALE)
            self.assertIsNone(attempt.answer(self.ask | {"through": again["through"]}, saved, self.folder)["trouble"])
            self.assertEqual(read.call_count, 1)

    def test_prices_no_longer_held_are_said(self):
        (self.home / "argus.db").unlink()
        self.assertIn("Test it again", self.reply()["trouble"])

    def test_prices_lost_in_a_restore_are_said(self):
        """Never other prices that came later, even for the same days."""
        saved = store.backup(NOW.date())
        later = report.run("AAA", self.folder, feed(1600, seed=2), NOW + timedelta(days=1), self.said.append)
        self.assertEqual(later["through"], self.result["through"])
        store.restore(saved, NOW)
        for _ in range(2):          # with only an older one held, then with another in its place
            self.assertEqual(self.reply()["trouble"], "Argus doesn't have the prices this needs for AAA. Test it again.")
            self.assertEqual(self.reply(years=3)["trouble"], "Argus doesn't have the prices this needs for AAA. Test it again.")
            self.assertGreater(store.save_prices("AAA", feed(1600, seed=3)("AAA")[0], FACTS, NOW + timedelta(days=2)), later["data"])

    def test_damage_to_only_the_prices_tested_says_to_test_again(self):
        """A backup may have the same damage, and nothing else needs them."""
        self.newer()
        con = sqlite3.connect(self.home / "argus.db", autocommit=True)
        self.addCleanup(con.close)
        con.execute("drop trigger seal_no_update")
        con.execute("update seal set body = body + 1 where fetch = ?", (self.result["data"],))
        for change in ({}, {"years": 3}):
            self.assertEqual(self.reply(**change)["trouble"], "The prices AAA was tested with are damaged. Test it again.")
        self.assertRaisesRegex(data.NoData, "^The prices AAA was tested with are damaged. Test it again.$", data.holds, "AAA", self.result["data"])
        self.assertIsNone(self.reply(through=report.run("AAA", self.folder, feed(1700), NOW + timedelta(days=2), self.said.append)["through"])["trouble"])
        con.execute("update seal set body = body + 1")          # today's too, which testing again would need
        self.assertRegex(self.reply()["trouble"], r"^The data file .* is damaged\. ")

    def test_a_line_in_and_a_line_out(self):
        said, both = [], threading.Event()

        def lines():
            """Every question at once, and the app stays open until both kinds are answered."""
            for id, change in ((1, {"years": 3}), (2, {}), (3, {"years": 2}), (4, {}), (5, {})):
                yield json.dumps(self.ask | change | {"id": id}) + "\n"
            both.wait(20)

        def say(line):
            said.append(json.loads(line)["id"])
            if {3, 5} <= set(said):
                both.set()
        attempt.serve(lines(), say, self.folder)
        self.assertLessEqual({3, 5}, set(said))
        self.assertEqual(said, sorted(said))


if __name__ == "__main__":
    unittest.main()
