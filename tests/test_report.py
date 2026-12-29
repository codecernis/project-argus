import json
import multiprocessing
import os
import shutil
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np

from argus import cli, data, report, store, strategy
from tests import made_up

NOW = datetime(2040, 1, 1, tzinfo=timezone.utc)
CHEAP = ("momentum.py", "steady_risk.py")
FACTS = {"name": "Made Up Inc", "kind": "EQUITY", "currency": "USD", "timezone": "America/New_York"}
FRESH = partial(ProcessPoolExecutor, mp_context=multiprocessing.get_context("spawn"))      # as on a Mac. Linux's workers keep the first test's folder


def feed(days=1600, **kw):
    def download(ticker):
        return made_up.prices(days, **kw).assign(Dividends=0.0, Splits=0.0), dict(FACTS)
    return download


class Home(unittest.TestCase):
    def setUp(self):
        for name in ("home", "folder"):
            made = tempfile.TemporaryDirectory()
            self.addCleanup(made.cleanup)
            setattr(self, name, Path(made.name))
        for patched in (mock.patch.dict(os.environ, ARGUS_HOME=str(self.home)), mock.patch.object(cli, "ProcessPoolExecutor", FRESH)):
            patched.start()
            self.addCleanup(patched.stop)
        os.environ.pop("ARGUS_STORE", None)         # it would win, and may be the real file
        for name in CHEAP:
            shutil.copy(strategy.FOLDER / name, self.folder)
        self.said = []

    def run_one(self, ticker="AAA", **kw):
        return report.run(ticker, self.folder, feed(**kw), NOW, self.said.append)

    def read(self, name):
        return json.loads((self.home / "tickers" / name).read_text())

    def argus(self, *words, download=None):
        return cli.main(list(words), self.folder, download or feed(), NOW, self.said.append)


class Run(Home):
    def test_the_file_has_what_the_app_needs(self):
        self.run_one()
        r = self.read("AAA/result.json")
        self.assertEqual((r["format"], r["ticker"], r["name"], r["days"], r["cost"], r["short"]), (4, "AAA", "Made Up Inc", 252, 5.0, True))
        self.assertEqual([s["id"] for s in r["strategies"]], ["momentum", "steady_risk"])
        n = len(r["dates"])
        self.assertEqual(n, 1600 - 504 - 1)
        self.assertEqual((r["from"], r["dates"][-1]), (r["dates"][0], r["through"]))
        for line in [r["hold"]["balance"]] + [s[k] for s in r["strategies"] for k in ("balance", "held")]:
            self.assertEqual(len(line), n)
        for s in r["strategies"]:
            self.assertEqual(s["balance"][0], 1.0)
            self.assertEqual(set(s["measures"]), {"risk", "money", "annual", "drop", "invested", "trades"})
            self.assertEqual(s["now"]["decided"], r["through"])
            self.assertEqual((s["recent"], r["hold"]["recent"]), (None, None))      # under five years of test
            self.assertAlmostEqual(s["promised"], np.mean([w["promised"] for w in s["windows"]]))
            self.assertAlmostEqual(s["measures"]["money"], s["balance"][-1] - 1, places=6)

    def test_holding_is_the_last_open_over_the_first(self):
        self.run_one()
        opens, r = made_up.prices(1600).Open, self.read("AAA/result.json")
        self.assertAlmostEqual(r["hold"]["balance"][-1], opens.iloc[-1] / opens.iloc[505] * (1 - 5 / 10_000), places=3)

    def test_the_last_five_years(self):
        self.run_one(days=2400)
        r = self.read("AAA/result.json")
        for x in (r["hold"], *r["strategies"]):
            self.assertAlmostEqual(x["recent"], (x["balance"][-1] / x["balance"][-1261]) ** (252 / 1260) - 1, places=6)
        self.assertEqual(r["strategies"][0]["sliders"], [{"name": "Days to look back", "low": 10, "high": 300, "step": 1, "starts": [21, 63, 126, 252], "unit": "days"}])

    def test_same_prices_same_file(self):
        self.run_one()
        one = (self.home / "tickers/AAA/result.json").read_bytes()
        self.run_one()
        self.assertEqual(one, (self.home / "tickers/AAA/result.json").read_bytes())

    def test_a_result_can_be_repeated(self):
        first = self.run_one()
        changed = made_up.prices(1650).assign(Dividends=0.0, Splits=0.0)
        changed.iloc[100:200, :4] *= 1.02
        second = report.run("AAA", self.folder, lambda ticker: (changed, dict(FACTS)), NOW + timedelta(days=1), self.said.append)
        self.assertNotEqual(first["price"]["close"][100], second["price"]["close"][100])
        self.assertEqual(self.read("AAA/result.json")["data"], second["data"])
        for r in (first, second):
            p = data.at("AAA", r["data"])
            self.assertEqual([float(f"{x:.6g}") for x in data.adjust(p.frame).Close], r["price"]["close"])

    def test_a_strategy_that_fails_is_named_and_the_rest_run(self):
        (self.folder / "typo.py").write_text("def oops(:")
        (self.folder / "crash.py").write_text((self.folder / "momentum.py").read_text().replace("prices.Close.shift(setting)", "prices.Nope").replace('"Momentum"', '"Crash"'))
        r = self.run_one()
        self.assertEqual(set(r["failed"]), {"typo", "Crash"})
        self.assertEqual(len(r["strategies"]), 2)

    def test_too_short_is_refused_and_leaves_nothing(self):
        with self.assertRaisesRegex(data.NoData, "AAA needs 5 years of daily prices, and has"):
            self.run_one(days=1000)
        self.assertFalse((self.home / "tickers/AAA").exists())


    def test_the_file_explains_the_stock(self):
        self.run_one()
        r = self.read("AAA/result.json")
        self.assertEqual([x["id"] for x in r["ranges"]], ["YTD", "1Y", "5Y", "Max"])
        self.assertEqual(r["lately"]["close"], r["price"]["close"][-1])
        self.assertEqual(set(r["price"]), {"dates", "close"})
        self.assertIsNone(r["company"])

    def test_company_figures_are_kept_and_never_stop_a_test(self):
        from tests.test_company import raw
        good = report.run("AAA", self.folder, feed(), NOW, self.said.append, lambda t: raw())
        self.assertEqual(good["company"]["industry"], "Consumer Electronics")

        def broken(ticker):
            raise RuntimeError("no")
        r = report.run("BBB", self.folder, feed(), NOW, self.said.append, broken)
        self.assertEqual((r["company"], len(r["strategies"])), (None, 2))


class Verdict(unittest.TestCase):
    def test_words(self):
        for mine, hold, luck, word in ((1.0, 0.5, 0.991, "beats"), (1.0, 0.5, 0.99, "maybe luck"), (1.0, 0.5, 0.96, "maybe luck"), (1.0, 0.5, None, "maybe luck"), (0.5, 0.5, 0.99, "no better"), (0.4, 0.5, 0.99, "no better")):
            self.assertEqual(report.verdict(mine, hold, luck, 0.1), word)


class Index(Home):
    def test_lists_and_tallies(self):
        self.run_one("BBB", seed=3)
        self.run_one("AAA")
        index = self.read("index.json")
        self.assertEqual([t["ticker"] for t in index["tickers"]], ["AAA", "BBB"])
        scores = [s["luck"] for t in ("AAA", "BBB") for s in self.read(f"{t}/result.json")["strategies"]]
        self.assertEqual(index["tally"], {"tested": 4, "lucky": sum(x > 0.99 for x in scores), "expected": 0.04, "bar": 0.99})

    def test_a_damaged_or_other_file_is_left_out(self):
        self.run_one("AAA")
        for ticker, text in (("BAD", "{"), ("OLD", '{"format": 0}'), ("ODD", "[]")):
            (self.home / "tickers" / ticker).mkdir()
            (self.home / "tickers" / ticker / "result.json").write_text(text)
        report.index()
        self.assertEqual([t["ticker"] for t in self.read("index.json")["tickers"]], ["AAA"])


    def test_older_results_stay_listed(self):
        self.run_one("AAA")
        new = self.read("AAA/result.json")
        for n in (1, 2, 3):
            (self.home / f"tickers/OLD{n}").mkdir()
            (self.home / f"tickers/OLD{n}/result.json").write_text(json.dumps(new | {"format": n, "ticker": f"OLD{n}"}))
        self.assertEqual([t["ticker"] for t in report.index()["tickers"]], ["AAA", "OLD1", "OLD2", "OLD3"])


    def test_an_older_win_is_held_to_the_new_bar(self):
        self.run_one("AAA")
        r = self.read("AAA/result.json")
        for s, lucky in zip(r["strategies"], (0.97, 0.995)):
            s.update(verdict="beats", luck=lucky)
        (self.home / "tickers/AAA/result.json").write_text(json.dumps(r | {"format": 3}))
        self.assertEqual(report.index()["tickers"][0]["beats"], 1)


class Commands(Home):
    def test_run_goes_on_after_a_bad_ticker(self):
        self.assertEqual(self.argus("run", "../x", "aaa"), 1)
        self.assertTrue((self.home / "tickers/AAA/result.json").exists())
        self.assertIn("isn't a ticker", " ".join(self.said))

    def test_a_refusal_is_the_last_line(self):
        self.assertEqual(self.argus("run", "AAA", download=feed(1000)), 1)
        self.assertIn("needs 5 years", self.said[-1])

    def test_a_fault_is_one_line_not_a_page(self):
        def broken(ticker):
            raise KeyError("Open")
        self.assertEqual(self.argus("run", "AAA", download=broken), 1)
        self.assertIn("KeyError", self.said[-1])
        self.assertNotIn("\n", self.said[-1])

    def test_remove(self):
        self.argus("run", "AAA", "BBB")
        self.assertEqual(self.argus("remove", "aaa"), 0)
        self.assertFalse((self.home / "tickers/AAA").exists())
        self.assertEqual([t["ticker"] for t in self.read("index.json")["tickers"]], ["BBB"])
        self.assertEqual(self.argus("remove", "AAA"), 1)
        for bad in ("..", ".", "/"):
            self.assertEqual(self.argus("remove", bad), 1)
        self.assertTrue((self.home / "tickers/BBB").exists())

    def test_removing_keeps_the_prices(self):
        self.argus("run", "AAA")
        self.assertEqual(self.argus("remove", "AAA"), 0)
        self.assertFalse((self.home / "tickers/AAA").exists())
        self.assertEqual(len(store.prices("AAA")), 1600)
        self.assertIsNotNone(store.latest("AAA"))

    def test_list(self):
        self.assertEqual(self.argus("list"), 0)
        self.assertIn("Nothing tested yet", self.said[-1])
        self.argus("run", "AAA")
        self.argus("list")
        self.assertIn("AAA", " ".join(self.said[-3:]))

    def test_new_writes_one_file_that_works_at_once(self):
        self.assertEqual(self.argus("new", "My Genius Idea"), 0)
        self.assertEqual(self.argus("new", "My Genius Idea"), 1)
        self.assertEqual(self.argus("new", "../../etc"), 0)
        self.assertEqual({p.name for p in self.folder.glob("*.py")}, {*CHEAP, "my_genius_idea.py", "etc.py"})
        r = self.run_one()
        self.assertIn("My Genius Idea", [s["name"] for s in r["strategies"]])
        self.assertEqual(r["failed"], {})

    def test_check_passes_good_ones_and_catches_a_cheat(self):
        self.assertEqual(self.argus("check"), 1)
        self.argus("run", "AAA")
        self.assertEqual(self.argus("check", "AAA"), 0)
        cheat = (self.folder / "momentum.py").read_text().replace("prices.Close.shift(setting)", "prices.Close.shift(-1)").replace('"Momentum"', '"Cheat"')
        (self.folder / "cheat.py").write_text(cheat)
        self.assertEqual(self.argus("check", "AAA"), 1)
        self.assertTrue(any("Cheat" in s and "future" in s for s in self.said))
