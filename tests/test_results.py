import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import numpy as np

from argus import cli, files, lookahead, prices, results, strategy
from argus.assets import ASSETS
from argus.strategy import Strategy
from tests.helpers import Home, raw
from tests.test_strategy import GOOD, REAL

NOW = datetime(2030, 1, 1, tzinfo=timezone.utc)


def feed(seed=0, only=("SPY", "BTC-USD")):
    def download(ticker):
        if ticker not in only:
            raise OSError("not in this test")
        return raw(1300, freq="D" if ASSETS[ticker].always_open else "B", seed=seed)
    return download


class Engine(Home):
    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for f in ("buy_and_hold.py", "moving_average_cross.py"):
            shutil.copy(REAL / f, self.folder)

    def run_all(self, **kw):
        return results.run(folder=self.folder, workers=1, **kw)

    def read(self, name):
        return json.loads((files.home() / "results" / f"{name}.json").read_text())


class Runs(Engine):
    def test_no_prices(self):
        with self.assertRaisesRegex(results.CannotRun, "Run argus refresh first"):
            self.run_all()

    def test_what_is_written(self):
        prices.refresh(feed(), NOW)
        report = self.run_all()
        self.assertEqual(sorted(report.done), ["BTC-USD", "SPY"])
        spy, index = self.read("SPY"), self.read("index")
        n = len(spy["dates"])
        cross = spy["strategies"]["moving_average_cross"]
        for row in (spy["price"], spy["hold"], cross["balance"], cross["held"], cross["reason"]):
            self.assertEqual(len(row), n)
        self.assertEqual(spy["hold"], spy["strategies"]["buy_and_hold"]["balance"])
        self.assertEqual(spy["fingerprint"], prices.latest().fingerprint)
        self.assertEqual(cross["latest"]["decided"], prices.latest().through["SPY"])
        self.assertEqual([s["id"] for s in index["strategies"]], ["buy_and_hold", "moving_average_cross"])
        self.assertEqual([a["ticker"] for a in index["assets"]], ["SPY", "BTC-USD"])

    def test_same_prices_same_bytes(self):
        prices.refresh(feed(), NOW)
        def snapshot():
            self.run_all()
            return {n: json.dumps(self.read(n) | {"ran": ""}) for n in ("SPY", "BTC-USD", "index")}
        self.assertEqual(snapshot(), snapshot())

    def test_a_strategy_that_crashes_is_named_and_the_rest_are_written(self):
        prices.refresh(feed(), NOW)
        (self.folder / "bad.py").write_text(GOOD.format(id="bad", number="009").replace("prices.Close * 0", "prices.Nope"))
        (self.folder / "typo.py").write_text("def oops(:")
        report = self.run_all()
        spy = self.read("SPY")
        self.assertIn("Nope", spy["failed"]["bad"])
        self.assertNotIn("bad", spy["strategies"])
        self.assertIn("moving_average_cross", spy["strategies"])
        self.assertIn("typo.py", self.read("index")["broken"])
        self.assertIn("bad", report.failed["SPY"])

    def test_one_strategy_replaces_only_itself(self):
        prices.refresh(feed(), NOW)
        self.run_all()
        path = files.home() / "results/SPY.json"
        marked = self.read("SPY")
        marked["strategies"]["buy_and_hold"]["mark"] = marked["strategies"]["moving_average_cross"]["mark"] = 1
        path.write_text(json.dumps(marked))
        self.run_all(only="moving_average_cross", ticker="SPY")
        got = self.read("SPY")["strategies"]
        self.assertIn("mark", got["buy_and_hold"])
        self.assertNotIn("mark", got["moving_average_cross"])

    def test_one_strategy_after_new_prices_runs_them_all(self):
        prices.refresh(feed(), NOW)
        self.run_all()
        before = self.read("SPY")
        prices.refresh(feed(seed=5), NOW, accept=list(ASSETS))
        self.run_all(only="moving_average_cross", ticker="SPY")
        after = self.read("SPY")
        self.assertNotEqual(before["fingerprint"], after["fingerprint"])
        self.assertNotEqual(before["strategies"]["buy_and_hold"], after["strategies"]["buy_and_hold"])

    def test_a_removed_strategy_leaves_the_results(self):
        prices.refresh(feed(), NOW)
        self.run_all()
        (self.folder / "moving_average_cross.py").unlink()
        self.run_all(only="buy_and_hold")
        self.assertEqual(list(self.read("SPY")["strategies"]), ["buy_and_hold"])

    def test_unknown_names(self):
        prices.refresh(feed(), NOW)
        for kw, word in (({"only": "nope"}, "nope"), ({"ticker": "TSLA"}, "TSLA"), ({"ticker": "GLD"}, "no prices")):
            with self.subTest(kw), self.assertRaisesRegex(results.CannotRun, word):
                self.run_all(**kw)

    def test_a_crash_while_writing_keeps_the_old_file(self):
        path = files.home() / "x.json"
        files.write_json(path, {"a": 1})
        with mock.patch.object(os, "replace", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            files.write_json(path, {"a": 2})
        self.assertEqual(json.loads(path.read_text()), {"a": 1})
        self.assertEqual([p.name for p in path.parent.iterdir()], ["x.json"])


class Peeks(Strategy):
    """The quiet kind of leak: an average over the whole table, future included."""
    id, number, name, kind, description = "peeks", "902", "Peeks", "Test", "Test"
    def position(self, prices, setting): return (prices.Close > prices.Close.mean()).astype(float)
    def holding(self, setting): return "in"
    def cash(self, setting): return "out"


class LookAhead(unittest.TestCase):
    def test_real_ones_pass(self):
        df = prices.adjust(raw(1100))
        for s in strategy.find(REAL)[0]:
            self.assertIsNone(lookahead.leak(df, s, ASSETS["SPY"]), s.id)

    def test_leaks_are_caught_whatever_the_prices(self):
        for seed in range(8):
            df = prices.adjust(raw(1100, seed=seed))
            for s in (lookahead.Planted(), Peeks()):
                with self.subTest(s.id, seed=seed):
                    self.assertIsNotNone(lookahead.leak(df, s, ASSETS["SPY"]))


class Commands(Engine):
    def main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = cli.main(list(argv), folder=self.folder, download=feed(only=("SPY", "SLV", "BTC-USD")), workers=1)
        return code, out.getvalue()

    def test_run_before_refresh(self):
        code, out = self.main("run")
        self.assertEqual(code, 1)
        self.assertIn("Run argus refresh first", out)

    def test_refresh_run_check(self):
        code, out = self.main("refresh")
        self.assertEqual(code, 0)
        self.assertIn("GLD", out)
        self.assertEqual(self.main("run")[0], 0)
        code, out = self.main("check")
        self.assertEqual(code, 0, out)
        (self.folder / "peeks.py").write_text(GOOD.format(id="peeks", number="010").replace(
            "prices.Close * 0", "(prices.Close > prices.Close.mean()).astype(float)"))
        code, out = self.main("check")
        self.assertEqual(code, 1)
        self.assertIn("sees the future", out)

    def test_refresh_with_no_network(self):
        with mock.patch(f"{__name__}.feed", lambda **_: mock.Mock(side_effect=OSError("no network"))):
            code, out = self.main("refresh")
        self.assertEqual(code, 1)
        self.assertEqual(out.count("\n"), 2, out)

    def test_new_makes_a_strategy_that_runs(self):
        self.main("refresh")
        code, out = self.main("new", "Golden cross!")
        self.assertEqual(code, 0)
        self.assertTrue((self.folder / "golden_cross.py").exists())
        found, errors = strategy.find(self.folder)
        self.assertEqual(errors, {})
        self.assertEqual((found[-1].id, found[-1].number, found[-1].name), ("golden_cross", "003", "Golden cross!"))
        self.assertEqual(self.main("run", "--asset", "SPY")[0], 0)
        self.assertIn("golden_cross", self.read("SPY")["strategies"])
        self.assertEqual(self.main("check")[0], 0)
        self.assertEqual(self.main("new", "golden cross")[0], 1)

    def test_new_refuses_a_name_with_no_letters(self):
        self.assertEqual(self.main("new", "../..")[0], 1)

    def test_new_copes_with_quotes(self):
        self.main("new", 'Dave\'s "sure thing"')
        self.assertEqual(strategy.find(self.folder)[0][-1].name, 'Dave\'s "sure thing"')
