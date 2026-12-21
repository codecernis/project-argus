"""Faults an outside check found on 2026-12-21. Each test failed before its fix."""
import json
import threading
import unittest

import pandas as pd

from argus import files, lookahead, prices, results, strategy
from argus.assets import ASSETS
from argus.strategy import Strategy
from tests.helpers import Home, raw
from tests.test_results import NOW, Engine, feed
from tests.test_strategy import GOOD, REAL, Folder


def peek(rule):
    class Peek(Strategy):
        id, number, name, kind, description = "peek", "903", "Peek", "Test", "Test"
        def position(self, p, setting): return rule(p).astype(float)
        def holding(self, setting): return "in"
        def cash(self, setting): return "out"
    return Peek()


class QuietLeaks(unittest.TestCase):
    def test_the_shape_of_tomorrow_is_a_leak_too(self):
        rules = {
            "tomorrow closes up": lambda p: p.Close.shift(-1) > p.Open.shift(-1),
            "tomorrow is wilder": lambda p: (p.High / p.Low).shift(-1) > p.High / p.Low,
            "tomorrow is busier": lambda p: p.Volume.shift(-1) > p.Volume,
            "tomorrow closes near its high": lambda p: ((p.Close - p.Low) / (p.High - p.Low)).shift(-1) > 0.5,
        }
        for seed in range(4):
            df = prices.adjust(raw(1100, seed=seed))
            for name, rule in rules.items():
                with self.subTest(name, seed=seed):
                    self.assertIsNotNone(lookahead.leak(df, peek(rule), ASSETS["SPY"]))

    def test_a_peek_that_rarely_matters_is_still_caught(self):
        real = {s.id: s for s in strategy.find(REAL)[0]}
        for seed in range(6):
            df = prices.adjust(raw(1100, seed=seed))
            for name, setting in (("buy_the_dip", 35), ("breakout", (20, 10))):
                rule = lambda p: (real[name].position(p, setting) > 0) & (p.Close.shift(-1) > p.Close)
                with self.subTest(name, seed=seed):
                    self.assertIsNotNone(lookahead.leak(df, peek(rule), ASSETS["SPY"]))

    def test_scrambled_prices_are_still_possible_prices(self):
        df = prices.adjust(raw(400))
        out = lookahead.scramble(df, 200, 1, 20)
        self.assertEqual([p for p in prices.broken(out.assign(Dividends=0.0, Splits=0.0))], [])
        pd.testing.assert_frame_equal(out.iloc[:201], df.iloc[:201])


class Splits(unittest.TestCase):
    def setUp(self):
        self.old = raw(300)

    def with_split(self, rescaled):
        new = raw(301)
        new.iloc[:300] = self.old.to_numpy()
        if rescaled:
            new.iloc[:300, :4] /= 2
        new.iloc[300, :4] = new.iloc[299, :4].to_numpy() / (1 if rescaled else 2)
        new.iloc[300, new.columns.get_loc("Splits")] = 2.0
        return new

    def test_a_split_before_yahoo_rescales_is_refused_then_the_real_one_is_taken(self):
        self.assertIn("split", prices.problems(self.with_split(False), self.old)[0])
        self.assertEqual(prices.problems(self.with_split(True), self.old), [])


class Dividends(unittest.TestCase):
    def paid(self, amount):
        df = raw(300)
        df.iloc[100, df.columns.get_loc("Dividends")] = amount
        return df

    def test_impossible_dividends(self):
        for amount in (-1.0, float("nan"), 500.0):
            with self.subTest(amount):
                self.assertIn("dividend", prices.problems(self.paid(amount), None)[0])
        self.assertEqual(prices.problems(self.paid(1.0), None), [])

    def test_a_dividend_may_move_a_few_days_but_not_change_size(self):
        old, new = self.paid(1.0), self.paid(0.0)
        new.iloc[101, new.columns.get_loc("Dividends")] = 1.0
        self.assertEqual(prices.problems(new, old), [])
        self.assertIn("dividend", prices.problems(self.paid(10.0), old)[0])

    def test_a_split_must_rescale_dividends_too(self):
        old, new = self.paid(1.0), self.paid(1.0)
        new.iloc[:-1, :4] /= 4
        new.iloc[-1, new.columns.get_loc("Splits")] = 4.0
        self.assertIn("dividend", prices.problems(new, old)[0])
        new["Dividends"] /= 4
        self.assertEqual(prices.problems(new, old), [])

    def test_a_dividend_that_vanished(self):
        self.assertIn("dividend", prices.problems(self.paid(0.0), self.paid(1.0))[0])


class Saving(Home):
    def test_huge_changes_are_refused_and_small_ones_are_mentioned(self):
        prices.refresh(feed(only=("SPY",)), NOW)
        def changed(by):
            def download(ticker):
                df = feed(only=("SPY",))(ticker).copy()
                df.iloc[10:14, :4] *= by
                return df
            return download
        self.assertIn("SPY", prices.refresh(changed(3), NOW).problems)
        report = prices.refresh(changed(1.02), NOW)
        self.assertNotIn("SPY", report.problems)
        self.assertIn("4 old closing prices", report.corrected["SPY"])

    def test_a_wrong_latest_price_can_be_corrected(self):
        def day(count, factor):
            def download(ticker):
                df = feed(only=("SPY",))(ticker).iloc[:count].copy()
                df.iloc[1000, :4] *= factor
                return df
            return download
        prices.refresh(day(1001, 1.3), NOW)
        self.assertEqual(prices.refresh(day(1002, 1.0), NOW).problems.get("SPY"), None)

    def test_two_refreshes_at_once(self):
        errors = []
        def go(seed):
            try:
                prices.refresh(feed(seed=seed), NOW, accept=list(ASSETS))
            except Exception as error:
                errors.append(error)
        for _ in range(5):
            threads = [threading.Thread(target=go, args=(s,)) for s in (1, 2, 3)]
            [t.start() for t in threads]
            [t.join() for t in threads]
        self.assertEqual(errors, [])
        self.assertEqual(list((files.home() / "prices").glob(".new*")), [])
        prices.latest().load("SPY")

    def test_a_damaged_status_file_is_not_the_end(self):
        prices.refresh(feed(), NOW)
        for text in ("", "{", "[]"):
            (files.home() / "prices/status.json").write_text(text)
            self.assertEqual(prices.latest().problems, {})
            prices.refresh(feed(), NOW)
        self.assertEqual(json.loads((files.home() / "prices/status.json").read_text())["fingerprint"], prices.latest().fingerprint)


class BadFiles(Folder):
    def test_facts_that_are_not_text_and_files_that_exit(self):
        self.put("good.py", GOOD.format(id="good", number="001"))
        self.put("number.py", GOOD.format(id="n", number="002").replace('"002"', "2"))
        self.put("id.py", GOOD.format(id="n", number="003").replace('"n"', "8"))
        self.put("exits.py", "import sys\nsys.exit()")
        found, errors = strategy.find(self.folder)
        self.assertEqual([s.id for s in found], ["good"])
        self.assertEqual(sorted(errors), ["exits.py", "id.py", "number.py"])


class Stale(Engine):
    def test_an_edited_strategy_is_never_kept(self):
        prices.refresh(feed(), NOW)
        self.run_all()
        path = self.folder / "buy_and_hold.py"
        path.write_text(path.read_text().replace("pd.Series(1.0", "pd.Series(0.0"))
        self.run_all(only="moving_average_cross", ticker="SPY")
        self.assertEqual(self.read("SPY")["strategies"]["buy_and_hold"]["balance"][-1], 1.0)

    def test_the_index_only_claims_what_was_tested(self):
        prices.refresh(feed(), NOW)
        self.run_all()
        old = prices.latest().through["BTC-USD"]
        def longer(ticker):
            df = feed()(ticker)
            extra = raw(len(df) + 1, freq="D" if ASSETS[ticker].always_open else "B", seed=9)
            extra.iloc[:len(df)] = df.to_numpy()
            extra.iloc[-1, :4] = df.iloc[-1, :4].to_numpy()
            return extra
        prices.refresh(longer, NOW)
        self.run_all(ticker="SPY")
        index = self.read("index")
        through = {a["ticker"]: a["through"] for a in index["assets"]}
        self.assertEqual(through["BTC-USD"], old)
        self.assertEqual(through["SPY"], prices.latest().through["SPY"])
        self.assertNotEqual(index["fingerprint"], prices.latest().fingerprint)
        self.run_all()
        self.assertEqual(self.read("index")["fingerprint"], prices.latest().fingerprint)

    def test_too_little_history_is_said_not_written(self):
        def short(ticker):
            return feed()(ticker).iloc[:400] if ticker == "SPY" else feed()(ticker)
        prices.refresh(short, NOW)
        report = self.run_all()
        self.assertIn("two years", report.failed["SPY"]["prices"])
        self.assertEqual([a["ticker"] for a in self.read("index")["assets"]], ["BTC-USD"])

    def test_history_cut_short_takes_its_old_results_away(self):
        prices.refresh(feed(), NOW)
        self.run_all()
        def short(ticker):
            return feed()(ticker).iloc[:400] if ticker == "SPY" else feed()(ticker)
        prices.refresh(short, NOW, accept=["SPY"])
        self.run_all()
        index = self.read("index")
        self.assertEqual([a["ticker"] for a in index["assets"]], ["BTC-USD"])
        self.assertEqual(index["fingerprint"], prices.latest().fingerprint)
