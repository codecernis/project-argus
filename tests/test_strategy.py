import tempfile
import unittest
from pathlib import Path

import pandas as pd

from argus import market, strategy, walk
from argus.market import Market
from argus.strategy import Fitted, Strategy
from tests.made_up import prices

FUND = Market(252, 10)
GOOD = '''from argus.strategy import Strategy
class A(Strategy):
    name, description = "{name}", "Text."
    def position(self, prices, setting): return prices.Close * 0
    def holding(self, setting): return "in"
    def cash(self, setting): return "out"
'''


class Folder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def put(self, name, text):
        (self.folder / name).write_text(text)


class Find(Folder):
    def test_sorted_by_name_with_id_from_the_file_and_a_fingerprint(self):
        self.put("a_file.py", GOOD.format(name="Zebra"))
        self.put("b_file.py", GOOD.format(name="Apple"))
        found, errors = strategy.find(self.folder)
        self.assertEqual(errors, {})
        self.assertEqual([(s.id, s.name) for s in found], [("b_file", "Apple"), ("a_file", "Zebra")])
        self.assertEqual(len(found[0].code), 16)
        self.assertNotEqual(found[0].code, found[1].code)

    def test_broken_files_are_named_and_the_rest_load(self):
        self.put("good.py", GOOD.format(name="Good"))
        self.put("typo.py", "def oops(:")
        self.put("nameless.py", GOOD.format(name=""))
        self.put("number.py", GOOD.format(name="N").replace('"N"', "2"))
        self.put("silent.py", GOOD.format(name="S").replace('"Text."', '""'))
        self.put("empty.py", "x = 1")
        self.put("exits.py", "import sys\nsys.exit()")
        self.put("crashes.py", "raise RuntimeError('first\\nsecond')")
        self.put("no_settings.py", GOOD.format(name="X") + "    settings = []\n")
        self.put("slides.py", GOOD.format(name="X") + "    sliders = [3]\n")
        self.put("_notes.py", "def oops(:")
        found, errors = strategy.find(self.folder)
        self.assertEqual([s.id for s in found], ["good"])
        self.assertEqual(sorted(errors), ["crashes.py", "empty.py", "exits.py", "nameless.py", "no_settings.py",
                                          "number.py", "silent.py", "slides.py", "typo.py"])
        self.assertEqual(errors["nameless.py"], "has no name")
        self.assertEqual(errors["silent.py"], "has no description")
        self.assertIn("quotes", errors["number.py"])
        self.assertIn("line 1", errors["typo.py"])
        for text in errors.values():
            self.assertNotIn("\n", text)


class Fixed(Strategy):
    id, name, description = "fixed", "Fixed", "Test"
    settings = [0.0, 1.0]

    def position(self, prices, setting):
        return pd.Series(setting, index=prices.index)

    def holding(self, setting): return "in"
    def cash(self, setting): return "out"


class Defaults(unittest.TestCase):
    def test_fit_picks_the_best_past_setting_and_says_what_it_promised(self):
        up = Fixed().fit(prices(600, drift=0.003), 504, FUND)
        self.assertIsInstance(up, Fitted)
        self.assertEqual((up.model, up.setting), (1.0, "1.0"))
        self.assertGreater(up.promised, 1)
        down = Fixed().fit(prices(600, drift=-0.003), 504, FUND)
        self.assertEqual((down.model, down.promised), (0.0, 0.0))

    def test_one_setting_and_none(self):
        class Plain(Fixed):
            settings = [None]
            def position(self, p, setting): return pd.Series(0.0, index=p.index)
        got = Plain().fit(prices(600), 504, FUND)
        self.assertEqual(got, Fitted(None, "", 0.0))

    def test_reasons_follow_the_position(self):
        out, _ = walk.walk_forward(prices(700, drift=0.003), Fixed(), FUND)
        self.assertEqual(set(out.reason), {"in"})
        self.assertEqual(list(Fixed().decide(prices(10), 0.0).columns), ["position", "reason"])

    def test_bad_positions_are_refused(self):
        for value, word in ((1.5, "between 0 and 1"), (-0.5, "between 0 and 1"), (float("nan"), "no position")):
            s = Fixed()
            s.settings = [value]
            with self.subTest(value), self.assertRaisesRegex(ValueError, word):
                walk.walk_forward(prices(700), s, FUND)


class DaysInYear(unittest.TestCase):
    def test_weekends(self):
        self.assertEqual(market.days_in_year((prices(100)).index), 252)
        self.assertEqual(market.days_in_year((prices(100, freq="D")).index), 365)
        odd = prices(300)
        saturday = odd.iloc[[200]].set_axis([pd.Timestamp("2020-10-10")])
        self.assertEqual(market.days_in_year((pd.concat([odd, saturday]).sort_index()).index), 252)   # one special session


if __name__ == "__main__":
    unittest.main()
