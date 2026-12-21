import tempfile
import unittest
from pathlib import Path

import pandas as pd

from argus import strategy, walk
from argus.assets import Asset
from argus.strategy import Strategy
from tests.helpers import raw
from tests.test_walk import adjusted

REAL = Path(__file__).resolve().parent.parent / "strategies"
FUND = Asset("X", "Made up", 252, 10)
GOOD = '''from argus.strategy import Strategy
class A(Strategy):
    id, number, name, kind, description = "{id}", "{number}", "A", "Trend", "Text."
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
    def test_the_real_ones_load(self):
        found, errors = strategy.find(REAL)
        self.assertEqual(errors, {})
        self.assertEqual([s.id for s in found][:2], ["buy_and_hold", "moving_average_cross"])

    def test_broken_files_are_named_and_the_rest_load(self):
        self.put("good.py", GOOD.format(id="good", number="001"))
        self.put("typo.py", "def oops(:")
        self.put("nameless.py", GOOD.format(id="x", number="002").replace('"A", "Trend"', '"", "Trend"'))
        self.put("empty.py", "x = 1")
        self.put("zz_same_id.py", GOOD.format(id="good", number="003"))
        self.put("zz_same_number.py", GOOD.format(id="other", number="001"))
        self.put("_notes.py", "def oops(:")
        found, errors = strategy.find(self.folder)
        self.assertEqual([s.id for s in found], ["good"])
        self.assertEqual(sorted(errors), ["empty.py", "nameless.py", "typo.py", "zz_same_id.py", "zz_same_number.py"])
        self.assertIn("name", errors["nameless.py"])
        self.assertIn("already used", errors["zz_same_id.py"])


class Fixed(Strategy):
    id, number, name, kind, description = "fixed", "901", "Fixed", "Test", "Test"
    settings = [0.0, 1.0]

    def position(self, prices, setting):
        return pd.Series(setting, index=prices.index)

    def holding(self, setting): return "in"
    def cash(self, setting): return "out"


class Defaults(unittest.TestCase):
    def test_fit_picks_the_best_past_setting(self):
        self.assertEqual(Fixed().fit(adjusted(600, drift=0.003), 504, FUND), 1.0)
        self.assertEqual(Fixed().fit(adjusted(600, drift=-0.003), 504, FUND), 0.0)

    def test_reasons_follow_the_position(self):
        out = walk.walk_forward(adjusted(700, drift=0.003), Fixed(), FUND)
        self.assertEqual(set(out.reason), {"in"})

    def test_bad_positions_are_refused(self):
        for value, word in ((1.5, "between 0 and 1"), (-0.5, "between 0 and 1"), (float("nan"), "no position")):
            s = Fixed()
            s.settings = [value]
            with self.subTest(value), self.assertRaisesRegex(ValueError, word):
                walk.walk_forward(adjusted(700), s, FUND)


class Real(unittest.TestCase):
    def test_moving_average_cross(self):
        cross = {s.id: s for s in strategy.find(REAL)[0]}["moving_average_cross"]
        self.assertEqual(cross.settings, [(10, 50), (20, 100), (50, 200)])
        up = pd.DataFrame({"Close": range(1, 121)}, dtype=float)
        got = cross.position(up, (10, 50))
        self.assertEqual(got.iloc[:49].sum(), 0)                 # not enough days yet
        self.assertTrue((got.iloc[49:] == 1).all())
        self.assertEqual(cross.position(up.iloc[::-1], (10, 50)).sum(), 0)
