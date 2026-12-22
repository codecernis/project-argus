import unittest

import numpy as np
import pandas as pd

from argus import walk
from argus.market import Market
from argus.strategy import Fitted, Strategy
from tests.made_up import prices

FUND = Market(252, 10)


class Spy(Strategy):
    """Remembers what it was shown."""
    id, name, description = "spy", "Spy", "Test"

    def __init__(self):
        self.fits, self.decides = [], []

    def fit(self, past, rows, market):
        self.fits.append((past.index[0], past.index[-1], rows))
        return Fitted(len(self.fits), f"fit {len(self.fits)}", float(len(self.fits)))

    def decide(self, seen, model):
        self.decides.append((seen.index[-1], model))
        return pd.DataFrame({"position": 1.0, "reason": f"model {model}", "extra": 1}, index=seen.index)


class Leaning(Strategy):
    """Holds as much as its setting says, so the choice shows up in the decisions."""
    id, name, description = "leaning", "Leaning", "Test"
    settings = [5, 10, 20, 40]

    def position(self, p, setting):
        return (p.Close > p.Close.rolling(setting).mean()) * (0.5 + setting / 100)

    def holding(self, setting):
        return f"in {setting}"

    def cash(self, setting):
        return f"out {setting}"


class WalkForward(unittest.TestCase):
    def test_blocks_and_what_fit_is_shown(self):
        df, spy = prices(700), Spy()
        out, windows = walk.walk_forward(df, spy, FUND)
        self.assertEqual(out.index[0], df.index[504])
        self.assertEqual(out.index[-1], df.index[-1])
        self.assertFalse(out.index.has_duplicates)
        self.assertEqual(list(out.columns), ["position", "reason"])
        self.assertEqual([f[1] for f in spy.fits], [df.index[i] for i in (504, 567, 630, 693)])
        self.assertEqual(spy.decides, [(df.index[i], n) for n, i in enumerate((566, 629, 692, 699), 1)])
        self.assertEqual({f[2] for f in spy.fits}, {504})

    def test_windows(self):
        df = prices(700)
        _, windows = walk.walk_forward(df, Spy(), FUND)
        day = lambda i: str(df.index[i].date())
        self.assertEqual(windows[0], {"learned_from": day(1), "from": day(504), "to": day(566),
                                      "setting": "fit 1", "promised": 1.0})
        self.assertEqual(windows[-1], {"learned_from": day(190), "from": day(693), "to": day(699),
                                       "setting": "fit 4", "promised": 4.0})

    def test_warm_up_is_at_most_300_earlier_days(self):
        df, spy = prices(1000), Spy()
        walk.walk_forward(df, spy, FUND)
        last_fit = 504 + 63 * 7
        self.assertEqual(spy.fits[7][0], df.index[last_fit - 504 - 300 + 1])

    def test_too_little_history(self):
        with self.assertRaisesRegex(ValueError, "two years"):
            walk.walk_forward(prices(400), Spy(), FUND)

    def test_settings_are_chosen_without_any_later_data(self):
        df = prices(1200)
        other = df.copy()
        n = 850
        other.iloc[n:] = prices(1200, seed=9, drift=-0.003).iloc[n:]
        (one, a), (two, b) = (walk.walk_forward(d, Leaning(), FUND) for d in (df, other))
        early = [w for w in a if w["to"] < str(df.index[n].date())]
        self.assertGreater(len(early), 3)
        self.assertEqual(early, b[:len(early)])
        pd.testing.assert_frame_equal(one.loc[:df.index[n - 1]], two.loc[:df.index[n - 1]])
        self.assertNotEqual(a, b)                                     # and the change did matter later

    def test_what_fit_picks_is_what_decide_uses(self):
        out, windows = walk.walk_forward(prices(1200), Leaning(), FUND)
        self.assertGreater(len({w["setting"] for w in windows}), 1)
        for w in windows:
            block = out.loc[w["from"]:w["to"]]
            self.assertEqual({r.split()[1] for r in block.reason}, {w["setting"]})
            self.assertLessEqual(set(block.position), {0.0, 0.5 + int(w["setting"]) / 100})


class Simulate(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"Open": [100.0, 100, 110, 99, 99, 99]}, index=pd.date_range("2024-01-01", periods=6))

    def position(self, *values):
        return pd.Series(values, index=self.df.index, dtype=float)

    def test_decide_at_close_trade_at_next_open(self):
        got = walk.simulate(self.df, self.position(1, 0, 0, 0, 0, 0), 0)
        np.testing.assert_allclose(got.returns, [0.10, 0, 0, 0])
        got = walk.simulate(self.df, self.position(0, 1, 0, 0, 0, 0), 0)
        np.testing.assert_allclose(got.returns, [0, -0.10, 0, 0])

    def test_holding_matches_the_opens(self):
        df = prices(900)
        got = walk.simulate(df, pd.Series(1.0, index=df.index), 0)
        self.assertAlmostEqual((1 + got.returns).prod(), df.Open.iloc[-1] / df.Open.iloc[1], places=10)
        self.assertEqual(got.trades, 1)

    def test_small_changes_are_skipped_but_selling_out_is_not(self):
        got = walk.simulate(self.df, self.position(0.50, 0.54, 0.56, 0.04, 0, 0), 0)
        self.assertEqual(got.held.tolist(), [0.50, 0.50, 0.56, 0.04])
        got = walk.simulate(self.df, self.position(0.05, 0.0, 0.04, 0, 0, 0), 0)
        self.assertEqual(got.held.tolist(), [0.05, 0, 0, 0])

    def test_cost_is_on_the_amount_traded(self):
        flat = pd.DataFrame({"Open": 100.0}, index=self.df.index)
        got = walk.simulate(flat, self.position(1, 1, 0.5, 0.5, 0, 0), 10)
        np.testing.assert_allclose(got.returns, [-0.001, 0, -0.0005, 0], atol=1e-15)


if __name__ == "__main__":
    unittest.main()
