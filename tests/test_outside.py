"""Faults found by the outside agent that tried to break Argus 5."""
import json
import os
import signal
import subprocess
import sys
import time
import unittest
from datetime import timedelta

import numpy as np
import pandas as pd

from argus import data, lookahead, report, strategy
from tests import made_up, test_data, test_report
from tests.test_data import LATER, NOW, PRICES, made, put
from tests.test_lookahead import FUND, peek

LEARNER = '''from argus.strategy import Fitted, Strategy
import numpy as np, pandas as pd
class Odd(Strategy):
    name, description = "Odd", "Text."
    def fit(self, past, rows, market): return Fitted(None, {setting}, {promised})
    def decide(self, prices, model):
        return pd.DataFrame({{"position": 1.0, "reason": "in"}}, index=prices.index){rows}
'''


def recent(days=1400, now=NOW):
    """Prices that end the day before `now`."""
    df = made(days)
    df.index = pd.bdate_range(end=pd.Timestamp(now.date()) - timedelta(days=1), periods=days, name="Date")
    return df


class Prices(test_data.Home):
    def test_prices_that_stopped_are_said(self):
        got = self.get(made(1400))
        last = data.day(made(1400).index[-1])
        self.assertIn(f"The newest price is from {last}, so the latest decision is out of date.", got.notes)
        self.assertFalse([n for n in self.get(recent(), ticker="NEW").notes if "newest" in n])

    def test_a_short_download_is_waited_out_then_used(self):
        old = recent(1500)
        self.get(old)
        now = LATER + timedelta(days=2)
        soon = recent(1400, now)
        got = self.get(soon, now)
        self.assertEqual(len(got.frame), 1500)
        self.assertTrue(any(data.day(old.index[-1]) in n for n in got.notes), got.notes)
        later = NOW + timedelta(days=30)
        got = self.get(recent(1400, later), later)
        self.assertEqual(got.frame.index[-1], recent(1400, later).index[-1])
        self.assertTrue(any("dropped" in n for n in got.notes), got.notes)

    def test_dividends_on_days_left_out_are_paid_the_next_day(self):
        df = made(1400)
        put(df, 700, "Dividends", 2.0)
        put(df, 700, "Open", np.nan)
        put(df, 800, "Dividends", 3.0)
        df.iloc[800, df.columns.get_indexer(PRICES)] = np.nan
        got = self.get(df).frame.Dividends
        self.assertEqual((got[df.index[701]], got[df.index[801]], got.sum()), (2.0, 3.0, 5.0))

    def test_opens_that_repeat_the_last_close_are_said(self):
        df = made(1400)
        df["Open"] = df.Close * 1.002
        self.assertFalse([n for n in self.get(df).notes if "open" in n])
        df.iloc[1::2, 0] = df.Close.iloc[:-1:2].to_numpy()
        self.assertTrue(any(n.startswith("On 50% of days the open") for n in self.get(df, ticker="IDX").notes))

    def test_a_new_day_at_the_exchange_downloads_again(self):
        df = made(1400)
        nine, two = NOW.replace(hour=1), NOW.replace(hour=6)      # 09:00 and 14:00 in Kuala Lumpur; midnight in New York is between
        self.get(df, nine)
        self.get(df, two)
        self.assertEqual(self.calls, 2)

    def test_a_dot_for_a_dash_gets_a_hint(self):
        self.assertIn("Try BRK-B.", self.refused(data.unknown("BRK.B"), ticker="BRK.B"))
        self.assertIn("stopped trading", self.refused(data.unknown("TWTR"), ticker="TWTR"))


class Peeking(unittest.TestCase):
    def test_answers_saved_from_an_earlier_look(self):
        kept = {}
        def rule(p):
            if not p.index.isin(kept.get(p.index[0], p.iloc[:0]).index).all():
                kept[p.index[0]] = p.Close.shift(-1) > p.Close
            return kept[p.index[0]].reindex(p.index)
        self.assertIsNotNone(lookahead.leak(made_up.prices(1100), peek(rule), FUND))

    def test_a_fixed_price_is_a_leak(self):
        for rule in (lambda p: p.Close > 1000, lambda p: p.Close < 5):
            self.assertIn("multiplied", lookahead.leak(made_up.prices(1100), peek(rule), FUND) or "")


class Verdict(unittest.TestCase):
    def test_losing_money_or_never_trading_is_no_better(self):
        for made_money in (-0.9, 0.0):
            self.assertEqual(report.verdict(0.0, -0.5, 0.99, made_money), "no better")
        self.assertEqual(report.verdict(1.0, 0.5, 0.995, 0.2), "beats")


class Odd(test_report.Home):
    def odd(self, setting='"x"', promised="1.0", rows=""):
        (self.folder / "odd.py").write_text(LEARNER.format(setting=setting, promised=promised, rows=rows))
        return self.run_one()

    def test_odd_settings_and_scores_are_made_plain(self):
        for setting, promised in (("5", "float('nan')"), ("np.int64(5)", "np.float32(1.5)")):
            with self.subTest(setting):
                r = self.odd(setting, promised)
                self.assertEqual(r["failed"], {})
                window = self.read("AAA/result.json")["strategies"][1]["windows"][0]
                self.assertEqual(window["setting"], "5")
                self.assertIn(window["promised"], (None, 1.5))

    def test_the_wrong_days_fail_alone(self):
        for rows in (".iloc[:-3]", ".iloc[::-1]"):
            with self.subTest(rows):
                self.assertEqual(self.odd(rows=rows)["failed"], {"Odd": "didn't give one decision for each day"})

    def test_tiny_balances_are_kept(self):
        self.assertEqual(report.balance(pd.Series([-0.99999, -0.99999, 0.5]))[1:], [1e-05, 1e-10, 1.5e-10])

    def test_one_damaged_result_spoils_nothing(self):
        self.run_one()
        (self.home / "tickers/BAD").mkdir()
        (self.home / "tickers/BAD/result.json").write_text('{"format": 2}')
        self.assertEqual([t["ticker"] for t in report.index()["tickers"]], ["AAA"])

    def test_results_from_5_0_stay_listed(self):
        self.run_one()
        path = self.home / "tickers/AAA/result.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"format": 1}))
        self.assertEqual([t["ticker"] for t in report.index()["tickers"]], ["AAA"])

    def test_check_says_what_it_skipped(self):
        self.odd(rows=".iloc[:-1]")
        self.assertEqual(self.argus("check", "AAA"), 0)
        self.assertIn("Not checked: Odd", self.said[-1])

    def test_faults_are_one_line_for_every_command(self):
        self.run_one()
        (self.home / "argus.db").write_bytes(b"not a database" * 100)
        self.assertEqual(self.argus("run", "AAA"), 1)
        self.assertIn("is damaged, so put a backup back", self.said[-1])
        self.assertEqual(self.argus("check", "AAA"), 1)
        self.assertIn("is damaged, so put a backup back", self.said[-1])
        self.assertEqual(self.argus("new", "x" * 300), 1)
        self.assertNotIn("\n", "".join(self.said))

    def test_names_python_keeps_for_itself(self):
        for name in ("None", "True"):
            self.assertEqual(self.argus("new", name), 0)
        self.assertEqual(strategy.find(self.folder)[1], {})

    def test_dataclasses_load(self):
        (self.folder / "dc.py").write_text("from __future__ import annotations\nfrom dataclasses import dataclass\n@dataclass\nclass P:\n    a: int = 1\n"
                                           + (self.folder / "momentum.py").read_text())
        self.assertEqual(strategy.find(self.folder)[1], {})

    def test_stopping_a_check_leaves_nothing_behind(self):
        code = ("import os, time\nfrom concurrent.futures import ProcessPoolExecutor\nfrom argus.cli import follow\n"
                "if __name__ == '__main__':\n"
                "    pool = ProcessPoolExecutor(2, initializer=follow)\n"
                "    print(*[pool.submit(os.getpid).result() for _ in range(1)], flush=True)\n"
                "    pool.submit(time.sleep, 60).result()\n")
        script = self.home / "s.py"
        script.write_text(code)
        p = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        worker = int(p.stdout.readline())
        p.kill()
        p.wait()
        p.stdout.close()
        for _ in range(60):
            try:
                os.kill(worker, 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)
        os.kill(worker, signal.SIGKILL)
        self.fail("the worker outlived its parent")


if __name__ == "__main__":
    unittest.main()
