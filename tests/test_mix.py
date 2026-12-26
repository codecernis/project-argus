import json
import unittest

import pandas as pd

from argus.files import write_json
from tests.test_compare import EXAMPLE, Saved, walk

# Two New Years after the first day, which are two resets.
DAYS = ("2024-12-30", "2025-01-02", "2025-12-31", "2026-01-05", "2026-06-30")


class Mixes(Saved):
    def made(self, ticker, balance, cost=0.0, currency="USD", days=DAYS, **strategies):
        """A result whose balances are written out by hand. Comparing needs prices on the same days."""
        days = list(days)
        write_json(self.home / "tickers" / ticker / "result.json", {
            "format": 4, "ticker": ticker, "name": ticker, "kind": "EQUITY", "currency": currency, "cost": cost,
            "price": {"dates": days, "close": [1.0] * len(days)}, "ranges": [], "dates": days, "hold": {"balance": balance},
            "strategies": [{"id": s, "name": s.title(), "description": "", "balance": b} for s, b in strategies.items()]})

    def mix(self, *tickers, weights=(50, 50), strategy="hold", reset=True, currency="USD", range="Max"):
        got = self.ask(*tickers, currency=currency, range=range, mix={"weights": list(weights), "strategy": strategy, "reset": reset})
        self.assertIsNone(got["trouble"])
        return got["mix"]


class Sums(Mixes):
    def test_left_alone_by_hand(self):
        self.made("AAA", [1, 1.2, 1.5], days=DAYS[:3])
        self.made("BBB", [1, 0.9, 0.8], days=DAYS[:3])
        got = self.mix("AAA", "BBB", weights=(60, 40), reset=False)
        self.assertEqual((got["from"], got["to"], got["dates"]), ("2024-12-30", "2025-12-31", list(DAYS[:3])))
        self.assertEqual(got["line"], [100, 108, 122])       # 72 + 36, then 90 + 32
        self.assertEqual(got["today"], [0.737705, 0.262295])       # 90 and 32 of 122
        self.assertEqual((got["resets"], got["cost"], got["drop"], got["note"]), (0, 0, 0, None))
        self.assertAlmostEqual(got["growth"], 0.22)
        self.assertAlmostEqual(got["annual"], 1.22 ** (365.25 / 366) - 1)
        self.assertEqual([(t["ticker"], t["line"]) for t in got["tickers"]], [("AAA", [100, 120, 150]), ("BBB", [100, 90, 80])])
        self.assertAlmostEqual(got["tickers"][1]["growth"], -0.2)
        self.assertAlmostEqual(got["tickers"][1]["drop"], -0.2)

    def test_two_january_resets_by_hand_with_costs_that_differ_by_ticker(self):
        self.made("AAA", [1, 2, 2, 3, 3], cost=10)
        self.made("BBB", [1, 1, 1, 1, 0.5], cost=50)
        got = self.mix("AAA", "BBB")
        # 2025: 100 and 50 become 75 each. 25 moves in each, costing 0.025 + 0.125 = 0.15, so 74.925 each.
        # 2026: 112.3875 and 74.925. 18.73125 moves in each, costing 0.1123875, so 93.60005625 each.
        # Then BBB halves: 93.60005625 + 46.800028125.
        self.assertEqual(got["line"], [100, 149.85, 149.85, 187.2, 140.4])
        self.assertEqual(got["today"], [0.666667, 0.333333])
        self.assertEqual(got["resets"], 2)
        self.assertAlmostEqual(got["cost"], 0.0016)       # 0.15 of 150, and 0.1123875 of 187.3125
        self.assertAlmostEqual(got["growth"], 0.40400084375)
        self.assertAlmostEqual(got["annual"], 1.40400084375 ** (365.25 / 547) - 1)
        self.assertAlmostEqual(got["drop"], -0.25)
        alone = self.mix("AAA", "BBB", reset=False)
        self.assertEqual((alone["line"][-1], alone["resets"], alone["cost"]), (175, 0, 0))

    def test_the_strategys_balances_are_used_and_the_tickers_are_just_held(self):
        self.made("AAA", [1, 2, 3], days=DAYS[:3], momentum=[1, 1.1, 1.3])
        self.made("BBB", [1, 2, 3], days=DAYS[:3], momentum=[1, 0.9, 0.7])
        got = self.mix("AAA", "BBB", weights=(75, 25), strategy="momentum", reset=False)
        self.assertEqual(got["line"], [100, 105, 115])
        self.assertEqual(got["tickers"][0]["line"], [100, 200, 300])

    def test_no_reset_on_a_price_carried_over_a_holiday(self):
        # AAA is shut on 1 January and BBB on the 2nd, so the 3rd is the first day both can trade.
        self.made("AAA", [1, 2, 2, 4], days=("2024-12-31", "2025-01-02", "2025-01-03", "2025-06-30"))
        self.made("BBB", [1, 1, 3, 3], days=("2024-12-31", "2025-01-01", "2025-01-03", "2025-06-30"))
        got = self.mix("AAA", "BBB")
        self.assertEqual(got["dates"], ["2024-12-31", "2025-01-01", "2025-01-02", "2025-01-03", "2025-06-30"])
        self.assertEqual(got["line"], [100, 100, 150, 250, 375])
        self.assertEqual((got["resets"], got["today"]), (1, [0.666667, 0.333333]))

    def test_a_window_that_starts_in_january_waits_for_the_next(self):
        days = ("2025-01-02", "2025-01-03", "2025-06-30", "2026-01-02")
        self.made("AAA", [1, 2, 2, 2], days=days)
        self.made("BBB", [1, 1, 1, 1], days=days)
        got = self.mix("AAA", "BBB")
        self.assertEqual((got["resets"], got["line"], got["today"]), (1, [100, 150, 150, 150], [0.5, 0.5]))
        self.made("AAA", [1, 2, 2], days=days[:3])
        self.made("BBB", [1, 1, 1], days=days[:3])
        got = self.mix("AAA", "BBB")
        self.assertEqual((got["resets"], got["today"]), (0, [0.666667, 0.333333]))

    def test_a_year_with_no_shared_day_in_january_resets_on_the_first_one_after(self):
        self.made("AAA", [1, 2, 2, 2, 4], days=("2025-12-30", "2026-01-28", "2026-02-02", "2026-02-03", "2026-03-02"))
        self.made("BBB", [1, 1, 1, 1, 1], days=("2025-12-30", "2026-01-29", "2026-02-02", "2026-02-03", "2026-03-02"))
        got = self.mix("AAA", "BBB")
        self.assertEqual(got["dates"], ["2025-12-30", "2026-01-29", "2026-02-02", "2026-02-03", "2026-03-02"])      # BBB's price is too old on the 28th
        self.assertEqual((got["resets"], got["line"]), (1, [100, 150, 150, 150, 225]))      # 75 and 75 on 2 February, then 150 + 75

    def test_pence_and_cents(self):
        self.feed.have["GBP=X"] = pd.Series([0.8, 0.78125], index=pd.to_datetime(DAYS[:2]))
        self.made("PPP.L", [1, 1.1], currency="GBp", days=DAYS[:2])
        self.made("ZS=F", [1, 1.2], currency="USX", days=DAYS[:2])
        got = self.mix("PPP.L", "ZS=F")
        # A pound goes from 1.25 to 1.28 dollars, so PPP.L in dollars is 1.1 x 1.28 / 1.25 = 1.1264.
        self.assertEqual([t["line"] for t in got["tickers"]], [[100, 112.64], [100, 120]])
        self.assertEqual((got["line"], got["currency"], got["converted"]), ([100, 116.32], "USD", True))

    def test_one_coin_and_no_rates_stays_in_it_and_says_so(self):
        self.feed.down = True
        self.made("AAA", [1, 2], days=DAYS[:2])
        self.made("BBB", [1, 1], days=DAYS[:2])
        got = self.mix("AAA", "BBB", currency="MYR")
        self.assertEqual((got["converted"], got["line"], got["note"]), (False, [100, 150], "Couldn't get exchange rates, so the mix is in USD."))


class Rare(Mixes):
    def test_a_gap_in_one_cannot_hide_anothers_fall(self):
        self.made("AAA", [1, 1, 0.4, 1, 1], days=("2026-02-02", "2026-02-03", "2026-02-20", "2026-03-02", "2026-03-03"))
        self.made("BBB", [1, 1, 1, 1], days=("2026-02-02", "2026-02-03", "2026-03-02", "2026-03-03"))
        got = self.mix("AAA", "BBB")
        self.assertNotIn("2026-02-20", got["dates"])
        self.assertAlmostEqual(got["tickers"][0]["drop"], -0.6)
        self.assertEqual(got["note"], "The chart leaves out 1 day, because of gaps in BBB's prices.")

    def test_one_with_none_of_the_money_cannot_stop_the_rest(self):
        self.made("AAA", [1, 1, 1, 1, 2], momentum=[1, 1, 1, 1, 2])
        self.made("BBB", [1, 1, 1, 1, 1], momentum=[1, 1, 1, 1, 1])
        self.made("CCC", [1, 1, 1, 1, 1], momentum=[1, 0, 0, 0, 0])
        got = self.mix("AAA", "BBB", "CCC", weights=(50, 50, 0), strategy="momentum")
        self.assertEqual((got["line"][-1], got["today"]), (150, [0.666667, 0.333333, 0]))

    def test_a_mix_that_lost_everything_has_no_shares_left(self):
        self.made("AAA", [1, 1, 1, 1, 1], momentum=[1, 1, 1, 1, 0])
        self.made("BBB", [1, 1, 1, 1, 1], momentum=[1, 1, 1, 1, 1])
        got = self.mix("AAA", "BBB", weights=(100, 0), strategy="momentum", reset=False)
        self.assertEqual((got["today"], got["growth"], got["drop"]), ([0, 0], -1, -1))
        json.dumps(got, allow_nan=False)

    def test_how_often_the_strategy_stood_out(self):
        for ticker, luck, verdict in (("AAA", 0.995, "beats"), ("BBB", 0.6, "maybe luck"), ("CCC", None, "no better")):
            self.made(ticker, [1, 1, 1, 1, 1], momentum=[1, 1, 1, 1, 1])
            path = self.home / "tickers" / ticker / "result.json"
            r = json.loads(path.read_text())
            r["strategies"][0] |= {"luck": luck, "verdict": verdict}
            write_json(path, r)
        self.assertEqual(self.mix("AAA", "BBB", "CCC", weights=(50, 25, 25), strategy="momentum")["stood"], [True, False, None])
        self.assertIsNone(self.mix("AAA", "BBB")["stood"])


class Longer(Mixes):
    def test_all_of_one_ticker_is_that_ticker(self):
        self.book("AAA", walk(seed=1), cost=20)
        self.book("MMM", walk(seed=2), currency="MYR", cost=30)
        saved = json.loads((self.home / "tickers/AAA/result.json").read_text())
        for currency in ("USD", "MYR"):
            for reset in (True, False):
                with self.subTest(currency=currency, reset=reset):
                    got = self.mix("AAA", "MMM", weights=(100, 0), reset=reset, currency=currency, range="5Y")
                    one = got["tickers"][0]
                    self.assertEqual(got["line"], one["line"])
                    self.assertAlmostEqual(got["growth"], one["growth"])
                    self.assertAlmostEqual(got["drop"], one["drop"])
                    self.assertEqual((got["cost"], got["today"]), (0, [1, 0]))
                    self.assertEqual(got["resets"], 5 if reset else 0)
                    at = saved["dates"].index(got["from"])
                    grown = saved["hold"]["balance"][-1] / saved["hold"]["balance"][at]
                    if currency == "MYR":
                        rate = self.feed.have["MYR=X"]
                        grown *= rate[got["to"]] / rate[got["from"]]
                    self.assertAlmostEqual(got["growth"], grown - 1)

    def test_two_copies_of_one_line_equal_it_before_costs(self):
        self.book("AAA", cost=0)
        self.book("BBB", cost=0)
        for weights in ((50, 50), (85, 15)):
            for reset in (True, False):
                got = self.mix("AAA", "BBB", weights=weights, reset=reset, range="5Y")
                self.assertEqual(got["line"], got["tickers"][0]["line"])

    def test_a_young_ticker_moves_the_start_and_is_named(self):
        self.book("AAA", cost=10)
        young = self.book("MP", walk("2020-06-22", seed=3), cost=10)
        got = self.mix("AAA", "MP", range="Max")
        self.assertEqual(got["from"], str(young.index[505].date()))
        self.assertEqual(got["note"], f"Starts {young.index[505]:%B %Y}, not June 2020, because Argus keeps MP's first two years for strategies to learn from, even when you just hold. Anything that fell before then isn't counted.")
        self.assertEqual([t["line"][0] for t in got["tickers"]], [100, 100])
        self.assertIsNone(self.mix("AAA", "MP", range="1Y")["note"])

    def test_a_coin_beside_a_share(self):
        self.book("AAA", cost=10)
        self.book("BTC-USD", walk(freq="D", seed=4), kind="CRYPTOCURRENCY", days=365, cost=25)
        got = self.mix("AAA", "BTC-USD", range="1Y")
        self.assertIn("2026-12-20", got["dates"])          # a Sunday
        at = got["dates"].index("2026-12-20")
        self.assertEqual(got["tickers"][0]["line"][at], got["tickers"][0]["line"][at - 2])
        self.assertEqual(got["resets"], 1)
        self.assertGreater(got["cost"], 0)

    def test_annual_needs_360_days(self):
        self.book("AAA", cost=10)
        self.book("BBB", walk(seed=2), cost=10)
        self.assertIsNone(self.mix("AAA", "BBB", range="YTD")["annual"])
        self.assertIsNotNone(self.mix("AAA", "BBB", range="1Y")["annual"])

    def test_nothing_after_the_last_day_changes_an_earlier_figure(self):
        long = walk(seed=1)
        self.book("AAA", long, cost=10)
        self.book("BBB", walk(seed=2, end="2026-06-30"), cost=10)
        first = self.mix("AAA", "BBB", currency="MYR", range="5Y")
        self.assertEqual(first["to"], "2026-06-30")
        later = long.copy()
        later["2026-07-01":] *= 3
        self.book("AAA", later, cost=10)
        self.assertEqual(self.mix("AAA", "BBB", currency="MYR", range="5Y"), first)


class Refusals(Mixes):
    def refused(self, words, tickers=("AAA", "BBB"), currency="USD", **mix):
        asked = {"weights": [50, 50], "strategy": "hold", "reset": True} | mix
        got = self.ask(*tickers, currency=currency, range="Max", mix=asked)
        self.assertEqual(got, {"id": 7, "trouble": words})

    def test_how_many(self):
        for t in "ABCDE":
            self.made(t, [1, 1], days=DAYS[:2])
        self.refused("A mix takes two to four tickers.", tuple("ABCDE"), weights=[20] * 5)
        self.refused("Comparing needs two tickers or more.", ("A",), weights=[100])

    def test_weights_and_reset(self):
        self.made("AAA", [1, 1], days=DAYS[:2])
        self.made("BBB", [1, 1], days=DAYS[:2])
        words = "A mix needs a weight for each ticker, in steps of 5 that add up to 100."
        for weights in ([100], [50, 30, 20], [52, 48], [50, 45], [105, -5], [50.0, 50.0], "half"):
            with self.subTest(weights=weights):
                self.refused(words, weights=weights)
        self.refused(words, reset="yes")

    def test_a_strategy_one_of_them_was_not_tested_with(self):
        self.made("AAA", [1, 1], days=DAYS[:2], momentum=[1, 1])
        self.made("BBB", [1, 1], days=DAYS[:2])
        self.refused("BBB wasn't tested with Momentum.", strategy="momentum")
        self.refused("Argus doesn't have that strategy for these tickers.", strategy="nothing")

    def test_different_currencies_and_no_rates(self):
        self.feed.down = True
        self.made("AAA", [1, 1], days=DAYS[:2])
        self.made("BBB", [1, 1], days=DAYS[:2], currency="MYR")
        self.refused("A mix has to be in one currency, and Argus couldn't get the exchange rates. Connect to the internet and try again.")

    def test_a_currency_yahoo_does_not_say(self):
        self.made("AAA", [1, 1], days=DAYS[:2])
        self.made("BBB", [1, 1], days=DAYS[:2], currency="")
        self.refused("A mix has to be in one currency, and Yahoo doesn't say what BBB is in.")

    def test_a_balance_at_nothing(self):
        self.made("AAA", [1, 1, 1], days=DAYS[:3], momentum=[1, 1, 1])
        self.made("BBB", [1, 1, 1], days=DAYS[:3], momentum=[0, 0, 0])
        self.refused("BBB had already lost everything when these days start, so there's nothing to mix.", strategy="momentum")
        self.made("BBB", [1, 1, 1], days=DAYS[:3], momentum=[1, 0, 0])
        self.refused("BBB had lost everything by January 2025, so it can't be reset. Only Leave it alone can show this.", strategy="momentum")
        self.assertEqual(self.mix("AAA", "BBB", strategy="momentum", reset=False)["line"], [100, 50, 50])

    def test_too_few_days(self):
        self.made("AAA", [1], days=DAYS[:1])
        self.made("BBB", [1], days=DAYS[:1])
        self.refused("These tickers share too few days to compare.")
        self.made("AAA", [1, 1], days=DAYS[:2])
        self.made("BBB", [1, 1], days=DAYS[:2])
        path = self.home / "tickers/BBB/result.json"
        write_json(path, json.loads(path.read_text()) | {"dates": [DAYS[1]], "hold": {"balance": [1]}})
        self.refused("BBB's tested results start too late to share with AAA's. Take one of them out.")


class Contract(Mixes):
    def test_the_answer_has_the_examples_keys(self):
        self.book("NVDA", walk("2000-01-03"), cost=10)
        self.book("1155.KL", walk("2000-01-03", seed=2), currency="MYR", cost=30)
        got = self.ask("NVDA", "1155.KL", currency="MYR", mix={"weights": [60, 40], "strategy": "hold", "reset": True})
        want = EXAMPLE["mix"]
        self.assertEqual(set(got), set(want))
        self.assertEqual(set(got["mix"]), set(want["mix"]))
        self.assertEqual(set(got["mix"]["tickers"][0]), set(want["mix"]["tickers"][0]))
        for key, value in want["mix"].items():
            if value is not None:
                self.assertIsInstance(got["mix"][key], (int, float) if isinstance(value, (int, float)) and not isinstance(value, bool) else type(value), key)
        json.dumps(got, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
