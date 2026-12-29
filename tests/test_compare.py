import json
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from argus import cli, compare, data, rates, stock, store
from argus.files import write_json
from tests.test_rates import closes
from tests.test_report import FACTS, Home

NOW = datetime(2026, 12, 26, 12, tzinfo=timezone.utc)
EXAMPLE = json.loads((Path(__file__).parent / "examples/compare.json").read_text())


def walk(start="2019-01-01", end="2026-12-24", freq="B", seed=1, first=100.0):
    days = pd.date_range(start, end, freq=freq)
    moves = np.random.default_rng(seed).normal(0.0003, 0.012, len(days))
    return pd.Series(first * np.exp(np.cumsum(moves) - moves[0]), index=days).round(4)


def flat(value, start="2003-12-01", end="2026-12-24"):
    days = pd.date_range(start, end, freq="B")
    return pd.Series(float(value), index=days)


class Feed:
    def __init__(self, **have):
        self.have, self.asked, self.down = {f"{k}=X": v for k, v in have.items()}, [], False

    def __call__(self, ticker):
        self.asked.append(ticker)
        if self.down or ticker not in self.have:
            raise data.Offline("no network")
        return closes(self.have[ticker])


class Saved(Home):
    def setUp(self):
        super().setUp()
        self.now = NOW
        self.feed = Feed(MYR=walk("2003-12-01", seed=8, first=3.8), SGD=walk("2000-01-03", seed=9, first=1.7),
                         GBP=flat(0.8), ZAR=flat(18))
        self.books = compare.Books()
        self.rates = rates.Rates(self.feed, lambda: self.now)

    def book(self, ticker, close=None, currency="USD", kind="EQUITY", days=252, skip=504, strategies=("momentum",), **change):
        """A result.json with just what comparing reads."""
        close = walk() if close is None else close
        dates = [str(d.date()) for d in close.index]
        line = [float(f"{x:.8g}") for x in close.iloc[skip + 1:] / close.iloc[skip + 1]] if len(close) > skip + 1 else []
        result = {"format": 4, "ticker": ticker, "name": f"{ticker} Inc", "kind": kind, "currency": currency, "days": days,
                  "through": dates[-1], "ran": "2026-12-26T03:00:00+00:00", "notes": [], "lately": {"close": float(close.iloc[-1])},
                  "company": None, "price": {"dates": dates, "close": [float(f"{x:.6g}") for x in close]},
                  "ranges": stock.ranges(pd.DataFrame({"Close": close}), days), "dates": dates[skip + 1:],
                  "hold": {"balance": line},
                  "strategies": [{"id": s, "name": s.title(), "description": f"About {s}.", "balance": [x * x for x in line], "luck": 0.5, "verdict": "no better"}
                                 for s in strategies]} | change
        write_json(self.home / "tickers" / ticker / "result.json", result)
        return close

    def ask(self, *tickers, currency="USD", range="5Y", **more):
        return compare.answer({"id": 7, "tickers": list(tickers), "currency": currency, "range": range, **more}, self.books, self.rates)

    def ticker(self, got, name):
        return next(t for t in got["tickers"] if t["ticker"] == name)


class Figures(Saved):
    def test_results_whose_prices_are_gone_say_so(self):
        """The saved figures still stand, but nothing can check them."""
        held = store.save_prices("AAA", closes(walk())[0], FACTS, NOW)
        self.book("AAA", data=held)
        self.book("BBB", cost=5)            # from before results named any
        clean = self.ask("AAA", "BBB")
        self.assertFalse(any("no longer" in note for note in clean["notes"]))
        self.book("AAA", data=held + 1, cost=5)
        said = "AAA was tested with prices Argus no longer holds, so test it again."
        self.assertEqual(self.ask("AAA", "BBB"), clean | {"notes": [*clean["notes"], said]})
        for ticker in "CDEFG":
            self.book(ticker * 3, data=99)
        self.assertEqual(self.ask("AAA", "BBB", *(t * 3 for t in "CDEFG"))["notes"][-1],
                         "AAA, CCC, DDD, EEE, FFF and GGG were tested with prices Argus no longer holds, so test them again.")
        mixed = self.ask("AAA", "BBB", mix={"weights": [50, 50], "strategy": "hold", "reset": True})["mix"]
        self.assertTrue(mixed["note"].endswith(said))
        (self.home / "argus.db").write_bytes(b"rubbish" * 999)
        self.assertIn("damaged", self.ask("AAA", "BBB")["notes"][-1])
        (self.home / "argus.db").unlink()
        store.lock(self.home / "argus.db").unlink()
        store.save_prices("AAA", closes(walk())[0], FACTS, NOW)
        (self.home / "argus.db").write_bytes((self.home / "argus.db").read_bytes().replace(b"fetch_of", b"fet\xb1h_of"))
        self.assertIn("damaged", self.ask("AAA", "BBB")["notes"][-1])

    def test_own_figures_equal_the_saved_ranges_when_nothing_was_shortened(self):
        self.book("AAA", walk(seed=1))
        self.book("BBB", walk(seed=2))
        for name in ("YTD", "1Y", "5Y", "Max"):
            got = self.ask("AAA", "BBB", range=name)
            for t in got["tickers"]:
                with self.subTest(name, ticker=t["ticker"]):
                    saved = json.loads((self.home / "tickers" / t["ticker"] / "result.json").read_text())
                    want = next(r for r in saved["ranges"] if r["id"] == name)
                    self.assertEqual((t["growth"], t["drop"], t["swing"]), (want["change"], want["ride"]["drop"], want["ride"]["swing"]))
                    self.assertEqual(t["page"], {"from": saved["price"]["dates"][want["from"]], "to": "2026-12-24",
                                                 "growth": want["change"], "drop": want["ride"]["drop"]})
                    self.assertEqual((got["from"], got["to"], got["notes"]), (t["page"]["from"], "2026-12-24", []))
                    self.assertEqual((len(t["line"]), t["line"][0]), (len(got["dates"]), 100))
                    self.assertAlmostEqual(t["line"][-1] / 100 - 1, t["growth"], places=4)
                    self.assertEqual(t["price"], saved["price"]["close"][-1])
                    self.assertEqual((t["growth_in"], t["drop_in"], t["rate"], t["price_in"]), (None, None, None, None))
        self.assertEqual(got["rates"], [])

    def test_own_growth_times_the_rate_is_growth_in_the_comparison_currency(self):
        close = self.book("AAA", walk(seed=1))
        self.book("MMM", walk(seed=2), currency="MYR")
        got = self.ask("AAA", "MMM", currency="MYR")
        aaa, mmm, myr = self.ticker(got, "AAA"), self.ticker(got, "MMM"), self.feed.have["MYR=X"]
        start, end = pd.Timestamp(got["from"]), pd.Timestamp(got["to"])
        self.assertAlmostEqual(aaa["rate"], myr[end] / myr[start] - 1)
        self.assertAlmostEqual(1 + aaa["growth_in"], (1 + aaa["growth"]) * (1 + aaa["rate"]))
        worth = (close * myr)[start:end].dropna()
        self.assertAlmostEqual(aaa["line"][-1] / 100 - 1, worth.iloc[-1] / worth.iloc[0] - 1, places=4)
        self.assertAlmostEqual(aaa["drop_in"], (worth / worth.cummax() - 1).min(), places=4)
        self.assertEqual((mmm["growth_in"], mmm["rate"], mmm["price_in"]), (None, None, None))
        self.assertEqual(got["rates"], [{"currency": "USD", "rate": float(f"{myr.iloc[-1]:.6g}"), "date": "2026-12-24"}])
        self.assertAlmostEqual(aaa["price_in"], aaa["price"] * myr.iloc[-1], delta=aaa["price_in"] * 1e-5)

    def test_pence_and_cents(self):
        self.book("PPP.L", currency="GBp")
        self.book("ZS=F", currency="USX", kind="FUTURE")
        got = self.ask("PPP.L", "ZS=F", currency="USD")
        pence, cents = got["tickers"]
        self.assertEqual((pence["coin"], cents["coin"]), ("GBP", "USD"))
        self.assertAlmostEqual(pence["price_in"], pence["price"] / 100 / 0.8, places=3)
        self.assertEqual((cents["price_in"], cents["growth_in"]), (None, None))
        self.assertEqual(got["rates"], [{"currency": "GBP", "rate": 1.25, "date": "2026-12-24"}])

    def test_an_index_has_no_price_in_another_currency(self):
        self.book("^GSPC", kind="INDEX")
        self.book("AAA")
        index, share = self.ask("^GSPC", "AAA", currency="MYR")["tickers"]
        self.assertIsNone(index["price_in"])
        self.assertIsNotNone(index["growth_in"])
        self.assertIsNotNone(share["price_in"])


class Days(Saved):
    def test_holidays_are_carried_7_days_and_never_backwards(self):
        days = np.array(["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-20"], "datetime64[D]")
        one = days, np.array([1.0, 2.0, 3.0, 4.0])
        two = np.array(["2026-01-02", "2026-01-20"], "datetime64[D]"), np.array([10.0, 20.0])
        got, (a, b) = compare.shared([one, two], days[0], days[-1])
        self.assertEqual([str(d) for d in got], ["2026-01-02", "2026-01-05", "2026-01-20"])
        self.assertEqual((list(a), list(b)), ([2, 3, 4], [10, 10, 20]))

    def test_a_gap_over_7_days_is_left_out(self):
        close = walk()
        self.book("AAA", close)
        self.book("BBB", close.drop(close["2026-03-02":"2026-03-20"].index))
        dates = self.ask("AAA", "BBB", range="1Y")["dates"]
        self.assertIn("2026-03-06", dates)       # 7 days after its last price, 27 February
        self.assertNotIn("2026-03-09", dates)
        self.assertIn("2026-03-23", dates)

    def test_a_gap_hides_no_fall_and_is_said(self):
        crash = walk()
        crash["2026-03-10":"2026-03-11"] /= 2
        self.book("AAA", crash)
        self.book("BBB", (gap := walk(seed=2)).drop(gap["2026-02-27":"2026-03-20"].index))
        got = self.ask("AAA", "BBB", range="YTD", currency="MYR")
        aaa = self.ticker(got, "AAA")
        self.assertLess(aaa["drop"], -0.48)
        self.assertLess(aaa["drop_in"], -0.45)
        self.assertEqual(got["notes"], ["The chart leaves out 11 days, because of gaps in BBB's prices."])

    def test_a_gap_at_the_start_blames_the_right_one(self):
        self.book("AAA", walk(end="2026-02-17"))
        shut = walk(seed=2, end="2026-02-17")
        self.book("SHUT", shut.drop(shut["2025-02-14":"2025-02-28"].index))
        self.assertEqual(self.ask("AAA", "SHUT", range="1Y")["notes"], ["Starts March 2025, after a gap in SHUT's prices."])

    def test_a_young_ticker_shortens_and_is_named(self):
        self.book("AAA")
        self.book("MP", walk("2020-06-22", seed=3))
        got = self.ask("AAA", "MP", range="Max")
        self.assertEqual((got["from"], got["notes"]), ("2020-06-22", ["Starts June 2020, when MP does."]))
        self.book("NEW", walk("2025-03-03", seed=3))
        self.assertEqual(self.ask("AAA", "NEW")["notes"], ["Starts March 2025, when NEW does."])
        self.assertEqual(self.ask("AAA", "NEW", range="1Y")["notes"], [])
        figures = self.ticker(self.ask("AAA", "MP", range="Max"), "AAA")
        self.assertEqual(figures["page"]["from"], "2019-01-01")
        self.assertNotEqual(figures["growth"], figures["page"]["growth"])

    def test_ringgit_rates_shorten_and_are_named(self):
        self.book("AAA", walk("2000-01-03"))
        self.book("MMM", walk("2000-01-03", seed=2), currency="MYR")
        got = self.ask("AAA", "MMM", range="Max", currency="MYR")
        self.assertEqual((got["from"], got["notes"]), ("2003-12-01", ["Starts December 2003, when Argus's ringgit rates do."]))
        self.assertEqual(self.ask("AAA", "MMM", range="Max", currency="SGD")["notes"], ["Starts December 2003, when Argus's ringgit rates do."])

    def test_a_start_inside_a_gap_in_the_rates(self):
        self.feed.have["MYR=X"] = (rate := self.feed.have["MYR=X"]).drop(rate["2020-06-08":"2020-07-10"].index)
        self.book("AAA")
        self.book("MP", walk("2020-06-22", seed=3))
        self.assertEqual(self.ask("AAA", "MP", range="Max", currency="MYR")["notes"], ["Starts July 2020, the first day all of them have a price and a rate."])

    def test_rates_that_begin_on_a_shut_day_begin(self):
        self.feed.have["MYR=X"] = pd.concat([pd.Series([4.0], index=[pd.Timestamp("2021-05-01")]), self.feed.have["MYR=X"]["2021-05-03":]])     # a Saturday
        self.book("AAA")
        self.book("BBB", walk(seed=2))
        self.assertEqual(self.ask("AAA", "BBB", range="Max", currency="MYR")["notes"], ["Starts May 2021, when Argus's ringgit rates do."])

    def test_it_ends_on_the_earliest_last_day(self):
        self.book("AAA")
        self.book("1155.KL", walk(end="2026-12-22", seed=2))
        got = self.ask("AAA", "1155.KL")
        self.assertEqual((got["to"], got["notes"]), ("2026-12-22", ["Ends 22 December 2026, the last day 1155.KL has."]))
        aaa = self.ticker(got, "AAA")
        self.assertEqual((aaa["page"]["to"], aaa["through"]), ("2026-12-24", "2026-12-24"))

    def test_a_hole_just_before_the_end_is_named(self):
        close = walk(end="2026-12-31")
        self.book("AAA", walk(seed=2))
        self.book("HOLE", close.drop(close["2026-12-07":"2026-12-28"].index))
        got = self.ask("AAA", "HOLE")
        self.assertEqual((got["to"], got["notes"]), ("2026-12-11", ["Ends 11 December 2026, because of a gap in HOLE's prices from 4 December 2026."]))

    def test_a_coin_beside_a_share(self):
        share = self.book("AAA")
        coin = self.book("BTC-USD", walk(freq="D", seed=4), kind="CRYPTOCURRENCY", days=365)
        got = self.ask("AAA", "BTC-USD", range="1Y")
        self.assertIn("2026-12-20", got["dates"])          # a Sunday
        aaa, btc = got["tickers"]
        at = got["dates"].index("2026-12-20")
        self.assertEqual(aaa["line"][at], aaa["line"][at - 2])      # Friday's
        self.assertAlmostEqual(btc["growth"], coin["2026-12-24"] / coin["2025-12-24"] - 1, places=4)
        self.assertAlmostEqual(aaa["swing"], share["2025-12-24":].pct_change().std() * 252 ** 0.5, places=4)

    def test_too_few_shared_days(self):
        self.book("AAA", walk(end="2020-01-01"))
        self.book("BBB", walk("2024-01-01"))
        self.assertIn("too few days", self.ask("AAA", "BBB")["trouble"])


class Rates(Saved):
    def setUp(self):
        super().setUp()
        self.book("AAA", walk("2000-01-03"))
        self.book("MMM", walk("2000-01-03", seed=2), currency="MYR")

    def test_no_network_uses_the_saved_rates_and_says_their_date(self):
        self.feed.have["MYR=X"] = self.feed.have["MYR=X"][:"2026-12-21"]
        self.ask("AAA", "MMM", currency="MYR")
        self.feed.down, self.now = True, NOW + timedelta(days=1)
        got = self.ask("AAA", "MMM", currency="MYR")
        self.assertEqual((got["converted"], got["notes"]), (True, ["Couldn't reach Yahoo, so the exchange rates are from 21 December 2026."]))
        self.assertEqual(got["rates"][0]["date"], "2026-12-21")

    def test_a_full_disk_uses_the_saved_rates_and_says_so(self):
        mixed = {"mix": {"weights": [50, 50], "strategy": "hold", "reset": False}}
        with mock.patch.object(store, "save_closes", side_effect=store.Damaged(store.FULL)):
            self.assertEqual(self.ask("AAA", "MMM", currency="MYR")["notes"], ["The disk is full, so Argus couldn't save exchange rates, and everything is in its own currency."])
        self.feed.have["MYR=X"] = self.feed.have["MYR=X"][:"2026-12-21"]
        self.now = NOW + timedelta(minutes=6)
        was = self.ask("AAA", "MMM", currency="MYR"), self.ask("AAA", "MMM", currency="MYR", **mixed)["mix"]
        self.now = NOW + timedelta(days=1)
        with mock.patch.object(store, "save_closes", side_effect=store.Damaged(store.FULL)):
            self.assertEqual(self.ask("AAA", "MMM", currency="MYR"), was[0] | {"notes": ["The disk is full, so the exchange rates are from 21 December 2026."]})
            self.assertEqual(self.ask("AAA", "MMM", currency="MYR", **mixed)["mix"], was[1] | {"note": "The disk is full, so the exchange rates are the last ones saved."})

    def test_rates_over_a_week_old_end_the_chart(self):
        self.feed.have["MYR=X"] = self.feed.have["MYR=X"][:"2026-12-04"]
        got = self.ask("AAA", "MMM", currency="MYR")
        self.assertEqual(got["to"], "2026-12-11")
        why = ["Ends 11 December 2026, because Argus's ringgit rates stop on 4 December 2026."]
        self.assertEqual(got["notes"], why)
        self.book("MMM", walk("2000-01-03", "2026-12-31", seed=2), currency="MYR")     # one ticker newer than the other
        self.assertEqual(self.ask("AAA", "MMM", currency="MYR")["notes"], why)
        self.book("CCC", walk("2000-01-03", "2026-12-23", seed=5))      # and it isn't the ticker that ends first
        self.assertEqual(self.ask("AAA", "MMM", "CCC", currency="MYR")["notes"], why)

    def test_old_rates_are_not_the_tickers_fault(self):
        self.feed.have["MYR=X"] = self.feed.have["MYR=X"][:"2025-12-01"]
        self.assertIn("no exchange rates for these days", self.ask("AAA", "MMM", currency="MYR", range="YTD")["trouble"])

    def test_a_ticker_with_no_currency_is_named(self):
        self.book("ODD", walk("2000-01-03", seed=5), currency="")
        got = self.ask("AAA", "ODD", currency="MYR")
        self.assertEqual((got["converted"], got["notes"]), (False, ["Yahoo doesn't say what currency ODD is in, so everything is in its own currency."]))

    def test_no_network_and_none_saved(self):
        self.feed.down = True
        got = self.ask("AAA", "MMM", currency="MYR")
        self.assertEqual((got["converted"], got["rates"], got["from"]), (False, [], "2021-12-24"))
        self.assertEqual(got["notes"], ["Couldn't get exchange rates, so everything is in its own currency."])
        for t in got["tickers"]:
            self.assertEqual((t["growth_in"], t["drop_in"], t["rate"], t["price_in"]), (None, None, None, None))
            self.assertAlmostEqual(t["line"][-1] / 100 - 1, t["growth"], places=4)

    def test_each_currency_is_asked_for_once(self):
        for name in compare.RANGES:
            self.ask("AAA", "MMM", currency="SGD", range=name)
        self.assertEqual(self.feed.asked, ["MYR=X", "SGD=X"])

    def test_a_damaged_store_is_said(self):
        (self.home / "argus.db").write_bytes(b"not a database" * 100)
        for more in ({}, {"mix": {"weights": [50, 50], "strategy": "hold", "reset": False}}):
            got = self.ask("AAA", "MMM", currency="MYR", **more)
            self.assertEqual(set(got), {"id", "trouble"})
            self.assertRegex(got["trouble"], r"^The data file .* is damaged\. ")

    def test_nothing_is_written_outside_the_store(self):
        before = {p: p.stat().st_mtime_ns for p in self.home.rglob("*") if p.is_file()}
        self.ask("AAA", "MMM", currency="SGD")
        after = {p: p.stat().st_mtime_ns for p in self.home.rglob("*") if p.is_file()}
        self.assertEqual({p.relative_to(self.home).as_posix() for p in set(after) - set(before)}, {"argus.db", "argus.db.lock"})
        self.assertEqual({p: after[p] for p in before}, before)


class Together(Saved):
    def weekly(self, close):
        weeks = {}
        for day, price in close.items():
            weeks[day.isocalendar()[:2]] = price        # business days, so these weeks end on Friday
        values = np.array(list(weeks.values()))
        return values[1:] / values[:-1] - 1

    def test_weekly_growth_correlated_whatever_the_range(self):
        a, b = walk(seed=1), walk(seed=2)
        a, b = (x.map(lambda price: float(f"{price:.6g}")) for x in (a, b * a / a.iloc[0]))      # as saved
        self.book("AAA", a)
        self.book("BBB", b)
        self.book("CCC", walk(seed=3))
        got = self.ask("AAA", "BBB", "CCC", range="YTD")["pairs"]
        start = pd.Timestamp("2021-12-24")
        want = np.corrcoef(self.weekly(a[start:]), self.weekly(b[start:]))[0, 1]
        self.assertEqual((got["from"], [(p["a"], p["b"]) for p in got["all"]]),
                         ("2021-12-24", [("AAA", "BBB"), ("AAA", "CCC"), ("BBB", "CCC")]))
        self.assertAlmostEqual(got["all"][0]["together"], want, places=6)
        self.assertEqual(got["all"][0]["weeks"], len(self.weekly(a[start:])))

    def test_under_52_weeks_and_one_that_never_moved(self):
        self.book("AAA")
        self.book("NEW", walk("2026-03-02", seed=3))
        self.book("STILL", flat(5, "2019-01-01"))
        young = self.ask("AAA", "NEW")["pairs"]["all"][0]
        self.assertEqual((young["together"], young["weeks"] < 52), (None, True))
        self.assertIsNone(self.ask("AAA", "STILL")["pairs"]["all"][0]["together"])


class Grid(Saved):
    def test_growth_from_the_saved_balances(self):
        self.book("AAA", strategies=("momentum", "breakout"))
        self.book("BBB", walk(seed=2))
        got = self.ask("AAA", "BBB")
        grid = got["grid"]
        self.assertEqual((grid["from"], grid["note"]), (got["from"], None))
        for n, ticker in enumerate(("AAA", "BBB")):
            r = json.loads((self.home / "tickers" / ticker / "result.json").read_text())
            at = r["dates"].index(grid["from"])
            self.assertAlmostEqual(grid["hold"][n], r["hold"]["balance"][-1] / r["hold"]["balance"][at] - 1)
            mine = r["strategies"][0]["balance"]
            self.assertAlmostEqual(grid["strategies"][0]["growth"][n], mine[-1] / mine[at] - 1)
        self.assertEqual([(s["id"], s["name"], s["description"]) for s in grid["strategies"]],
                         [("momentum", "Momentum", "About momentum."), ("breakout", "Breakout", "About breakout.")])
        self.assertIsNone(grid["strategies"][1]["growth"][1])

    def test_starts_where_every_balance_does_and_says_so(self):
        self.book("AAA")
        young = self.book("MP", walk("2020-06-22", seed=3))
        grid = self.ask("AAA", "MP", range="Max")["grid"]
        first = young.index[505]
        self.assertEqual(grid["from"], str(first.date()))
        self.assertEqual(grid["note"], f"The strategies start {first:%B %Y}, because their first two years go on learning.")


class Rank(Saved):
    def test_yearly_growth_above_just_holding_by_hand(self):
        close = {f"T{i}": self.book(f"T{i}", walk(seed=30 + i, start="2015-01-01")) for i in range(6)}
        close["LATE"] = self.book("LATE", walk(seed=40, start="2018-01-01"))
        got = self.ask(*close, range="1Y", currency="MYR")
        rank, ends = got["rank"], (got["from"], got["to"])
        self.assertEqual(ends, (str(close["LATE"].index[505].date()), "2026-12-24"))
        self.assertEqual(got["notes"], ["Starts December 2019, when LATE's strategies do. Without it they'd start December 2016."])
        self.book("MORE", walk(seed=41, start="2015-01-01"))      # eight without one is still a ranking
        self.assertIn("2016, and the order could change.", self.ask(*close, "MORE")["notes"][0])
        years = (pd.Timestamp(ends[1]) - pd.Timestamp(ends[0])).days / 365.25
        self.assertAlmostEqual(rank["years"], years)
        for i, c in enumerate(close.values()):
            grown = c[ends[1]] / c[ends[0]]
            self.assertAlmostEqual(rank["hold"][i], grown ** (1 / years) - 1, places=5)
            above = grown ** (2 / years) - grown ** (1 / years)      # the pretend strategy is the square of holding
            self.assertAlmostEqual(rank["strategies"][0]["above"][i], above, places=5)
            self.assertAlmostEqual(rank["typical"][i], above, places=5)

    def test_wins_tries_and_luck_are_counted(self):
        for i in range(7):
            self.book(f"T{i}", walk(seed=30 + i), strategies=("a", "b", "c"))
        path = self.home / "tickers/T0/result.json"
        saved = json.loads(path.read_text())
        for s, luck in zip(saved["strategies"], (0.995, 0.99, None)):
            s["luck"], s["verdict"] = luck, "beats"
        write_json(path, saved)
        rank = self.ask(*(f"T{i}" for i in range(7)))["rank"]
        self.assertEqual((rank["wins"], rank["tested"][:2], rank["tries"], rank["lucky"]), ([1] + [0] * 6, [2, 3], 20, 1))
        self.assertAlmostEqual(rank["expected"], 0.2)
        self.assertEqual([s["stood"][0] for s in rank["strategies"]], [True, False, None])
        saved["strategies"][0]["verdict"] = "no better"       # beating luck alone isn't enough on the ticker's page either
        write_json(path, saved)
        self.assertEqual(self.ask(*(f"T{i}" for i in range(7)))["rank"]["lucky"], 0)

    def test_a_strategy_that_had_lost_everything_counts_as_losing_it(self):
        for i in range(7):
            self.book(f"T{i}", walk(seed=30 + i), strategies=("a", "b", "c"))
        path = self.home / "tickers/T0/result.json"
        saved = json.loads(path.read_text())
        for s in saved["strategies"][:2]:
            s["balance"] = [0.0] * len(s["balance"])
        write_json(path, saved)
        rank = self.ask(*(f"T{i}" for i in range(7)))["rank"]
        self.assertAlmostEqual(rank["typical"][0], -1 - rank["hold"][0])

    def test_a_gap_is_named_not_another_tickers_first_or_last_day(self):
        for i in range(6):
            self.book(f"T{i}", walk(seed=30 + i, start="2018-01-01" if i == 1 else "2015-01-01")[:"2026-12-18" if i == 2 else None])
        close = walk(seed=50, start="2015-01-01")
        first = np.datetime64("2019-12-01")
        holed = close[(close.index < first) | (close.index > "2020-03-02")]
        self.book("HOLE", holed[(holed.index < "2026-11-02") | (holed.index > "2026-12-22")])
        notes = self.ask(*(f"T{i}" for i in range(6)), "HOLE")["notes"]
        self.assertIn("Starts March 2020, because of a gap in HOLE's prices.", notes)
        self.assertRegex(notes[1], r"^Ends \d+ November 2026, because of a gap in HOLE's prices\.$")

    def test_one_missing_a_strategy_and_one_with_none(self):
        for i in range(7):
            self.book(f"T{i}", walk(seed=30 + i), strategies=() if i == 1 else ("a",) if i == 2 else ("a", "b"))
        rank = self.ask(*(f"T{i}" for i in range(7)))["rank"]
        self.assertIsNone(rank["typical"][1])
        self.assertIsNone(rank["strategies"][1]["above"][2])
        self.assertIsNotNone(rank["typical"][2])

    def test_under_a_year_is_refused(self):
        for i in range(7):
            self.book(f"T{i}", walk(seed=30 + i, start="2024-06-03" if i else "2019-01-01"))
        self.book("T0", walk(seed=30, start="2019-01-01")[:"2022-01-03"])
        self.book("T1", walk(seed=31, start="2019-01-01"))
        for i in range(2, 7):
            self.book(f"T{i}", walk(seed=30 + i, start="2019-06-03"))
        self.assertIn("T0's end first", self.ask(*(f"T{i}" for i in range(7)))["trouble"])

    def test_the_youngest_is_named_when_its_years_are_too_few(self):
        for i in range(7):
            self.book(f"T{i}", walk(seed=30 + i, start="2024-06-03" if i else "2019-01-01"))
        self.assertIn("T1's start last", self.ask(*(f"T{i}" for i in range(7)))["trouble"])


class Asking(Saved):
    def test_untested_tickers_are_listed(self):
        self.book("AAA")
        self.book("OLD", format=3)
        (self.home / "tickers/BAD").mkdir()
        (self.home / "tickers/BAD/result.json").write_text("{")
        self.assertEqual(self.ask("AAA", "OLD", "bad", "ZZZ"), {"id": 7, "trouble": None, "untested": ["OLD", "BAD", "ZZZ"]})

    def test_refused_in_one_sentence(self):
        for tickers, more, words in ((list("ABCDEFGHI"), {}, "Eight tickers is the most"),
                                     (["AAA", " aaa"], {}, "twice"), (["AAA"], {}, "two tickers"), ([], {}, "two tickers"),
                                     (["AAA", "BBB"], {"currency": "XXX"}, "currency"), (["AAA", "BBB"], {"range": "2W"}, "range"),
                                     (["AAA", "../x"], {}, "isn't a ticker"), (["AAA", 3], {}, "didn't work"),
                                     (["AAA", "BBB"], {"mix": {}}, "weight")):
            with self.subTest(tickers=tickers, more=more):
                got = self.ask(*tickers, **more)
                self.assertEqual(set(got), {"id", "trouble"})
                self.assertIn(words, got["trouble"])
                self.assertNotIn("\n", got["trouble"])
        self.assertTrue(compare.answer({}, self.books, self.rates)["trouble"])

    def test_a_retested_ticker_is_read_again(self):
        self.book("AAA")
        self.book("BBB")
        self.assertEqual(self.ticker(self.ask("AAA", "BBB"), "AAA")["name"], "AAA Inc")
        self.book("AAA", name="New name")
        self.assertEqual(self.ticker(self.ask("AAA", "BBB"), "AAA")["name"], "New name")

    def test_the_answer_has_the_examples_keys_and_types(self):
        self.alike_the_example("full", "NVDA", "1155.KL", "SPY")

    def test_a_scan_and_a_ranking_have_them_too(self):
        more = [f"T{i}" for i in range(5)]
        scan = self.alike_the_example("full", "NVDA", "1155.KL", "SPY", *more[:3])
        self.assertEqual((scan["pairs"], scan["grid"], scan["rank"], len(scan["tickers"])), (None, None, None, 6))
        self.alike_the_example("rank", "NVDA", "1155.KL", "SPY", *more)

    def alike_the_example(self, kind, *tickers):
        example = EXAMPLE[kind]
        page = {key: example["tickers"][0][key] for key in ("company", "lately")}
        self.book("NVDA", walk("2000-01-03"), strategies=("momentum", "breakout"), **page)
        self.book("1155.KL", walk("2000-01-03", seed=2), currency="MYR", **page)
        self.book("SPY", walk("2020-06-22", seed=3), **page)
        for i, t in enumerate(tickers[3:]):
            self.book(t, walk(seed=20 + i), **page)
        got = self.ask(*tickers, currency="MYR", range="Max")

        def alike(want, have, where):
            if want is None or have is None:
                return
            if isinstance(want, dict):
                self.assertIsInstance(have, dict, where)
                self.assertEqual(set(have), set(want), where)
                for key in want:
                    alike(want[key], have[key], f"{where}.{key}")
            elif isinstance(want, list):
                self.assertIsInstance(have, list, where)
                for one in have:
                    if want:
                        alike(want[0], one, f"{where}[]")
            elif isinstance(want, (int, float)) and not isinstance(want, bool):
                self.assertIsInstance(have, (int, float), where)
            else:
                self.assertIsInstance(have, type(want), where)
        alike(example, json.loads(json.dumps(got, allow_nan=False)), "full")
        for key in ("pairs", "grid", "dates", "notes", "rates") if len(tickers) < 5 else ():
            self.assertTrue(got[key], key)
        return got

    def test_argus_compare_answers_a_line_with_a_line(self):
        self.book("AAA")
        self.book("BBB")
        asked = json.dumps({"id": 1, "tickers": ["AAA", "BBB"], "currency": "USD", "range": "1Y"})
        answered = threading.Event()

        def lines():
            """The app stays open until it has its answer."""
            yield "not json\n"
            yield asked + "\n"
            answered.wait(20)

        def say(line):
            self.said.append(line)
            answered.set()
        with mock.patch("sys.stdin", lines()):
            self.assertEqual(cli.main(["compare"], say=say), 0)
        self.assertEqual(len(self.said), 1)
        self.assertEqual((json.loads(self.said[0])["id"], json.loads(self.said[0])["trouble"]), (1, None))


if __name__ == "__main__":
    unittest.main()
