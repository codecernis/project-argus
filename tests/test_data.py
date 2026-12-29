import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import numpy as np
import pandas as pd

from argus import data, store
from argus.files import truth

NOW = datetime(2030, 1, 1, 12, tzinfo=timezone.utc)
LATER = NOW + timedelta(days=1)
PRICES = ["Open", "High", "Low", "Close"]


def made(days=1400, start="2020-01-01", freq="B", seed=1):
    """Prices as Yahoo gives them, on business days or every day."""
    close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0004, 0.01, days)))
    return pd.DataFrame({"Open": close, "High": close * 1.004, "Low": close * 0.996, "Close": close,
                         "Volume": 1e6, "Dividends": 0.0, "Splits": 0.0},
                        index=pd.date_range(start, periods=days, freq=freq, name="Date"))


def flat(closes, start="2020-01-01"):
    df = made(len(closes), start)
    for column in PRICES:
        df[column] = [float(c) for c in closes]
    return df


def put(df, day, column, value):
    df.iloc[day, df.columns.get_loc(column)] = value


def facts(kind="EQUITY", zone="America/New_York"):
    return {"name": "Made Up Inc", "kind": kind, "currency": "USD", "timezone": zone}


class Home(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patched = mock.patch.dict(os.environ, ARGUS_HOME=os.path.realpath(folder.name))      # on a Mac it's given through a link, and Argus names the real place
        patched.start()
        self.addCleanup(patched.stop)
        os.environ.pop("ARGUS_STORE", None)         # it would win, and may be the real file
        self.calls = 0

    def get(self, feed, now=NOW, ticker="SPY", **kw):
        def download(_):
            self.calls += 1
            if isinstance(feed, Exception):
                raise feed
            return feed.copy(), facts(**kw)
        return data.get(ticker, download, now)

    def refused(self, feed, **kw):
        with self.assertRaises(data.NoData) as caught:
            self.get(feed, **kw)
        return str(caught.exception)


class Clean(unittest.TestCase):
    def test_tidies_and_accepts_real_tickers(self):
        self.assertEqual(data.clean(" nvda "), "NVDA")
        for ticker in ["^GSPC", "GC=F", "M&M.NS", "BRK-B", "EURUSD=X", "7203.T"]:
            self.assertEqual(data.clean(ticker), ticker)

    def test_refuses_what_is_not_a_safe_name(self):
        for bad in ["", "  ", "../x", "A/B", "A..B", ".X", "^", "^=.", "A B", "A" * 21, "index.json", "A\nB"]:
            with self.subTest(bad), self.assertRaisesRegex(data.NoData, "isn't a ticker"):
                data.clean(bad)

    def test_folder_is_under_home(self):
        with mock.patch.dict(os.environ, ARGUS_HOME="/x"):
            self.assertEqual(str(data.folder("GC=F")), "/x/tickers/GC=F")


class Days(Home):
    def test_today_at_the_exchange_is_dropped(self):
        df = made(1400)
        last, before = df.index[-1], df.index[-2]
        during = datetime(last.year, last.month, last.day, 23, tzinfo=timezone.utc)   # still that day in New York
        self.assertEqual(self.get(df, during).frame.index[-1], before)

    def test_the_exchange_timezone_decides_and_unknown_means_utc(self):
        df = made(1400)
        last = df.index[-1]
        night = datetime(last.year, last.month, last.day, 20, tzinfo=timezone.utc)
        self.assertEqual(self.get(df, night, "A", zone="Asia/Tokyo").frame.index[-1], last)
        self.assertEqual(self.get(df, night, "B", zone="Nowhere/Else").frame.index[-1], df.index[-2])

    def test_rows_without_prices_go_and_the_last_of_two_rows_wins(self):
        df = made(1400)
        df.loc[df.index[5], PRICES] = np.nan
        live = df.iloc[[-1]].copy()
        live.Volume = 7.0
        got = self.get(pd.concat([df, live]))
        self.assertEqual(len(got.frame), 1399)
        self.assertEqual(got.frame.Volume.iloc[-1], 7.0)
        self.assertEqual(got.notes[0], "Only 5.5 years of prices, so these results are shaky.")

    def test_a_jump_on_a_day_nobody_traded_is_left_out(self):
        df = made(1400)
        for i in (700, 900, 901):           # Mahindra doubles on 12 holidays, at Yahoo and nowhere else
            df.iloc[i, df.columns.get_indexer(PRICES)] *= 2
            df.loc[df.index[i], "Volume"] = 0.0
        df.loc[df.index[1000], "Volume"] = 0.0      # a quiet day at an ordinary price stays
        got = self.get(df)
        self.assertEqual(len(got.frame), 1397)
        self.assertIn(df.index[1000], got.frame.index)
        self.assertEqual(got.notes[0], "Left out 3 days when nobody traded but the price jumped.")

    def test_a_jump_stays_when_it_traded_or_the_ticker_never_has_volume(self):
        for quiet in (False, True):
            df = made(1400)
            df.iloc[700, df.columns.get_indexer(PRICES)] *= 2
            if quiet:
                df["Volume"] = 0.0          # an index, a currency or a mutual fund
            with self.subTest(quiet=quiet):
                self.assertEqual(len(self.get(df, ticker=f"Q{int(quiet)}").frame), 1400)

    def test_a_few_weekend_sessions_are_not_365_days(self):
        frame = made(2000)                 # India's exchange opens on the odd Sunday
        days = frame.index.tolist()
        for n in (100, 700):
            days[n] = next(d for d in pd.date_range(days[n - 1], periods=7) if d.day_of_week >= 5)
        frame.index = pd.DatetimeIndex(days, name="Date").sort_values()
        self.assertEqual(self.get(frame, ticker="M&M.NS").market.days, 252)
        sunday_to_thursday = made(2800, freq="D")
        sunday_to_thursday = sunday_to_thursday[~sunday_to_thursday.index.day_of_week.isin((4, 5))]
        self.assertEqual(self.get(sunday_to_thursday, ticker="2222.SR").market.days, 252)

    def test_saved_only_never_downloads(self):
        with self.assertRaises(data.NoData):
            data.get("AAA", data.saved_only, NOW)

    def test_weekend_rows_mean_365_days(self):
        self.assertEqual(self.get(made(1400)).market.days, 252)
        self.assertEqual(self.get(made(2000, freq="D"), ticker="BTC-USD").market.days, 365)


class BadData(Home):
    def cut(self, df, start, *words):
        got = self.get(df)
        self.assertEqual(got.frame.index[0], df.index[start])
        notes = [n for n in got.notes if n.startswith("Uses prices from")]
        self.assertEqual(len(notes), 1, got.notes)
        for word in words:
            self.assertIn(word, notes[0])
        return got

    def test_zero_prices_early_on(self):
        df = made(1600)
        put(df, 10, "Close", 0.0)
        put(df, 40, "Low", 0.0)
        self.cut(df, 41, "zero or below")

    def test_oils_negative_day_reads_plainly(self):
        df = made(1600, "2020-01-01")
        day = df.index.get_loc(pd.Timestamp("2020-04-20"))
        put(df, day, "Close", -37.6)
        self.assertEqual(self.get(df).notes[0],
                         "Uses prices from 21 April 2020: on 20 April 2020 the price was zero or below.")

    def test_a_day_with_a_missing_price_is_left_out_not_the_history(self):
        df = made()
        put(df, 100, "Close", np.nan)
        got = self.get(df)
        self.assertEqual(len(got.frame), 1399)
        self.assertIn("Left out 1 day with a missing price.", got.notes)

    def test_yahoo_has_not_filled_in_the_newest_close(self):
        df = made()                         # Kuala Lumpur, Hong Kong and Tokyo do this for a day
        put(df, -1, "Close", np.nan)
        got = self.get(df)
        self.assertEqual(got.frame.index[-1], df.index[-2])
        self.assertFalse(any("missing" in note for note in got.notes))
        again = self.get(made(), now=LATER)
        self.assertEqual(len(again.frame), 1400)

    def test_a_huge_day_is_mentioned(self):
        for kind, size, said in (("EQUITY", 2.1, True), ("EQUITY", 0.45, True), ("EQUITY", 0.62, False), ("EQUITY", 1.7, False), ("CURRENCY", 1.17, True), ("CURRENCY", 1.05, False)):
            df = made()
            df.iloc[700:, :4] *= size
            notes = self.get(df, ticker=f"T{kind[0]}{int(size * 100)}", kind=kind).notes
            with self.subTest(kind, size=size):
                self.assertEqual(any("in one day" in note for note in notes), said)

    def test_a_huge_day_with_a_split_is_not_mentioned(self):
        df = made()
        df.iloc[700:, :4] *= 2
        put(df, 700, "Splits", 2.0)
        self.assertFalse(any("in one day" in note for note in self.get(df).notes))

    def test_dividend_negative_or_over_half_the_price(self):
        for n, amount in enumerate([-1.0, 1000.0]):
            df = made(1600)
            put(df, 30, "Dividends", amount)
            with self.subTest(amount):
                self.calls = 0
                got = self.get(df, ticker=f"D{n}")
                self.assertEqual(got.frame.index[0], df.index[31])
                self.assertIn("dividend", got.notes[0])

    def test_spike_and_return_are_both_jumps(self):
        df = flat([100, 100, 10000, 100, 100] + [100] * 1400)
        self.cut(df, 3, "10 times")

    def test_a_single_step_keeps_the_day_it_landed(self):
        self.cut(flat([1, 1, 1, 20] + [20] * 1400), 3, "10 times")

    def test_a_split_day_may_jump(self):
        df = flat([1] * 3 + [20] * 1400)
        put(df, 3, "Splits", 0.05)
        self.assertEqual(len(self.get(df).frame), 1403)

    def test_gap_keeps_the_day_after(self):
        df = made(1600)
        df = df.drop(df.index[50:62])
        self.cut(df, 50, "no prices")

    def test_a_gap_of_15_days_is_allowed(self):
        df = made(2000, freq="D")
        self.assertEqual(len(self.get(df.drop(df.index[50:64])).frame), 1986)
        self.assertEqual(self.get(df.drop(df.index[50:65]), ticker="B").frame.index[0], df.index[65])

    def test_the_last_bad_day_wins(self):
        df = made(1600)
        put(df, 100, "Close", 0.0)
        put(df, 20, "Dividends", -1.0)
        self.cut(df, 101, "zero or below")

    def test_high_and_low_are_widened_and_counted_only_in_what_is_kept(self):
        df = made(1600)
        put(df, 5, "High", 1.0)
        put(df, 10, "Close", 0.0)
        put(df, 100, "High", 1.0)
        put(df, 200, "Low", 1e6)
        put(df, 300, "High", df.Close.iloc[300] * (1 - 1e-6))        # rounding, not worth saying
        got = self.get(df)
        self.assertIn("Widened the high or low on 2 days to fit the open and close.", got.notes)
        self.assertTrue((got.frame.High >= got.frame[["Open", "Close", "Low"]].max(axis=1)).all())
        self.assertTrue((got.frame.Low <= got.frame[["Open", "Close"]].min(axis=1)).all())

    def test_zero_volume_is_fine(self):
        df = made().assign(Volume=0.0)
        self.assertEqual(len(self.get(df, ticker="EURUSD=X", kind="CURRENCY").frame), 1400)


class Length(Home):
    def test_under_five_years_is_refused_and_leaves_nothing(self):
        said = self.refused(made(807), ticker="nvda")
        self.assertEqual(said, "NVDA needs 5 years of daily prices, and has 3.2.")
        self.assertFalse(data.folder("NVDA").exists())
        self.assertFalse(truth().exists())

    def test_never_says_it_has_5_when_refused(self):
        self.assertIn("has 4.9.", self.refused(made(1259)))

    def test_exactly_five_years_is_enough_and_is_short(self):
        got = self.get(made(1260))
        self.assertEqual((got.years, got.short), (5.0, True))
        self.assertIn("Only 5.0 years of prices, so these results are shaky.", got.notes)

    def test_the_note_and_the_result_say_the_same_years(self):
        got = self.get(made(1678))          # 6.66: once "6.7" at the top and "6.6" in the note
        self.assertEqual(got.years, 6.6)
        self.assertIn("Only 6.6 years of prices, so these results are shaky.", got.notes)

    def test_ten_years_is_not_short(self):
        df = made(2520)
        got = self.get(df, now=datetime(2029, 9, 1, tzinfo=timezone.utc))
        self.assertEqual((got.short, got.notes), (False, []))

    def test_every_day_unusable(self):
        self.assertIn("has 0.0.", self.refused(flat([0] * 100)))

    def test_nothing_finished(self):
        self.assertIn("no daily prices", self.refused(made(0)))


class Kinds(Home):
    def test_costs_and_notes(self):
        wanted = {"ETF": 3, "MUTUALFUND": 3, "EQUITY": 5, "CRYPTOCURRENCY": 15, "FUTURE": 3, "CURRENCY": 3,
                  "INDEX": 3, "OTHER": 5}
        for n, (kind, cost) in enumerate(wanted.items()):
            got = self.get(made(2520), ticker=f"T{n}", kind=kind)
            with self.subTest(kind):
                self.assertEqual(got.market.cost, cost)
                said = " ".join(got.notes)
                self.assertEqual("can't be bought" in said, kind == "INDEX")
                self.assertEqual("between contracts" in said, kind == "FUTURE")

    def test_facts_come_through(self):
        got = self.get(made())
        self.assertEqual((got.ticker, got.name, got.kind, got.currency), ("SPY", "Made Up Inc", "EQUITY", "USD"))


class Saved(Home):
    def test_saves_the_raw_rows_and_facts(self):
        df = made(1600)
        put(df, 10, "Close", 0.0)
        self.get(df)
        self.assertEqual(len(store.prices("SPY")), 1600)
        fetch = store.latest("SPY")
        self.assertEqual({key: getattr(fetch, key) for key in store.FACTS}, facts())
        self.assertEqual((fetch.at, fetch.said), (NOW, []))

    def test_checked_today_is_not_downloaded_again(self):
        first = self.get(made())
        again = self.get(made(), NOW + timedelta(hours=11))
        self.assertEqual(self.calls, 1)
        pd.testing.assert_frame_equal(again.frame, first.frame, check_freq=False, check_index_type=False)
        self.assertEqual((again.notes, again.version), (first.notes, store.latest("SPY").id))

    def test_a_new_day_or_twelve_hours_downloads_again(self):
        self.get(made(), NOW.replace(hour=0))
        self.get(made(), NOW.replace(hour=13))
        self.get(made(), NOW.replace(hour=23))
        self.get(made(), NOW.replace(hour=23) + timedelta(hours=2))
        self.assertEqual(self.calls, 3)

    def test_a_damaged_store_is_said(self):
        self.get(made())
        truth().write_bytes(b"not a database" * 100)
        for use in (lambda: self.get(made(), LATER), lambda: self.get(data.Offline(), LATER), lambda: data.at("SPY", 1)):
            with self.assertRaisesRegex(data.NoData, r"is damaged\. "):
                use()

    def test_a_save_that_fails_is_said(self):
        with mock.patch.object(store, "save_prices", side_effect=store.Damaged("The disk is full, so nothing was saved.")):
            self.assertEqual(self.refused(made()), "The disk is full, so nothing was saved.")

    def test_a_newer_download_already_saved_is_used(self):
        self.get(made(1500), LATER)
        got = self.get(made(), NOW)
        self.assertEqual((len(got.frame), got.version), (1500, store.latest("SPY").id))
        self.assertIn("Argus already has a newer download for SPY, from 2 January 2030, so this one wasn't saved.", got.notes)

    def test_a_copy_answers_from_what_it_holds(self):
        first = self.get(made())
        con = sqlite3.connect(truth(), autocommit=True)
        con.execute("insert into about values('copied_at', ?)", (NOW.isoformat(),))
        con.close()
        said = "This is a copy of the data from 1 January 2030, so nothing can be saved to it."
        got = self.get(made(1500), LATER)
        self.assertEqual((len(got.frame), got.version), (1400, first.version))
        self.assertIn(said, got.notes)
        self.assertEqual(self.refused(made(), ticker="NEW"), said)

    def test_an_old_version_reads_as_it_was(self):
        first = self.get(made())
        second = self.get(made(1500), LATER)
        self.assertGreater(second.version, first.version)
        for was in (first, second):
            again = data.at("spy", was.version)
            pd.testing.assert_frame_equal(again.frame, was.frame)
            self.assertEqual((again.notes, again.version, again.market), (was.notes, was.version, was.market))
        self.assertEqual(data.at("SPY").version, second.version)

    def test_a_version_that_is_not_held_is_refused(self):
        self.get(made())
        for ticker, version in (("SPY", 2), ("SPY", 0), ("NEW", 1), ("NEW", None)):
            with self.subTest(ticker, version=version), self.assertRaisesRegex(data.NoData, f"doesn't have the prices .* {ticker}"):
                data.at(ticker, version)

    def test_the_answer_is_what_is_held(self):
        first = self.get(made())
        noisy = made()
        noisy[PRICES] *= 1 + 5e-8           # rounding noise, which the store passes over
        pd.testing.assert_frame_equal(self.get(noisy, LATER).frame, first.frame, check_exact=True)

    def test_a_short_download_is_not_kept_as_truth(self):
        self.get(made())
        got = self.get(made().iloc[5:], LATER)
        fetch = store.latest("SPY")
        self.assertEqual((fetch.at, fetch.id), (LATER, got.version))
        self.assertIn(fetch.said[0], got.notes)
        self.assertIn("fewer days", fetch.said[0])
        self.assertEqual(len(store.prices("SPY")), 1400)
        self.assertEqual(store.ask("select count(*) from price where fetch = ?", fetch.id), [(0,)])       # Yahoo didn't send the old ones again

    def test_no_network_uses_the_saved_copy(self):
        first = self.get(made())
        got = self.get(data.Offline(), LATER)
        self.assertEqual((len(got.frame), got.version), (1400, first.version))
        self.assertIn("Couldn't reach Yahoo, so this uses the prices saved on 1 January 2030.", got.notes)

    def test_no_network_and_no_copy(self):
        self.assertIn("is the network on?", self.refused(data.Offline()))
        self.assertFalse(data.folder("SPY").exists())
        self.assertFalse(truth().exists())

    def test_told_to_slow_down(self):
        self.assertEqual(self.refused(data.Busy()), "Yahoo asked Argus to slow down, so try SPY again in a few minutes.")
        self.get(made())
        self.assertIn("Yahoo asked Argus to slow down, so this uses the prices saved on 1 January 2030.", self.get(data.Busy(), LATER).notes)

    def test_unknown_ticker(self):
        self.assertEqual(self.refused(data.unknown("SPY")),
                         "Yahoo has no daily prices for SPY. Check the spelling, or it may have stopped trading.")
        self.assertFalse(data.folder("SPY").exists())
        self.assertFalse(truth().exists())

    def test_yahoo_forgetting_a_saved_ticker_keeps_the_copy(self):
        self.get(made())
        got = self.get(data.unknown("SPY"), LATER)
        self.assertIn("Yahoo sent nothing", " ".join(got.notes))

    def test_fewer_days_keeps_the_saved_copy_and_says_so_all_day(self):
        self.get(made())
        for when in [LATER, LATER + timedelta(hours=1)]:
            got = self.get(made().iloc[5:], when)
            self.assertEqual(len(got.frame), 1400)
            self.assertIn("Yahoo sent fewer days than before (1395, not 1400), so the saved prices are used, up to 13 May 2025.", got.notes)
        self.assertEqual(self.calls, 2)

    def changed(self, days, by=1.01):
        self.get(made())
        new = made()
        new.iloc[list(days), :4] *= by
        return new, self.get(new, LATER)

    def test_changed_old_closes_are_used_and_counted(self):
        new, got = self.changed(range(10, 13))
        self.assertIn("Yahoo has changed 3 old closing prices, and the new ones are used.", got.notes)
        self.assertAlmostEqual(got.frame.Close.iloc[10], new.Close.iloc[10])

    def test_small_changes_and_the_newest_five_days_are_not_mentioned(self):
        for days, by in [(range(10, 13), 1.004), (range(1395, 1400), 1.2)]:
            with self.subTest(by=by):
                _, got = self.changed(days, by)
                self.assertNotIn("changed", " ".join(got.notes))

    def test_a_new_split_explains_changed_closes(self):
        self.get(made())
        new = made()
        new.iloc[:-1, :4] /= 2
        put(new, -1, "Splits", 2.0)
        self.assertNotIn("changed", " ".join(self.get(new, LATER).notes))

    def test_a_refused_download_leaves_the_saved_copy_alone(self):
        self.get(made())
        bad = made()
        put(bad, 1000, "Close", 0.0)
        self.refused(bad, now=LATER)
        self.assertEqual(len(self.get(data.Offline(), LATER).frame), 1400)


class TwoPrograms(Home):
    """Another program saves the same ticker while this one is downloading."""
    def during(self, mine, theirs=1450, at=LATER - timedelta(seconds=5)):
        def download(ticker):
            store.save_prices("SPY", made(theirs), facts(), at)
            return mine, facts()
        return data.get("SPY", download, LATER)

    def none_gone(self, days):
        self.assertEqual((len(store.prices("SPY")), len(store.prices("SPY", gone=True))), (days, days))

    def test_with_older_prices_held(self):
        self.get(made())
        got = self.during(made().iloc[5:])
        self.none_gone(1450)
        self.assertEqual((len(got.frame), got.version), (1450, store.latest("SPY").id))
        self.assertIn(f"Yahoo sent fewer days than before (1395, not 1450), so the saved prices are used, up to {data.day(made(1450).index[-1])}.", got.notes)

    def test_with_nothing_held(self):
        got = self.during(made())
        self.none_gone(1450)
        self.assertEqual((len(got.frame), got.version), (1450, store.latest("SPY").id))
        self.assertIn("fewer days than before (1400, not 1450)", " ".join(got.notes))

    def test_a_later_download_wins(self):
        self.get(made())
        got = self.during(made().iloc[5:], at=LATER + timedelta(seconds=5))
        self.none_gone(1450)
        self.assertEqual((len(got.frame), got.version), (1450, store.latest("SPY").id))
        self.assertIn("Argus already has a newer download for SPY, from 2 January 2030, so this one wasn't saved.", got.notes)

    def test_a_save_before_the_answer_is_read(self):
        def save(*args, real=store.save_prices, **how):
            mine = real(*args, **how)
            real("SPY", made(1450), facts(), LATER)
            return mine
        with mock.patch.object(store, "save_prices", save):
            got = self.get(made())
        self.assertEqual((len(got.frame), got.version), (1400, store.latest("SPY").id - 1))

    def test_one_that_never_stops_is_given_up_on(self):
        with mock.patch.object(store, "save_prices", side_effect=store.Moved) as save:
            self.assertEqual(self.refused(made()), "Another program keeps saving prices for SPY, so try again soon.")
        self.assertEqual((self.calls, save.call_count), (1, data.TRIES))


class Adjust(unittest.TestCase):
    def test_dividend_lowers_earlier_prices(self):
        df = flat([100] * 4)
        put(df, 2, "Dividends", 1.0)
        got = data.adjust(df)
        self.assertEqual(got.Close.round(10).tolist(), [99.0, 99.0, 100.0, 100.0])
        self.assertEqual(list(got.columns), PRICES + ["Volume"])


class Yahoo(Home):
    """The library is stood in for; its real shapes were checked by hand."""

    def yahoo(self, answer, meta=None):
        import yfinance
        ticker = mock.Mock(history_metadata=meta or {})
        ticker.history.side_effect = [answer]
        with mock.patch.object(yfinance, "Ticker", return_value=ticker), \
                mock.patch.object(yfinance, "set_tz_cache_location") as cache:
            got = data.yahoo("SPY")
        cache.assert_called_once_with(str(data.home() / "cache"))
        return got

    def test_shapes(self):
        sent = made(3).drop(columns=["Dividends", "Splits", "Volume"]).assign(**{"Adj Close": 1.0})
        sent.index = sent.index.tz_localize("Europe/London")
        frame, got = self.yahoo(sent, {"shortName": "Short", "instrumentType": "etf", "currency": "GBP",
                                       "exchangeTimezoneName": "Europe/London"})
        self.assertEqual(list(frame.columns), data.COLUMNS)
        self.assertIsNone(frame.index.tz)
        self.assertEqual(frame[["Volume", "Dividends", "Splits"]].to_numpy().sum(), 0)
        self.assertEqual(got, {"name": "Short", "kind": "ETF", "currency": "GBP", "timezone": "Europe/London"})

    def test_splits_are_renamed(self):
        sent = made(3).rename(columns={"Splits": "Stock Splits"}).assign(**{"Stock Splits": 2.0})
        self.assertEqual(self.yahoo(sent)[0].Splits.tolist(), [2.0] * 3)

    def test_unknown_ticker_and_no_network_are_told_apart(self):
        from yfinance.exceptions import YFPricesMissingError, YFRateLimitError, YFTzMissingError
        for error in [YFTzMissingError("SPY"), YFPricesMissingError("SPY", "")]:
            with self.assertRaisesRegex(data.NoData, "Check the spelling"):
                self.yahoo(error)
        for error in [ConnectionError("no route"), YFRateLimitError(), ValueError("not json")]:
            with self.assertRaises(data.Offline) as caught:
                self.yahoo(error)
            self.assertEqual(isinstance(caught.exception, data.Busy), isinstance(error, YFRateLimitError))

    def test_only_a_lost_connection_is_no_network(self):
        from curl_cffi.requests import exceptions as curl
        from requests import exceptions as plain
        from yfinance.exceptions import YFException
        answered = mock.Mock(status_code=503)
        for error in [ConnectionError("x"), TimeoutError("x"), curl.DNSError("x", 6), curl.Timeout("x", 28), curl.ProxyError("x", 5), curl.SSLError("x", 35),
                      curl.HTTPError("stream closed", 92), curl.IncompleteRead("x", 18), plain.ConnectionError("x"), plain.ReadTimeout("x"), plain.ChunkedEncodingError("x")]:
            with self.subTest(error=error):
                self.assertIs(type(data.trouble(error)), data.Offline)
        for error in [curl.HTTPError("HTTP Error 503: ", 0, answered), plain.HTTPError("503 Server Error", response=answered), curl.JSONDecodeError("x", "", 0),
                      plain.JSONDecodeError("x", "", 0), YFException("Empty fundamentals-timeseries result"), KeyError("x"), PermissionError("x")]:
            with self.subTest(error=error):
                self.assertIs(type(data.trouble(error)), data.Garbled)


if __name__ == "__main__":
    unittest.main()
