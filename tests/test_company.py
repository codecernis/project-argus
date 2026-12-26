import copy
import json
import sqlite3
import time
from datetime import date, datetime, timedelta, timezone
from unittest import mock

import numpy as np
import pandas as pd

from argus import company, data, store
from tests import made_up
from tests.test_report import Home

NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)
NAN = float("nan")
RAW = {
    "info": {"currency": "USD", "financialCurrency": "USD", "sector": "Technology", "industry": "Consumer Electronics", "marketCap": 5.0e12,
             "trailingPE": 38.5, "trailingEps": 9.0, "totalDebt": 9.4e10, "freeCashflow": 1.06e11, "totalCash": 5.6e10, "dividendYield": 0.31, "payoutRatio": 0.118,
             "earningsTimestampStart": 1801170000, "isEarningsDateEstimate": True, "exchangeTimezoneName": "America/New_York"},
    "years": [{"end": f"{y}-09-30", "sales": s, "profit": p, "eps": e} for y, s, p, e in
              ((2026, 4.79e11, 1.3e11, 8.0), (2025, 4.16e11, 1.12e11, 7.0), (2024, 3.91e11, 9.4e10, 6.0), (2023, 3.83e11, 9.7e10, 6.1), (2022, NAN, NAN, NAN))],
}


def raw(**info):
    out = copy.deepcopy(RAW)
    out["info"].update(info)
    out["info"] = {k: v for k, v in out["info"].items() if v is not None}
    return out


def frame():
    return made_up.prices(1800, start="2020-02-01").assign(Dividends=0.0, Splits=0.0)


def tidy(answer, prices=None):
    return company.tidy(answer, frame() if prices is None else prices, NOW)


class Figures(Home):
    def test_a_company(self):
        got, close = tidy(raw()), frame().Close
        years = got.pop("years")
        self.assertEqual(got, {
            "date": "2026-12-25", "currency": "USD", "reports_in": "USD", "sector": "Technology", "industry": "Consumer Electronics", "category": None, "about": None,
            "size": 5.0e12, "pe": 38.5, "loss": False, "bank": False, "debt": 9.4e10, "spare": 1.06e11, "spare_to": None, "cash": 5.6e10, "shares": None, "quarter": None, "holdings": [], "yield": 0.0031, "payout": 0.118, "fee": None,
            "next": {"date": "2027-01-28", "estimate": True}})
        self.assertEqual([y["end"][:4] for y in years], ["2026", "2025", "2024", "2023"])
        self.assertEqual((years[0]["sales"], years[0]["profit"], years[0]["loss"]), (4.79e11, 1.3e11, False))
        self.assertAlmostEqual(years[0]["pe"], close[:"2026-09-30"].iloc[-1] / 8.0)

    def test_what_it_does_in_its_first_sentence(self):
        say = "Apple Inc. designs, makes and sells smartphones, computers and tablets worldwide. The company offers iPhone. It was founded in 1976."
        self.assertEqual(tidy(raw(longBusinessSummary=say))["about"], say.split(" The company")[0])
        for bad in ("Short. Then more words follow after that one.", "word " * 60 + "end. Next", 7):
            self.assertIsNone(tidy(raw(longBusinessSummary=bad))["about"])

    def test_spare_cash_is_the_yearly_statement_when_there_is_one(self):
        answer = raw(freeCashflow=-1.1e9)
        answer["years"][0]["spare"], answer["years"][1]["spare"] = 1.36e11, 9.9e10
        self.assertEqual((tidy(answer)["spare"], tidy(answer)["spare_to"]), (1.36e11, "2026-09-30"))
        answer["years"][0]["spare"] = NAN
        self.assertEqual(tidy(answer)["spare"], -1.1e9)

    def test_spare_cash_is_the_last_four_quarters_when_they_follow_on(self):
        answer = raw()
        answer["years"][0] |= {"end": "2025-12-31", "spare": 7.7e9}
        answer["flows"] = [{"end": e, "spare": -1e9} for e in ("2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31", "2025-09-30")]
        self.assertEqual((tidy(answer)["spare"], tidy(answer)["spare_to"]), (-4e9, "2026-09-30"))
        answer["flows"][1]["spare"] = NAN         # a gap, so not a year
        self.assertEqual((tidy(answer)["spare"], tidy(answer)["spare_to"]), (7.7e9, "2025-12-31"))

    def test_newest_results_without_sales_are_not_passed_over(self):
        answer = raw() | {"quarters": [{"end": "2026-09-30", "sales": NAN}, {"end": "2026-06-30", "sales": 2.0}, {"end": "2025-06-30", "sales": 1.0}]}
        self.assertIsNone(tidy(answer)["quarter"])

    def test_more_or_fewer_shares(self):
        answer = raw()
        for y, n in zip(answer["years"], (12.4e8, 11.3e8, NAN, 9.3e8, NAN)):
            y["shares"] = n
        got = tidy(answer)["shares"]
        self.assertEqual(got["since"], "2023-09-30")
        self.assertAlmostEqual(got["change"], 12.4 / 9.3 - 1)
        answer["years"][0]["shares"] = 93e8         # ten times as many is a split Yahoo missed
        self.assertIsNone(tidy(answer)["shares"])

    def test_the_latest_results_against_a_year_before(self):
        answer = raw() | {"quarters": [{"end": e, "sales": s} for e, s in (("2026-09-30", 2.155e9), ("2026-06-30", 1.6e9), ("2025-09-30", 1.558e9), ("2025-06-30", NAN))]}
        self.assertEqual(tidy(answer)["quarter"], {"end": "2026-09-30", "sales": 2.155e9, "before": 1.558e9, "months": 3})
        del answer["quarters"][1]
        self.assertIsNone(tidy(answer)["quarter"]["months"])
        del answer["quarters"][1]
        self.assertIsNone(tidy(answer)["quarter"])

    def test_what_a_fund_holds(self):
        fund = {"info": {"currency": "USD"}, "years": [], "holdings": [{"name": "Apple Inc", "share": 0.08}, {"name": None, "share": 0.07}, {"name": "B", "share": NAN}]}
        self.assertEqual(tidy(fund)["holdings"], [{"name": "Apple Inc", "share": 0.08}])

    def test_priced_in_one_currency_and_reporting_in_another(self):
        got = tidy(raw(financialCurrency="TWD", trailingPE=22.56))
        self.assertEqual((got["pe"], got["reports_in"], {y["pe"] for y in got["years"]}), (22.56, "TWD", {None}))

    def test_pence(self):
        got = tidy(raw(currency="GBp", financialCurrency="GBP"))
        self.assertEqual((got["currency"], {y["pe"] for y in got["years"]}), ("GBP", {None}))

    def test_a_loss(self):
        answer = raw(trailingEps=-2.26, trailingPE=None)
        answer["years"][1]["eps"] = -3.07
        got = tidy(answer)
        self.assertEqual((got["loss"], got["pe"], got["years"][1]["loss"], got["years"][1]["pe"]), (True, None, True, None))

    def test_a_bank_without_sales_or_spare_cash(self):
        answer = raw(industry="Banks - Regional", freeCashflow=None)
        for y in answer["years"]:
            y["sales"] = None
        got = tidy(answer)
        self.assertEqual((got["bank"], got["spare"], len(got["years"]), got["years"][0]["sales"], got["years"][0]["profit"]), (True, None, 4, None, 1.3e11))

    def test_a_fund(self):
        got = tidy({"info": {"currency": "USD", "category": "Large Blend", "netExpenseRatio": 0.0945, "dividendYield": 1.03}, "years": []})
        self.assertAlmostEqual(got["fee"], 0.000945)
        self.assertEqual((got["category"], got["years"], got["loss"], got["next"]), ("Large Blend", [], False, None))

    def test_no_dividend_and_dont_know(self):
        self.assertEqual(tidy(raw(dividendYield=None))["yield"], 0.0)
        paid = frame()
        paid.iloc[-20, paid.columns.get_loc("Dividends")] = 0.5
        self.assertIsNone(tidy(raw(dividendYield=None), paid)["yield"])

    def test_results_already_out(self):
        self.assertIsNone(tidy(raw(earningsTimestampStart=int((NOW - timedelta(days=1)).timestamp())))["next"])

    def test_rubbish_numbers(self):
        got = tidy(raw(marketCap="n/a", trailingPE=float("inf"), totalDebt=NAN, trailingEps=True, earningsTimestampStart=1e30, exchangeTimezoneName="Nowhere"))
        self.assertEqual([got[k] for k in ("size", "pe", "debt", "next")], [None] * 4)
        json.dumps(got, allow_nan=False)


class Yahoo(Home):
    """What goes wrong at the library, which is stood in for."""
    def ask(self, **parts):
        import yfinance

        class Ticker:
            def __init__(self, ticker):
                pass

            def __getattr__(self, name):
                got = parts.get(name, pd.DataFrame())
                if isinstance(got, Exception):
                    raise got
                return got
        with mock.patch.object(yfinance, "Ticker", Ticker):
            return company.yahoo("AAA")

    def test_no_network_and_slow_down_are_told_apart(self):
        from yfinance.exceptions import YFRateLimitError
        with self.assertRaises(data.Offline) as caught:
            self.ask(info=ConnectionError("no route"))
        self.assertNotIsInstance(caught.exception, data.Busy)
        for parts in ({"info": YFRateLimitError()}, {"info": {"quoteType": "EQUITY"}, "cashflow": YFRateLimitError()}, {"info": {}, "funds_data": YFRateLimitError()}):
            with self.assertRaises(data.Busy):
                self.ask(**parts)

    def test_a_part_cut_short_gives_what_came(self):
        from yfinance.exceptions import YFRateLimitError
        info = {"quoteType": "EQUITY", "currency": "USD"}
        for error, kind in ((YFRateLimitError(), data.Busy), (TimeoutError(), data.Offline)):
            with self.assertRaises(kind) as caught:
                self.ask(info=info, balance_sheet=error)
            self.assertEqual(caught.exception.came["info"], info)
            with self.assertRaises(kind) as caught:
                self.ask(info=info, income_stmt=error)
            self.assertEqual((caught.exception.came["info"], caught.exception.came["years"]), (info, []))

    def test_an_error_page_is_not_a_part_yahoo_lacks(self):
        from curl_cffi.requests.exceptions import HTTPError
        info = {"quoteType": "ETF", "currency": "USD"}
        for error in (HTTPError("HTTP Error 503: ", 0, mock.Mock(status_code=503)), json.JSONDecodeError("not json", "<html>", 0)):
            with self.assertRaises(data.Garbled) as caught:
                self.ask(info=info, funds_data=error)
            self.assertEqual(caught.exception.came["info"], info)
        self.assertEqual(self.ask(info=info, funds_data=HTTPError("HTTP Error 404: ", 0, mock.Mock(status_code=404)))["holdings"], [])

    def test_once_told_to_slow_down_no_more_is_asked(self):
        from yfinance.exceptions import YFRateLimitError
        with self.assertRaises(data.Busy):
            self.ask(info={"quoteType": "EQUITY"}, cashflow=YFRateLimitError(), balance_sheet=TimeoutError())

    def test_what_yahoo_lacks_is_not_a_lost_connection(self):
        from yfinance.exceptions import YFException
        for parts in ({"info": RuntimeError("HTTP Error 404: ")}, {"info": {"quoteType": "EQUITY"}, "income_stmt": YFException("Empty fundamentals-timeseries result")}):
            with self.assertRaisesRegex(data.NoData, "no company figures for AAA"):
                self.ask(**parts)
        with self.assertRaises(data.Garbled):
            self.ask(info=RuntimeError("HTTP Error 401: "))

    def test_a_part_that_fails_loses_only_itself(self):
        self.assertEqual(self.ask(info={"quoteType": "EQUITY"}, cashflow=KeyError("no")), {"info": {"quoteType": "EQUITY"}, "years": [], "quarters": [], "flows": []})


class Get(Home):
    def get(self, fetch, kind="EQUITY", now=NOW, **kw):
        return company.get("AAA", kind, frame(), now, fetch, **kw)

    def broken(self, ticker):
        raise RuntimeError("no")

    def test_a_failure_uses_the_saved_copy(self):
        good = self.get(lambda t: raw())
        self.assertEqual(self.get(self.broken, now=NOW + timedelta(days=9)), good)
        self.assertEqual(self.get(lambda t: {"info": []}, now=NOW + timedelta(days=9)), good)

    def test_a_reply_cut_short_is_shown_but_never_kept(self):
        for error in (data.Busy(), data.Offline()):
            error.came = raw(marketCap=np.float64(7.0)) | {"flows": []}

            def cut(ticker):
                raise error
            self.assertEqual(self.get(cut)["size"], 7.0)
            self.assertIsNone(store.latest("AAA", "reply"))
        good = self.get(lambda t: raw())
        self.assertEqual(self.get(cut, now=NOW + timedelta(days=9)), good)
        error.came = {"info": {}, "years": []}
        self.assertIsNone(company.get("NEW", "EQUITY", frame(), NOW, cut))

    def test_a_reply_reads_back_the_same(self):
        answer = raw(marketCap=np.int64(5 * 10**12), trailingPE=np.float64(38.5), totalDebt=NAN, totalCash=np.float32(0.5), dividendYield=float("inf"),
                     isEarningsDateEstimate=np.bool_(True), exDividendDate=date(2026, 11, 7), when=pd.Timestamp(2026, 1, 2), never=pd.NaT,
                     longBusinessSummary="It makes and sells a great many phones \ud83d.", odd={1, 2}, list=np.array([1, 2]), table=frame())
        answer["info"][date(2026, 1, 1)] = 1
        answer["years"][0] |= {"sales": np.int64(479), "spare": NAN, "shares": np.float64(5e9)}
        good = self.get(lambda t: answer)
        _, form, reply = store.reply("AAA")
        self.assertEqual((form, tidy(reply)), ("yahoo", good))
        self.assertEqual({k: v for k, v in tidy(answer).items() if k != "about"}, {k: v for k, v in good.items() if k != "about"})
        self.assertEqual((good["size"], good["debt"], good["years"][0]["sales"], good["about"]), (5e12, None, 479, "It makes and sells a great many phones ?."))
        info = reply["info"]
        self.assertEqual((info["marketCap"], info["totalDebt"], info["exDividendDate"], info["never"], info["list"]), (5 * 10**12, None, "2026-11-07", None, [1, 2]))
        json.dumps(reply, allow_nan=False)

    def test_every_reply_is_kept(self):
        for week, size in enumerate((1.0, 2.0)):
            self.get(lambda t: raw(marketCap=size), now=NOW + timedelta(days=7 * week))
        last = store.latest("AAA", "reply")
        self.assertEqual([store.reply("AAA", upto)[2] for upto in (last.id - 1, last.id)], [company.plain(raw(marketCap=size)) for size in (1.0, 2.0)])
        self.assertEqual(sorted(p.name for p in self.home.iterdir()), ["argus.db", "argus.db.lock"])

    def test_a_reply_from_before_every_price_has_nothing_worked_out(self):
        self.get(lambda t: raw(dividendYield=None))
        late = frame()
        late.index += pd.Timedelta(days=5000)
        got = company.get("AAA", "EQUITY", late, NOW + timedelta(days=9), self.broken)
        self.assertEqual((got["yield"], [year["pe"] for year in got["years"]]), (None, [None] * 4))

    def test_a_saved_reply_keeps_the_prices_of_its_day(self):
        def at(prices, now, fetch):
            return company.get("AAA", "EQUITY", prices, now, fetch)
        later, now = frame().loc[:"2026-12-31"], NOW + timedelta(days=9)
        good = at(later.loc[:"2026-12-24"], NOW, lambda t: raw(dividendYield=None))
        self.assertEqual(good["yield"], 0.0)
        later.loc["2026-12-28", ["Dividends", "Splits"]] = 1.0, 4.0
        later.loc[:"2026-12-27", "Close"] /= 4          # Yahoo shrinks every day before a split
        got = at(later, now, self.broken)
        for mine, was in zip(got["years"], good["years"]):
            self.assertAlmostEqual(mine.pop("pe"), was.pop("pe"))
        self.assertEqual(got, good)

    def test_a_reply_that_cannot_be_read_is_kept_and_passed_over(self):
        good = self.get(lambda t: raw())
        bad = {"info": {"currency": "USD"}}
        self.assertEqual(self.get(lambda t: bad, now=NOW + timedelta(days=9)), good)
        self.assertEqual(store.reply("AAA")[2], bad)

    def test_figures_from_before_the_store_come_back_as_they_were(self):
        old = {"date": "2026-01-01", "years": [], "size": 1}
        store.save_reply("AAA", old, NOW, form="facts")
        self.assertEqual(self.get(self.broken), old)

    def test_what_is_held_is_used_when_nothing_can_be_saved(self):
        good = self.get(lambda t: raw())
        new = lambda t: raw(marketCap=1.0)
        self.assertEqual(self.get(new, now=NOW - timedelta(days=1)), good)       # a newer reply is held
        con = sqlite3.connect(self.home / "argus.db", autocommit=True)
        con.execute("insert into about values('copied_at', ?)", (NOW.isoformat(),))
        con.close()
        self.assertEqual(self.get(new, now=NOW + timedelta(days=1)), good)       # a copy

    def test_a_damaged_store_stops_no_test(self):
        (self.home / "argus.db").write_bytes(b"not a database" * 100)
        self.assertIsNone(self.get(lambda t: raw()))

    def test_a_failure_with_nothing_saved(self):
        self.assertIsNone(self.get(self.broken))
        self.assertIsNone(self.get(company.nothing))

    def test_an_empty_answer_is_a_failure(self):
        self.assertIsNone(self.get(lambda t: {"info": {}, "years": []}))

    def test_a_fetch_that_hangs(self):
        began = time.monotonic()
        self.assertIsNone(self.get(lambda t: time.sleep(5), wait=0.1))
        self.assertLess(time.monotonic() - began, 1)

    def test_kinds_without_figures_never_ask(self):
        asked = []
        for kind in ("INDEX", "CURRENCY", "FUTURE", "CRYPTOCURRENCY", ""):
            self.assertIsNone(self.get(lambda t: asked.append(t) or raw(), kind))
        self.assertEqual(asked, [])
