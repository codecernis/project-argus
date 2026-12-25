import copy
import json
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from argus import company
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


class Get(Home):
    def get(self, fetch, kind="EQUITY", now=NOW, **kw):
        return company.get("AAA", kind, frame(), now, fetch, **kw)

    def broken(self, ticker):
        raise RuntimeError("no")

    def test_a_failure_uses_the_saved_copy(self):
        good = self.get(lambda t: raw())
        self.assertEqual(self.get(self.broken, now=NOW + timedelta(days=9)), good)
        self.assertEqual(self.get(lambda t: {"info": []}, now=NOW + timedelta(days=9)), good)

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
