"""What Yahoo says about a company or fund: size, profit, debt, dividend and next results. None of it is checked elsewhere."""
import json
import math
import re
import threading
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from argus import data, store

KINDS = ("EQUITY", "ETF", "MUTUALFUND")
SMALL = {"GBp": "GBP", "ZAc": "ZAR", "ILA": "ILS"}      # prices in hundredths, such as pence. Everything else is in the whole currency
ROWS = {"sales": "Total Revenue", "profit": "Net Income", "eps": "Diluted EPS"}


def nothing(ticker: str) -> dict:
    """The default, so only the real app and command ever ask Yahoo."""
    raise LookupError("not asked for")


def yahoo(ticker: str) -> dict:
    """The whole reply. If it's cut short, the error has what came."""
    cut = []

    def extra(ask, instead, needed=False):
        """A part worth having, but not worth losing the rest over. Only one that Yahoo lacks may be left out of a whole reply, unless it's needed."""
        if cut and isinstance(cut[-1], data.Busy):
            return instead          # told to slow down, so no more is asked
        try:
            return ask()
        except Exception as error:
            trouble = data.trouble(error)
            page = getattr(error, "response", None) is not None or isinstance(error, json.JSONDecodeError)      # an error page, not an answer
            if not isinstance(trouble, data.Garbled) or page and not absent(error):
                cut.append(trouble)
            elif needed:
                raise
            return instead
    try:
        reply = asked(ticker, extra)
    except Exception as error:
        if absent(error):
            raise none(ticker) from error
        raise data.trouble(error) from error
    if cut:
        cut[-1].came = reply
        raise cut[-1]
    return reply


def absent(error: Exception) -> bool:
    """Whether Yahoo said it has nothing, in yfinance's words."""
    return bool(re.match(r"(HTTP Error )?404\b|Empty fundamentals", str(error)))


def none(ticker: str) -> data.NoData:
    return data.NoData(f"Yahoo has no company figures for {ticker}.")


def asked(ticker: str, extra) -> dict:
    found = data.quiet_yahoo().Ticker(ticker)
    info = found.info
    if info.get("quoteType") != "EQUITY":
        return {"info": info, "years": [], "holdings": extra(lambda: [
            {"name": row["Name"], "share": row["Holding Percent"]} for _, row in found.funds_data.top_holdings.iterrows()], [])}
    table, spare, shares, latest, flows = extra(lambda: found.income_stmt, pd.DataFrame(), needed=True), *(extra(lambda n=n: getattr(found, n), pd.DataFrame()) for n in ("cashflow", "balance_sheet", "quarterly_income_stmt", "quarterly_cashflow"))
    return {
        "info": info,
        "years": [{"end": str(end.date()), "spare": cell(spare, "Free Cash Flow", end), "shares": cell(shares, "Ordinary Shares Number", end)}
                  | {key: cell(table, row, end) for key, row in ROWS.items()} for end in table.columns],
        "quarters": [{"end": str(end.date()), "sales": cell(latest, ROWS["sales"], end)} for end in latest.columns],
        "flows": [{"end": str(end.date()), "spare": cell(flows, "Free Cash Flow", end)} for end in flows.columns],
    }


def cell(table: pd.DataFrame, row: str, end):
    return table.at[row, end] if row in table.index and end in table.columns else None


def number(x) -> float | None:
    """A real number, or nothing. Yahoo sends blanks, text and infinity."""
    try:
        x = None if isinstance(x, (bool, str)) or x is None else float(x)
    except (TypeError, ValueError):
        return None
    return x if x is not None and math.isfinite(x) else None


def share(x) -> float | None:
    """A percentage as a fraction."""
    x = number(x)
    return None if x is None else round(x / 100, 8)


def text(x) -> str | None:
    return x if isinstance(x, str) and x else None


def first_sentence(x) -> str | None:
    """What a company does, if Yahoo says it in one sentence of a readable length."""
    found = re.split(r"(?<=\.)\s+(?=[A-Z])", text(x) or "")[0].strip()
    return found if 6 <= len(found.split()) <= 45 else None


def coming(info: dict, now: datetime) -> dict | None:
    """The next results, unless they're out already."""
    stamp = number(info.get("earningsTimestampStart"))
    try:
        zone = ZoneInfo(info.get("exchangeTimezoneName") or "UTC")
        when = datetime.fromtimestamp(stamp, zone).date()
    except (TypeError, ValueError, KeyError, OverflowError, OSError):
        return None
    if when < now.astimezone(zone).date():
        return None
    return {"date": str(when), "estimate": info.get("isEarningsDateEstimate") is not False}


def one_year(row: dict, close: pd.Series, same: bool) -> dict:
    eps, before = number(row["eps"]), close[:row["end"]]
    price = before.iloc[-1] if same and eps is not None and eps > 0 and len(before) else None
    return {"end": row["end"], "sales": number(row["sales"]), "profit": number(row["profit"]),
            "pe": None if price is None else float(price / eps), "loss": eps is not None and eps <= 0}


def share_count(years: list[dict]) -> dict | None:
    """How the number of shares has changed over the years known. Four times as many is more likely a split Yahoo missed."""
    known = [(y["end"], n) for y in years if (n := number(y.get("shares"))) and n > 0]
    if len(known) < 2 or known[0][0] != years[0]["end"]:
        return None
    ratio = known[0][1] / known[-1][1]
    return {"since": known[-1][0], "change": ratio - 1} if 0.25 < ratio < 4 else None


def latest(quarters: list[dict]) -> dict | None:
    """The newest results' sales, and the same months' a year before."""
    known = sorted((q["end"], n) for q in quarters if (n := number(q["sales"])) is not None)
    if not known or known[-1][0] != max(q["end"] for q in quarters):       # the newest are out, but not their sales
        return None
    end, sales = known[-1]
    before = [n for when, n in known if 350 <= (pd.Timestamp(end) - pd.Timestamp(when)).days <= 380 and n > 0]
    ends = sorted(q["end"] for q in quarters)
    gap = round((pd.Timestamp(end) - pd.Timestamp(ends[ends.index(end) - 1])).days / 30.4)
    return {"end": end, "sales": sales, "before": before[-1], "months": gap if gap in (3, 6) else None} if before else None


def spare_cash(info: dict, years: list[dict], flows: list[dict]) -> tuple[float | None, str | None]:
    """A year's free cash flow and the day that year ended: the last four quarters, or the last financial year. Yahoo's own quick figure can be far off, so it comes last."""
    last = sorted(((f["end"], n) for f in flows if (n := number(f["spare"])) is not None), reverse=True)[:4]
    gaps = [(pd.Timestamp(a[0]) - pd.Timestamp(b[0])).days for a, b in zip(last, last[1:])]
    if len(last) == 4 and all(80 <= g <= 100 for g in gaps) and years and last[0][0] >= years[0]["end"]:
        return sum(n for _, n in last), last[0][0]
    if years and (year := number(years[0].get("spare"))) is not None:
        return year, years[0]["end"]
    return number(info.get("freeCashflow")), None


def tidy(raw: dict, prices: pd.DataFrame, now: datetime) -> dict:
    info = raw["info"]
    priced, reports = text(info.get("currency")), text(info.get("financialCurrency"))
    eps, payout = number(info.get("trailingEps")), number(info.get("payoutRatio"))
    loss, paid = eps is not None and eps <= 0, share(info.get("dividendYield"))
    if paid is None and len(prices) and not prices.Dividends[prices.index > prices.index[-1] - pd.Timedelta(days=365)].any():
        paid = 0.0
    told = sorted(raw["years"], key=lambda y: y["end"], reverse=True)
    years = [one_year(y, prices.Close, priced == reports) for y in told]
    spare, spare_to = spare_cash(info, told, raw.get("flows", []))
    return {
        "date": str(now.date()), "currency": SMALL.get(priced, priced), "reports_in": reports,
        "sector": text(info.get("sector")), "industry": text(info.get("industry")), "category": text(info.get("category")),
        "about": first_sentence(info.get("longBusinessSummary")) if raw["years"] else None,
        "size": number(info.get("marketCap")), "pe": None if loss else number(info.get("trailingPE")), "loss": loss,
        "bank": (text(info.get("industry")) or "").startswith("Banks"), "debt": number(info.get("totalDebt")), 
        "spare": spare, "spare_to": spare_to, "cash": number(info.get("totalCash")),
        "shares": share_count(told[:4]), "quarter": latest(raw.get("quarters", [])),
        "holdings": [{"name": h["name"], "share": number(h["share"])} for h in raw.get("holdings", []) if text(h["name"]) and number(h["share"])][:3],
        "yield": paid, "payout": payout if payout and payout > 0 else None, "fee": share(info.get("netExpenseRatio")),
        "next": coming(info, now), "years": [y for y in years if y["sales"] is not None or y["profit"] is not None][:4],
    }


def plain(x):
    """A reply with only what JSON can hold, so it can be kept. Missing numbers are None, and dates are text."""
    if isinstance(x, dict):
        return {str(key): plain(value) for key, value in x.items()}
    if isinstance(x, (list, tuple, set, np.ndarray)):
        return [plain(value) for value in x]
    if isinstance(x, (np.number, np.bool_)):
        x = x.item()
    if x is None or isinstance(x, (bool, int)) or isinstance(x, float) and math.isfinite(x):
        return x
    if x is pd.NaT or x is pd.NA or isinstance(x, float) and math.isnan(x):
        return None
    return str(x).encode(errors="replace").decode()      # half an emoji can't be saved


def at_the_time(prices: pd.DataFrame, info: dict, when: datetime) -> pd.DataFrame:
    """The days that were over when a reply came, as they were before any later split shrank them."""
    later = prices.index >= pd.Timestamp(data.today(text(info.get("exchangeTimezoneName")) or "UTC", when))
    splits, over = prices.Splits[later], prices[~later]
    return over.assign(Close=over.Close * splits[splits > 0].prod())


def read(found: tuple[store.Fetch, str, dict], prices: pd.DataFrame) -> dict | None:
    """The figures from one saved reply, as they were when it came. None if it can't be read."""
    fetch, form, reply = found
    if form == "facts":         # from before the store, which kept only the figures
        return reply
    try:
        return tidy(reply, at_the_time(prices, reply["info"], fetch.at), fetch.at)
    except Exception:
        return None


def held(ticker: str, prices: pd.DataFrame) -> dict | None:
    """The figures from the newest reply that can still be read."""
    found = store.reply(ticker)
    while found:
        if (got := read(found, prices)) is not None:
            return got
        found = store.reply(ticker, found[0].id - 1)
    return None


def keep(ticker: str, sent: dict, now: datetime) -> dict | None:
    """Save a reply that has something in it, and give it as it was saved."""
    if not sent["info"].get("currency"):
        return None
    reply = plain(sent)
    store.save_reply(ticker, reply, now)
    return reply


def get(ticker: str, kind: str, prices: pd.DataFrame, now: datetime | None = None, fetch=nothing, wait: float = 10) -> dict | None:
    """The figures, or the last saved ones, or None. Nothing that goes wrong here may stop a test."""
    if kind not in KINDS:
        return None
    now, answer, came = (now or datetime.now(timezone.utc)).astimezone(timezone.utc), [], []

    def ask():
        try:
            answer.append(fetch(ticker))
        except Exception as error:
            came.append(getattr(error, "came", None))
    asking = threading.Thread(target=ask, daemon=True)      # a hung one is left behind, and ends with Argus
    asking.start()
    asking.join(wait)
    try:
        if answer and (reply := keep(ticker, answer[0], now)):
            return tidy(reply, prices, now)
    except Exception:
        pass        # not saved or not readable, so what's held has to do
    try:
        if (last := held(ticker, prices)) is not None:
            return last
        cut = came and came[0]          # not saved, as it would pass for a whole one
        return tidy(plain(cut), prices, now) if cut and cut["info"].get("currency") else None
    except Exception:
        return None
