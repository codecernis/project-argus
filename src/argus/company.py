"""What Yahoo says about a company or fund: size, profit, debt, dividend and next results. None of it is checked elsewhere."""
import json
import math
import re
import threading
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from argus import data
from argus.files import write_json

KINDS = ("EQUITY", "ETF", "MUTUALFUND")
SMALL = {"GBp": "GBP", "ZAc": "ZAR", "ILA": "ILS"}      # prices in hundredths, such as pence. Everything else is in the whole currency
ROWS = {"sales": "Total Revenue", "profit": "Net Income", "eps": "Diluted EPS"}


def nothing(ticker: str) -> dict:
    """The default, so only the real app and command ever ask Yahoo."""
    raise LookupError("not asked for")


def yahoo(ticker: str) -> dict:
    found = data.quiet_yahoo().Ticker(ticker)
    info = found.info
    if info.get("quoteType") != "EQUITY":
        return {"info": info, "years": []}
    table = found.income_stmt
    return {"info": info, "years": [
        {"end": str(end.date())} | {key: table.at[row, end] if row in table.index else None for key, row in ROWS.items()} for end in table.columns]}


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


def tidy(raw: dict, prices: pd.DataFrame, now: datetime) -> dict:
    info = raw["info"]
    priced, reports = text(info.get("currency")), text(info.get("financialCurrency"))
    eps, payout = number(info.get("trailingEps")), number(info.get("payoutRatio"))
    loss, paid = eps is not None and eps <= 0, share(info.get("dividendYield"))
    if paid is None and not prices.Dividends[prices.index > prices.index[-1] - pd.Timedelta(days=365)].any():
        paid = 0.0
    years = [one_year(y, prices.Close, priced == reports) for y in sorted(raw["years"], key=lambda y: y["end"], reverse=True)]
    return {
        "date": str(now.date()), "currency": SMALL.get(priced, priced), "reports_in": reports,
        "sector": text(info.get("sector")), "industry": text(info.get("industry")), "category": text(info.get("category")),
        "about": first_sentence(info.get("longBusinessSummary")) if raw["years"] else None,
        "size": number(info.get("marketCap")), "pe": None if loss else number(info.get("trailingPE")), "loss": loss,
        "bank": (text(info.get("industry")) or "").startswith("Banks"), "debt": number(info.get("totalDebt")), "spare": number(info.get("freeCashflow")),
        "yield": paid, "payout": payout if payout and payout > 0 else None, "fee": share(info.get("netExpenseRatio")),
        "next": coming(info, now), "years": [y for y in years if y["sales"] is not None or y["profit"] is not None][:4],
    }


def get(ticker: str, kind: str, prices: pd.DataFrame, now: datetime | None = None, fetch=nothing, wait: float = 10) -> dict | None:
    """The figures, or the last saved ones, or None. Nothing that goes wrong here may stop a test."""
    if kind not in KINDS:
        return None
    now, answer, path = now or datetime.now(timezone.utc), [], data.folder(ticker) / "facts.json"

    def ask():
        try:
            answer.append(fetch(ticker))
        except Exception:
            pass
    asking = threading.Thread(target=ask, daemon=True)      # a hung one is left behind, and ends with Argus
    asking.start()
    asking.join(wait)
    try:
        if answer and answer[0]["info"].get("currency"):
            got = tidy(answer[0], prices, now)
            write_json(path, got)
            return got
    except Exception:
        pass
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        return saved if isinstance(saved, dict) and "years" in saved else None
    except (OSError, ValueError):
        return None
