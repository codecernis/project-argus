"""Tickers side by side. Answers the app while it's open.

It reads the saved results, never the prices behind them though it says if those are gone, and downloads only exchange rates."""
import json
from itertools import combinations

import numpy as np
import pandas as pd

from argus import data, report, stock
from argus.rates import NAMES, Rates, whole
from argus.talk import newest

FULL, SCAN, MOST = 4, 6, 8      # up to 4 with everything, to 6 at a glance, to 8 as a ranking
CURRENCIES = ("MYR", "USD", "SGD", "EUR", "GBP", "JPY", "AUD", "HKD", "CNY")
RANGES = ("YTD", "1Y", "5Y", "Max")
CARRY = np.timedelta64(7, "D")      # longer than a market's holidays
WEEKS = 52


class Trouble(Exception):
    """Its text is one plain sentence for Kyle."""


class Book:
    """One saved result, with its lists ready for sums."""
    def __init__(self, r: dict):
        if r["format"] != report.FORMAT:
            raise ValueError("an older result")
        self.r = r
        self.days, self.close = dates(r["price"]["dates"]), np.array(r["price"]["close"], float)
        self.tested = dates(r["dates"])      # the days of the balance lists
        self.hold = np.array(r["hold"]["balance"], float)
        self.strategies = {s["id"]: np.array(s["balance"], float) for s in r["strategies"]}
        self.ranges = {x["id"]: x for x in r["ranges"]}
        jump = next((x["ride"]["jump"] for x in r["ranges"] if x["ride"]["jump"]), None)
        self.jump = jump and pd.Timestamp(jump)
        self.coin, self.hundredths = whole(r["currency"])


class Books:
    """Each result read, kept until its file changes."""
    def __init__(self):
        self.held = {}

    def get(self, ticker: str) -> Book | None:
        """None when there's no result of today's format."""
        path = data.folder(ticker) / "result.json"
        try:
            changed = path.stat().st_mtime_ns
            if self.held.get(ticker, (None,))[0] != changed:
                self.held[ticker] = changed, Book(json.loads(path.read_text(encoding="utf-8")))
            return self.held[ticker][1]
        except (OSError, ValueError, KeyError, TypeError):
            return None


def dates(texts: list[str]) -> np.ndarray:
    return np.array(texts, "datetime64[D]")


def iso(days: np.ndarray) -> list[str]:
    return np.datetime_as_string(days, unit="D").tolist()


def six(values: np.ndarray) -> list[float]:
    """6 significant digits, which is plenty for a line and keeps the answer small."""
    values = np.asarray(values, float)
    places = 5 - np.floor(np.log10(np.abs(np.where(values == 0, 1, values)))).astype(int)
    scale = 10.0 ** np.abs(places)
    return np.where(places >= 0, np.round(values * scale) / scale, np.round(values / scale) * scale).tolist()


def asof(days: np.ndarray, values: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The value on each day of `at`, or the last one before it if that's at most 7 days old. Never a later one."""
    if not len(days):
        return np.full(len(at), np.nan)
    last = np.searchsorted(days, at, "right") - 1
    seen = np.maximum(last, 0)
    return np.where((last >= 0) & (at - days[seen] <= CARRY), values[seen], np.nan)


def shared(series: list, start, end, also: list = ()) -> tuple[np.ndarray, list[np.ndarray]]:
    """The days from start to end on which every series has a value, and each one's value on them.

    A series is (days, values). The days come from `series`; `also` must have values too, but adds no days."""
    days = np.unique(np.concatenate([d for d, _ in series]))
    days = days[(days >= start) & (days <= end)]
    values = [asof(d, v, days) for d, v in (*series, *also)]
    kept = ~np.isnan(values).any(axis=0)
    return days[kept], [v[kept] for v in values]


def before(day: np.datetime64, years: int) -> np.datetime64:
    return np.datetime64((pd.Timestamp(day) - pd.DateOffset(years=years)).date())


def new_year(day: np.datetime64) -> np.datetime64:
    return day.astype("datetime64[Y]").astype("datetime64[D]")


def usual(days: np.ndarray, end: np.datetime64, name: str) -> np.datetime64:
    """Where one ticker's own chart would start the range, by stock.ranges' rule."""
    days = days[:np.searchsorted(days, end, "right")]
    if name == "Max":
        return days[0]
    at = np.searchsorted(days, new_year(end)) - 1 if name == "YTD" else np.searchsorted(days, before(end, int(name[:-1])))
    return days[min(max(at, 0), len(days) - 1)]


def month(day: np.datetime64) -> str:
    return f"{day.item():%B %Y}"


class Money:
    """Turns each ticker's coin into the comparison currency, day by day."""
    def __init__(self, books: list[Book], currency: str, rates: Rates):
        self.currency, self.rates = currency, rates
        self.coins = sorted({b.coin for b in books} - {currency})
        needed = sorted(({*self.coins, currency} if self.coins else set()) - {"USD"})
        now = rates.clock()
        got = {c: rates.per_dollar(c, now) if c else pd.Series(dtype=float) for c in needed}
        self.converted = not any(s.empty for s in got.values())
        self.unknown = [b.r["ticker"] for b in books if not b.coin]
        self.legs = {c: (s.index.values.astype("datetime64[D]"), s.to_numpy()) for c, s in got.items()} if self.converted else {}

    def factor(self, coin: str, values: dict):
        """The comparison currency per one coin, given each leg's rate per dollar."""
        return 1.0 if coin == self.currency else values.get(self.currency, 1.0) / values.get(coin, 1.0)

    def window(self, books: list[Book], start, end) -> tuple[np.ndarray, list[np.ndarray], dict]:
        """The shared days, each ticker's close on them, and each leg's rate."""
        days, values = shared([(b.days, b.close) for b in books], start, end, list(self.legs.values()))
        return days, values[:len(books)], dict(zip(self.legs, values[len(books):]))

    def worth(self, book: Book, close: np.ndarray, at: dict) -> np.ndarray:
        return close * self.factor(book.coin, at) if self.converted else close


def lacking(books: list[Book], money: Money, day) -> list[tuple[str, np.ndarray]]:
    """What has no value for that day, not even a carried one: its name in a note, and its days."""
    series = [(f"{b.r['ticker']}'s prices", b.days, b.close) for b in books]
    series += [(f"Argus's {NAMES.get(c, c)} rates", d, v) for c, (d, v) in money.legs.items()]
    return [(words, days) for words, days, values in series if np.isnan(asof(days, values, np.array([day]))[0])]


def union(books: list[Book], start, end) -> np.ndarray:
    """Every day from start to end on which any of them has a price."""
    days = np.unique(np.concatenate([b.days for b in books]))
    return days[(days >= start) & (days <= end)]


def shortened(books: list[Book], money: Money, name: str, start, end) -> str | None:
    """The note naming what made the range start over a week late."""
    if name == "Max":
        ideal = min(b.days[0] for b in books)
    else:
        ideal = new_year(end) - np.timedelta64(1, "D") if name == "YTD" else before(end, int(name[:-1]))
    if start - ideal <= CARRY:
        return None
    days = union(books, ideal, end)
    waits = [(usual(b.days, end, name), b.days, b.r["ticker"], "does", f"{b.r['ticker']}'s prices") for b in books]
    for c, (d, v) in money.legs.items():
        known = ~np.isnan(asof(d, v, days))
        waits.append((days[np.argmax(known)] if known.any() else end, d, f"Argus's {NAMES.get(c, c)} rates", "do", f"Argus's {NAMES.get(c, c)} rates"))
    since, own, who, does, what = max(waits, key=lambda x: x[0])
    if since != start:
        return f"Starts {month(start)}, the first day all of them have a price{' and a rate' if money.legs else ''}."
    return f"Starts {month(start)}, when {who} {does}." if own[0] > ideal else f"Starts {month(start)}, after a gap in {what}."


def ending(books: list[Book], money: Money, end, last) -> str | None:
    """The note saying why the chart stops where it does, when some ticker goes on."""
    when = f"Ends {data.day(last.item())}"
    later = union(books, last, end)[1:]
    if len(later):
        what, days = lacking(books, money, later[0])[0]
        till = days[days <= later[0]][-1]
        if what.startswith("Argus") and days[-1] == till:
            return f"{when}, because {what} stop on {data.day(till.item())}."
        return f"{when}, because of a gap in {what} from {data.day(till.item())}."
    if max(b.days[-1] for b in books) > end:
        return f"{when}, the last day {next(b for b in books if b.days[-1] == end).r['ticker']} has."
    return None


def skipped(books: list[Book], money: Money, days: np.ndarray) -> str | None:
    """The note on days left out of the middle, so a gap in one can't quietly hide what another did."""
    gone = np.setdiff1d(union(books, days[0], days[-1]), days)
    if not len(gone):
        return None
    who = dict.fromkeys(what for day in gone for what, _ in lacking(books, money, day))
    return f"The chart leaves out {len(gone)} {'day' if len(gone) == 1 else 'days'}, because of gaps in {' and '.join(who)}."


def fall(book: Book, money: Money, own: np.ndarray, values: np.ndarray, days: np.ndarray) -> float:
    """The worst drop in the comparison currency from the first of `days` to the last, on the ticker's own days, so another one's gap can't hide it."""
    first, last = (int(np.searchsorted(own, d, "right")) - 1 for d in (days[0], days[-1]))
    mine = slice(first, last + 1)
    each = values[mine] * money.factor(book.coin, {c: asof(d, v, np.maximum(own[mine], days[0])) for c, (d, v) in money.legs.items()})
    each = each[~np.isnan(each)]
    return float((each / np.maximum.accumulate(each) - 1).min())


def figures(book: Book, money: Money, name: str, days: np.ndarray, close: np.ndarray, at: dict) -> dict:
    r, n = book.r, len(book.days)
    first, last = (int(np.searchsorted(book.days, d, "right")) - 1 for d in (days[0], days[-1]))
    saved = book.ranges[name]
    if (first, last) == (saved["from"], n - 1):      # the same days as its own page, so the same figures to the last digit
        growth, ride = saved["change"], saved["ride"]
    else:
        own = pd.Series(book.close[first:last + 1], index=pd.DatetimeIndex(book.days[first:last + 1]))
        growth, ride = float(own.iloc[-1] / own.iloc[0] - 1), stock.ride(own, r["days"], book.jump)
    worth = money.worth(book, close, at)
    foreign = money.converted and book.coin != money.currency
    rate = drop_in = growth_in = price_in = None
    if foreign:
        factor = money.factor(book.coin, at)
        rate = float(factor[-1] / factor[0] - 1)
        growth_in = (1 + growth) * (1 + rate) - 1
        drop_in = fall(book, money, book.days, book.close, days)
        if r["kind"] != "INDEX":
            price_in = six(book.close[-1] / book.hundredths * money.rates.between(book.coin, money.currency).iloc[-1])
    return {
        "ticker": r["ticker"], "name": r["name"], "kind": r["kind"], "currency": r["currency"], "coin": book.coin,
        "through": r["through"], "ran": r["ran"], "price": r["price"]["close"][-1], "price_in": price_in,
        "growth": growth, "growth_in": growth_in, "rate": rate, "drop": ride["drop"], "drop_in": drop_in, "swing": ride["swing"],
        "line": six(100 * worth / worth[0]),
        "page": {"from": r["price"]["dates"][saved["from"]], "to": r["price"]["dates"][-1], "growth": saved["change"], "drop": saved["ride"]["drop"]},
        "lately": r["lately"], "company": r["company"], "notes": r["notes"],
    }


def together(books: list[Book], money: Money, end) -> dict:
    """How alike each two tickers' weekly growth was, over up to five years whatever the range."""
    days, closes, at = money.window(books, before(end, 5), end)
    week = (days.astype(int) + 5) // 7       # weeks end on Friday
    ends = np.flatnonzero(np.append(week[1:] != week[:-1], True)) if len(days) else []
    grown = []
    for book, close in zip(books, closes):
        worth = money.worth(book, close, at)[ends]
        grown.append(worth[1:] / worth[:-1] - 1)
    pairs = []
    for a, b in combinations(range(len(books)), 2):
        x, y = grown[a], grown[b]
        alike = float(np.corrcoef(x, y)[0, 1]) if len(x) >= WEEKS and np.ptp(x) > 0 and np.ptp(y) > 0 else None
        pairs.append({"a": books[a].r["ticker"], "b": books[b].r["ticker"], "weeks": len(x), "together": alike})
    return {"from": iso(days[:1])[0] if len(days) else None, "all": pairs}


def grid(books: list[Book], start, end) -> dict | None:
    """Each strategy's growth on each ticker, from the saved balances."""
    days, _ = shared([(b.tested, b.hold) for b in books], start, end)
    if len(days) < 2:
        return None
    ends = days[[0, -1]]

    def growth(book: Book, balance: np.ndarray) -> float | None:
        first, last = asof(book.tested, balance, ends)
        return float(last / first - 1) if first > 0 else None      # one that had lost everything has nothing to grow
    about = {}
    for book in books:
        for s in book.r["strategies"]:
            about.setdefault(s["id"], {"id": s["id"], "name": s["name"], "description": s["description"]})
    late = days[0] - start > CARRY
    return {
        "from": iso(days[:1])[0],
        "note": f"The strategies start {month(days[0])}, because their first two years go on learning." if late else None,
        "hold": [growth(b, b.hold) for b in books],
        "strategies": [s | {"growth": [growth(b, b.strategies[i]) if i in b.strategies else None for b in books]} for i, s in about.items()],
    }


def rank(books: list[Book], currency: str, name: str) -> dict:
    """How the strategies did on each ticker against just holding it, over the days all their balances share."""
    start, end = max(b.tested[0] for b in books), min(b.tested[-1] for b in books)
    days, _ = shared([(b.tested, b.hold) for b in books], start, end)
    if len(days) < 2 or days[-1] - days[0] < np.timedelta64(360, "D"):
        young, old = max(books, key=lambda b: b.tested[0]), min(books, key=lambda b: b.tested[-1])
        # Whichever cuts more off the others is the one to take out.
        early = max(b.tested[-1] for b in books) - end > start - min(b.tested[0] for b in books)
        raise Trouble("These tickers' strategies share under a year, which is too short to rank. "
                      + (f"{old.r['ticker']}'s end first" if early else f"{young.r['ticker']}'s start last") + ", so try taking it out.")
    ends, years = days[[0, -1]], (days[-1] - days[0]).astype(int) / 365.25

    def yearly(book: Book, balance: np.ndarray) -> float:
        first, last = asof(book.tested, balance, ends)
        return float((last / first) ** (1 / years) - 1) if first > 0 else -1.0     # it had already lost everything, which the middle one has to count
    hold, about = [yearly(b, b.hold) for b in books], {}
    for book in books:
        for s in book.r["strategies"]:
            about.setdefault(s["id"], {"id": s["id"], "name": s["name"], "description": s["description"], "above": [None] * len(books), "stood": [None] * len(books)})
    for i, book in enumerate(books):
        for s in book.r["strategies"]:
            about[s["id"]]["stood"][i] = None if s["luck"] is None else report.stands_out(s)
        for s, balance in book.strategies.items():
            about[s]["above"][i] = yearly(book, balance) - hold[i]
    above = [[a for s in about.values() if (a := s["above"][i]) is not None] for i in range(len(books))]
    luck = [[s for s in b.r["strategies"] if s["luck"] is not None] for b in books]
    wins, tries = [sum(map(report.stands_out, one)) for one in luck], sum(map(len, luck))
    late = next(b for b in books if b.tested[0] == start)
    rest = [b for b in books if b is not late]
    other, _ = shared([(b.tested, b.hold) for b in rest], max(b.tested[0] for b in rest), end)
    sooner = len(other) and days[0] - other[0] > np.timedelta64(365, "D")
    without = f" Without it they'd start {month(other[0])}{', and the order could change' if len(rest) > SCAN else ''}." if sooner else ""
    everyday = np.unique(np.concatenate([b.tested for b in books]))

    def gap(day) -> str:
        return " and ".join(b.r["ticker"] for b in books if np.isnan(asof(b.tested, b.hold, np.array([day]))[0]))
    early, later = everyday[(everyday >= start) & (everyday < days[0])], everyday[(everyday <= end) & (everyday > days[-1])]
    notes = [f"Starts {month(days[0])}, because of a gap in {gap(early[-1])}'s prices." if len(early)
             else f"Starts {month(days[0])}, when {late.r['ticker']}'s strategies do.{without}" if start - min(b.tested[0] for b in books) > CARRY else None,
             f"Ends {data.day(days[-1].item())}, because of a gap in {gap(later[0])}'s prices." if len(later)
             else f"Ends {data.day(days[-1].item())}, the last day {next(b for b in books if b.tested[-1] == end).r['ticker']} has."
             if max(b.tested[-1] for b in books) > end else None]
    blank = dict.fromkeys(("price_in", "growth", "growth_in", "rate", "drop", "drop_in", "swing", "line", "page"))
    return {
        "untested": [], "range": name, "currency": currency, "converted": True, "from": iso(days[:1])[0], "to": iso(days[-1:])[0],
        "notes": [n for n in notes if n], "rates": [], "dates": [],
        "tickers": [{**{k: b.r[k] for k in ("ticker", "name", "kind", "currency", "through", "ran", "lately", "company", "notes")},
                     "coin": b.coin, "price": b.r["price"]["close"][-1], **blank} for b in books],
        "pairs": None, "grid": None,
        "rank": {"years": float(years), "hold": hold, "typical": [float(np.median(a)) if a else None for a in above], "strategies": list(about.values()),
                 "wins": wins, "tested": [len(x) for x in luck], "tries": tries, "expected": tries * (1 - report.SURE), "lucky": sum(wins)},
    }


def window(books: list[Book], money: Money, name: str) -> tuple[np.datetime64, np.ndarray, list[np.ndarray], dict]:
    """The range's last day as wanted, then the shared days, closes and rates."""
    end = min(b.days[-1] for b in books)
    start = max(usual(b.days, end, name) for b in books) if all(b.days[0] <= end for b in books) else end
    days, closes, at = money.window(books, start, end)
    if len(days) < 2:
        if len(shared([(b.days, b.close) for b in books], start, end)[0]) > 1:
            raise Trouble("Argus has no exchange rates for these days. Try a longer range, or connect to the internet and try again.")
        raise Trouble("These tickers share too few days to compare.")
    return end, days, closes, at


def full(books: list[Book], currency: str, name: str, rates: Rates) -> dict:
    money = Money(books, currency, rates)
    end, days, closes, at = window(books, money, name)
    notes = [shortened(books, money, name, days[0], end), ending(books, money, end, days[-1]), skipped(books, money, days)]
    if money.unknown:
        notes.append(f"Yahoo doesn't say what currency {' and '.join(money.unknown)} is in, so everything is in its own currency.")
    elif not money.converted:
        notes.append("The disk is full, so Argus couldn't save exchange rates, and everything is in its own currency." if rates.full & {*money.coins, currency} else "Couldn't get exchange rates, so everything is in its own currency.")
    elif missed := [c for c in money.legs if rates.unreached(c)]:
        dated = min(d[-1] for d, _ in money.legs.values())
        notes.append(f"{rates.why(missed[0])}, so the exchange rates are from {data.day(dated.item())}.")
    newest_rates = []
    for coin in money.coins if money.converted else []:
        got = rates.between(coin, currency)
        newest_rates.append({"currency": coin, "rate": six(got.iloc[-1]), "date": str(got.index[-1].date())})
    return {
        "untested": [], "range": name, "currency": currency, "converted": money.converted,
        "from": iso(days[:1])[0], "to": iso(days[-1:])[0], "notes": [n for n in notes if n], "rates": newest_rates, "dates": iso(days),
        "tickers": [figures(b, money, name, days, close, at) for b, close in zip(books, closes)],
        **({"pairs": together(books, money, days[-1]), "grid": grid(books, days[0], days[-1])} if len(books) <= FULL else {"pairs": None, "grid": None}), "rank": None,
    }


def unheld(books: list[Book]) -> list[str]:
    """The note on results whose prices are gone, after a restore perhaps. The figures are as they were saved, never worked out from other prices."""
    try:
        gone = [b.r["ticker"] for b in books if b.r.get("data") is not None and not data.holds(b.r["ticker"], b.r["data"])]
    except data.NoData as error:
        return [str(error)]
    if not gone:
        return []
    one = len(gone) == 1
    return [f"{' and '.join(filter(None, [', '.join(gone[:-1]), gone[-1]]))} {'was' if one else 'were'} tested with prices Argus no longer holds, so test {'it' if one else 'them'} again."]


def asked(question: dict, books: Books, rates: Rates) -> dict:
    tickers, currency, name = question.get("tickers"), question.get("currency"), question.get("range")
    if not isinstance(tickers, list) or len(tickers) < 2:
        raise Trouble("Comparing needs two tickers or more.")
    if len(tickers) > MOST:
        raise Trouble("Eight tickers is the most.")
    tickers = [data.clean(t) for t in tickers]
    if len(set(tickers)) < len(tickers):
        raise Trouble("The same ticker is in the list twice.")
    if currency not in CURRENCIES:
        raise Trouble("Argus can't compare in that currency.")
    if name not in RANGES:
        raise Trouble("Argus doesn't have that range.")
    if "mix" in question:
        from argus import mix      # here, because mix is built from this module
        mix.check(question["mix"], len(tickers))
    got = [books.get(t) for t in tickers]
    if untested := [t for t, book in zip(tickers, got) if book is None]:
        return {"untested": untested}
    if "mix" in question:
        mixed = mix.answer(got, currency, name, rates, question["mix"])
        stale = ["The disk is full, so the exchange rates are the last ones saved."] if mixed["converted"] and rates.full & ({b.coin for b in got} | {currency}) else []
        return {"mix": mixed | {"note": " ".join(filter(None, [mixed["note"], *stale, *unheld(got)])) or None}}
    done = full(got, currency, name, rates) if len(got) <= SCAN else rank(got, currency, name)
    return done | {"notes": done["notes"] + unheld(got)}


def answer(question: dict, books: Books, rates: Rates) -> dict:
    reply = {"id": question.get("id"), "trouble": None}
    try:
        return reply | asked(question, books, rates)
    except (Trouble, data.NoData) as error:
        return reply | {"trouble": str(error)}
    except (Exception, SystemExit) as error:
        return reply | {"trouble": " ".join(f"That didn't work. {type(error).__name__}: {error}".split())}


def serve(lines, say) -> None:
    books, rates = Books(), Rates()
    for question in newest(lines, kind=lambda q: "mix" in q):
        say(json.dumps(answer(question, books, rates), separators=(",", ":")))
