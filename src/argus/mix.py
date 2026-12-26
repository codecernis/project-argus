"""What a split of money between two to four tickers would have done, from their saved balances."""
import numpy as np

from argus import data, report
from argus.compare import CARRY, FULL, Book, Money, Trouble, fall, iso, month, shared, six, skipped, window
from argus.rates import Rates
from argus.watch import sound

YEAR = 360      # fewer days than this and a yearly figure would be a guess


def check(mix, count: int) -> None:
    """What can be refused before any result is read, so nothing is tested for a mix that can't be."""
    if count > FULL:
        raise Trouble("A mix takes two to four tickers.")
    if not sound(mix, count):
        raise Trouble("A mix needs a weight for each ticker, in steps of 5 that add up to 100.")


def tested(books: list[Book], strategy: str) -> None:
    if strategy != "hold" and (without := [b for b in books if strategy not in b.strategies]):
        name = next((s["name"] for b in books for s in b.r["strategies"] if s["id"] == strategy), None)
        raise Trouble(f"{without[0].r['ticker']} wasn't tested with {name}." if name else "Argus doesn't have that strategy for these tickers.")


def resets(books: list[Book], days: np.ndarray) -> list[int]:
    """Each new year's first day on which every ticker has a price of its own, since a shut market can't be traded."""
    open_ = np.all([np.isin(days, b.tested) for b in books], axis=0)
    years = days.astype("datetime64[Y]")
    first = {}
    for i in np.flatnonzero(open_ & (years > years[0])):
        first.setdefault(years[i], int(i))
    return list(first.values())


def split(books: list[Book], weights: list[float], grown: np.ndarray, days: np.ndarray, at: list[int]) -> tuple[np.ndarray, float]:
    """Each part's worth on each day, from 1 in all, put back to its weight on the days of `at`. Also what that cost."""
    weights, parts, cost = np.array(weights), np.array(weights)[:, None] * grown, 0.0
    for i in at:
        if lost := [b for b, g in zip(books, grown[:, i]) if g <= 0]:
            raise Trouble(f"{lost[0].r['ticker']} had lost everything by {month(days[i])}, so it can't be reset. Only Leave it alone can show this.")
        total = parts[:, i].sum()
        fee = sum(b.r["cost"] / 10_000 * moved for b, moved in zip(books, np.abs(weights * total - parts[:, i])))
        parts[:, i:] = (weights * (total - fee))[:, None] * grown[:, i:] / grown[:, i:i + 1]
        cost += fee / total
    return parts, float(cost)


def figures(line: np.ndarray, days: np.ndarray) -> dict:
    span = int((days[-1] - days[0]).astype(int))
    return {
        "line": six(100 * line), "growth": float(line[-1] - 1),
        "annual": float(line[-1] ** (365.25 / span) - 1) if span >= YEAR else None,
        "drop": float((line / np.maximum.accumulate(line) - 1).min()),
    }


def few(books: list[Book]) -> str:
    young, old = max(books, key=lambda b: b.tested[0]), min(books, key=lambda b: b.tested[-1])
    if young.tested[0] < old.tested[-1]:
        return "These tickers' tested results share too few days here. Try a longer range."
    return f"{young.r['ticker']}'s tested results start too late to share with {old.r['ticker']}'s. Take one of them out."


def later(books: list[Book], strategy: str, wanted, start) -> str | None:
    """The note on a mix that starts over a week after the range does. What fell in between is missing from it."""
    if start - wanted <= CARRY:
        return None
    late = max(books, key=lambda b: b.tested[0])
    if start - late.tested[0] > CARRY:
        return f"Starts {month(start)}, the first day all of them have results{' and exchange rates' if len({b.coin for b in books}) > 1 else ''}. Anything that fell before then isn't counted."
    even = ", even when you just hold" if strategy == "hold" else ""
    return f"Starts {month(start)}, not {month(wanted)}, because Argus keeps {late.r['ticker']}'s first two years for strategies to learn from{even}. Anything that fell before then isn't counted."


def stood(book: Book, strategy: str) -> bool | None:
    """Whether the strategy's timing stood out from luck on this one. None where it traded too little to say."""
    s = next(s for s in book.r["strategies"] if s["id"] == strategy)
    return None if s.get("luck") is None else report.stands_out(s)


def answer(books: list[Book], currency: str, name: str, rates: Rates, mix) -> dict:
    weights, strategy, reset = [w / 100 for w in mix["weights"]], mix["strategy"], mix["reset"]
    tested(books, strategy)
    money = Money(books, currency, rates)
    if money.unknown:
        raise Trouble(f"A mix has to be in one currency, and Yahoo doesn't say what {' and '.join(money.unknown)} is in.")
    if not money.converted and len({b.coin for b in books}) > 1:
        raise Trouble("A mix has to be in one currency, and Argus couldn't get the exchange rates. Connect to the internet and try again.")
    _, whole, _, _ = window(books, money, name)
    balances = [b.hold if strategy == "hold" else b.strategies[strategy] for b in books]
    series = [(b.tested, v) for b, v in zip(books * 2, [b.hold for b in books] + balances)]
    days, values = shared(series, whole[0], whole[-1], list(money.legs.values()))
    if len(days) < 2:
        raise Trouble(few(books))
    n, at = len(books), dict(zip(money.legs, values[2 * len(books):]))
    worth = [money.worth(b, v, at) for b, v in zip(books * 2, values[:2 * n])]
    used = [i for i, w in enumerate(weights) if w > 0]       # one with none of the money can't stop the rest
    if lost := [books[i] for i in used if not worth[n + i][0] > 0]:
        raise Trouble(f"{lost[0].r['ticker']} had already lost everything when these days start, so there's nothing to mix.")
    if lost := [b for b, w in zip(books, worth[:n]) if not w[0] > 0]:
        raise Trouble(f"Holding {lost[0].r['ticker']} had already lost everything when these days start, so there's nothing to mix.")
    back = resets(books, days) if reset else []
    parts, cost = split([books[i] for i in used], [weights[i] for i in used], np.array([worth[n + i] / worth[n + i][0] for i in used]), days, back)
    line = parts.sum(axis=0)
    today = np.zeros(n)
    if line[-1] > 0:        # nothing has no shares
        today[used] = parts[:, -1] / line[-1]

    notes = [n for n in (later(books, strategy, whole[0], days[0]), skipped(books, money, days)) if n]
    if not money.converted:
        notes.append(f"Couldn't get exchange rates, so the mix is in {books[0].coin}.")
    return {
        "from": iso(days[:1])[0], "to": iso(days[-1:])[0], "note": " ".join(notes) or None, "dates": iso(days),
        "currency": currency, "converted": money.converted,
        "tickers": [{"ticker": b.r["ticker"]} | figures(w / w[0], days) | {"drop": fall(b, money, b.tested, b.hold, days)} for b, w in zip(books, worth[:n])],
        **figures(line, days), "today": six(today), "resets": len(back), "cost": cost,
        "stood": None if strategy == "hold" else [stood(b, strategy) for b in books],
    }
