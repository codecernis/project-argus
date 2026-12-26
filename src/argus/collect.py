"""Filling the store: one download at a time, slowly, and carrying on after a stop."""
import fcntl
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import pandas as pd

from argus import basket, company, data, report, search, store

OLD = {"prices": timedelta(hours=12), "reply": timedelta(days=7)}       # collected again after this
PAUSE = 2                   # seconds between downloads
WAITS = (60, 300, 1800)     # seconds, each time Yahoo says to slow down
LOST = 3                    # downloads in a row that couldn't reach Yahoo, before giving up
SIZE = 200                  # tickers in the whole list


def clock() -> datetime:
    return datetime.now(timezone.utc)


def queue(tickers, what="prices") -> None:
    """Add tickers to what's waiting. Company figures follow prices by themselves."""
    if what not in OLD:
        raise ValueError(f"what must be one of {', '.join(OLD)}")
    store.queue([data.clean(ticker) for ticker in tickers], what, clock())


def usable(ticker: str) -> bool:
    try:
        return data.clean(ticker) == ticker
    except data.NoData:
        return False


def others(have: list[str], sleep) -> list[str]:
    """The biggest share not yet in the list from each exchange in turn, until it's full."""
    found, shares = dict.fromkeys(have), []
    for exchange in search.EXCHANGES:
        if shares:
            sleep(PAUSE)
        shares.append(iter([r["ticker"] for r in search.find("", exchange, "Shares") if usable(r["ticker"])]))
    while shares and len(found) < SIZE:
        for one in list(shares):
            ticker = next((ticker for ticker in one if ticker not in found), None)
            if ticker is None:
                shares.remove(one)
            elif len(found) < SIZE:
                found[ticker] = None
    return list(found)[len(have):]


def queue_all(sleep=time.sleep, say=print) -> None:
    """Queue the whole list: the basket, every ticker with a result, and everything queued before. The rest is worked out once."""
    have = list(dict.fromkeys([*basket.OPEN, *basket.RESERVED, *basket.CONTEXT, *(row["ticker"] for row, _ in report.results()),
                               *(job.ticker for job in store.jobs() if job.what == "prices")]))
    queue(have)
    if store.listed():
        return
    say("Choosing the rest of the list")
    try:
        search.quiet()
        rest = others(have, sleep)
    except Exception:
        rest = []
    if rest or len(have) >= SIZE:
        store.queue(rest, "prices", clock(), listed=True)
    else:
        say("Couldn't get the rest of the list from Yahoo, so Argus will try next time.")


def fresh(ticker: str, what: str, now: datetime) -> bool:
    fetch = store.latest(ticker, what)
    return fetch is not None and abs(now - fetch.at) < OLD[what]        # another program's can be a moment later than now


def worth_keeping(ticker: str, sent: pd.DataFrame, facts: dict, saved: tuple[pd.DataFrame, dict] | None, now: datetime) -> tuple[pd.DataFrame, dict]:
    """data.choose, but a ticker that's only too young is kept too, and a held one mustn't change currency."""
    if sent.empty:
        raise data.unknown(ticker)
    if saved and saved[1]["currency"] not in ("", facts["currency"]):
        raise data.NoData(f"Yahoo sent {ticker} in {facts['currency'] or 'no currency'}, not {saved[1]['currency']} as before, so it wasn't saved.")
    try:
        return data.choose(ticker, sent, facts, saved, now)
    except data.Young:
        if saved and testable(ticker, saved, now):
            raise
        return data.compared(ticker, sent, facts, saved, now)


def testable(ticker: str, saved: tuple[pd.DataFrame, dict], now: datetime) -> bool:
    try:
        data.build(ticker, *saved, now)
    except data.NoData:
        return False
    return True


def get_prices(ticker: str, download, now: datetime) -> None:
    data.keep(ticker, *download(ticker), now, worth_keeping)


def get_reply(ticker: str, figures, now: datetime) -> None:
    held = store.latest(ticker)
    if held is None:
        raise data.NoData(f"Argus needs prices for {ticker} before its company figures.")
    if held.kind not in company.KINDS or not company.keep(ticker, figures(ticker), now):
        raise data.NoData(f"Yahoo has no company figures for {ticker}.")


@contextmanager
def alone():
    """Whether this is the only collector. The lock goes when the program does, however it ends."""
    with store.plainly():
        path = store.place().with_name("collect.lock")
        path.parent.mkdir(parents=True, exist_ok=True)
        file = path.open("w")
    with file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            free = True
        except BlockingIOError:
            free = False
        yield free


def outcome(job: store.Job, download, figures, now: datetime) -> tuple[str, str | None]:
    """Do one job, and give its new state and why it failed. Trouble with the network or the store isn't the ticker's fault, so it raises."""
    try:
        if job.what == "prices":
            get_prices(job.ticker, download, now)
        else:
            get_reply(job.ticker, figures, now)
    except (data.Offline, store.Damaged, store.Copy):
        raise
    except store.Late as error:         # fine if another program just saved it, but not if a wrong clock did
        return ("done", None) if fresh(job.ticker, job.what, now) else ("failed", str(error))
    except data.NoData as error:
        if isinstance(error.__cause__, store.Damaged):
            raise error.__cause__
        return "failed", str(error)
    except Exception as error:
        return "failed", " ".join(f"Argus hit a fault collecting {job.ticker}. {type(error).__name__}: {error}".split())
    return "done", None


def run(download, figures, now: datetime | None = None, sleep=time.sleep, say=print) -> dict:
    """Do what's waiting, unless another collector is. Gives how many are done, failed and still waiting."""
    with alone() as free:
        if free:
            counts = work(download, figures, now, sleep, say)
        else:
            say("Argus is already collecting, and will get to these too.")
            counts = {"done": 0, "failed": 0}
    return counts | {"waiting": len(store.jobs("waiting"))}


def work(download, figures, now, sleep, say) -> dict:
    counts, tried, waits, lost, pause = {"done": 0, "failed": 0}, set(), iter(WAITS), 0, 0
    # Asked again each time, so what's queued meanwhile is done too. Each is tried once.
    while job := next((job for job in store.jobs("waiting") if (job.ticker, job.what) not in tried), None):
        ticker, what = job.ticker, job.what
        state, said = "done", None
        if not fresh(ticker, what, now or clock()):
            if pause:
                sleep(pause)
            pause, at = PAUSE, now or clock()
            say(f"Getting {'prices' if what == 'prices' else 'company figures'} for {ticker}")
            try:
                state, said = outcome(job, download, figures, at)
                lost = 0
            except data.Busy:
                wait, lost = next(waits, None), 0
                if wait is None:
                    say("Yahoo keeps asking Argus to slow down, so the rest will wait until next time.")
                    break
                say(f"Yahoo asked Argus to slow down, so it's waiting {wait // 60} minute{'s' * (wait > 60)}.")
                sleep(wait)
                pause = 0
                continue
            except data.Offline:
                state, lost = "waiting", lost + 1
        tried.add((ticker, what))
        held = store.latest(ticker) if what == "prices" and state != "waiting" else None
        if held and held.kind in company.KINDS and not fresh(ticker, "reply", now or clock()):
            queue([ticker], "reply")        # before the prices are ticked off, or a stop in between would lose it
        if state != "waiting":
            store.finish(ticker, what, state, said, now or clock())
            counts[state] += 1
        if said:
            say(said)
        if lost == LOST:
            say("Couldn't reach Yahoo, so the rest will wait until next time. Is the network on?")
            break
    return counts
