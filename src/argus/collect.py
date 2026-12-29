"""Filling the store: one download at a time, slowly, and carrying on after a stop."""
import fcntl
import math
import os
import re
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from argus import basket, company, data, report, search, store
from argus.files import home

OLD = {"prices": timedelta(hours=12), "reply": timedelta(days=7)}       # collected again after this
PAUSE = 2                   # seconds between downloads
WAITS = (60, 300, 1800)     # seconds, each time Yahoo says to slow down
STUCK = timedelta(days=1)   # one that stopped a collector is behind the others for this long
EXTRA = 1                   # hours past a run's limit in which what's asked for by name is still done
UNREACHED = "Argus couldn't reach Yahoo."
LOST = 3                    # downloads in a row that couldn't reach Yahoo, before giving up
SIZE = 200                  # tickers in the whole list
LOG = 1_000_000             # bytes, before a new log is begun
START = "from argus import collect; collect.main()"
FEW = "few"                 # in the lock of a collector that only does some of what's waiting
TOLD = "ARGUS_TOLD"         # says which open file a collector writes why it stopped to


def clock() -> datetime:
    return datetime.now(timezone.utc)


def queue(tickers, what="prices") -> None:
    """Put tickers someone named on what's waiting, to take turns with the daily list. Company figures follow prices by themselves."""
    if what not in OLD:
        raise ValueError(f"what must be one of {', '.join(OLD)}")
    store.queue([data.clean(ticker) for ticker in tickers], what, clock(), named=True)


def usable(ticker: str) -> bool:
    try:
        return data.clean(ticker) == ticker
    except data.NoData:
        return False


def others(have: list[str], sleep) -> list[str]:
    """The biggest share not yet in the list from each exchange in turn, until it's full. Not full, and with an exchange that gave nothing, raises."""
    found, shares, empty = dict.fromkeys(have), [], []
    for exchange in search.EXCHANGES:
        if shares:
            sleep(PAUSE)
        some = [r["ticker"] for r in search.find("", exchange, "Shares") if usable(r["ticker"])]
        shares.append(iter(some))
        if not some:
            empty.append(exchange)
    while shares and len(found) < SIZE:
        for one in list(shares):
            ticker = next((ticker for ticker in one if ticker not in found), None)
            if ticker is None:
                shares.remove(one)
            elif len(found) < SIZE:
                found[ticker] = None
    if empty and len(found) < SIZE:
        raise LookupError(f"nothing from {', '.join(empty)}")
    return list(found)[len(have):]


def queue_all(sleep=time.sleep, say=print, now: datetime | None = None) -> None:
    """Queue the whole list: the basket, every ticker with a result or held, and everything queued before. The rest is worked out once."""
    jobs, held = [job for job in store.jobs() if job.what == "prices"], {ticker for ticker, _ in store.fetched()}
    have = list(dict.fromkeys([*basket.OPEN, *basket.RESERVED, *basket.CONTEXT, *(row["ticker"] for row, _ in report.results()), *sorted(held), *(job.ticker for job in jobs)]))
    # Asked again weekly, not never: to yfinance, some of Yahoo's own errors look like a ticker it doesn't know.
    unknown = {job.ticker for job in jobs if job.state == "failed" and job.said == str(data.unknown(job.ticker))
               and abs((now or clock()) - job.tried) < timedelta(days=7)} - held - {*basket.OPEN, *basket.RESERVED, *basket.CONTEXT}
    store.queue([ticker for ticker in have if ticker not in unknown], "prices", clock())
    if store.listed():
        return
    say("Choosing the rest of the list")
    try:
        search.quiet()
        rest = others(have, sleep) if len(have) < SIZE else []
    except Exception as error:
        say(f"Couldn't get the rest of the list from Yahoo, so Argus will try next time ({error}).")
    else:
        store.queue(rest, "prices", clock(), listed=True)


def fresh(ticker: str, what: str, now: datetime) -> bool:
    fetch = store.latest(ticker, what)
    if fetch is None or what == "reply" and store.form(fetch.id) == "facts":        # from before the store, with less in it than Yahoo gives
        return False
    return abs(now - fetch.at) < OLD[what]        # another program's can be a moment later than now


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
        raise company.none(ticker)


def locked(file, how: int) -> bool:
    try:
        fcntl.flock(file, how | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


@contextmanager
def alone(few=False):
    """Whether this is the only collector. The lock goes when the program does, however it ends. With few, others can see that it won't do everything."""
    with store.plainly():
        path = store.place().with_name("collect.lock")
        path.parent.mkdir(parents=True, exist_ok=True)
        file = path.open("a")
    with file:
        free = locked(file, fcntl.LOCK_EX)
        for _ in range(5):              # `collecting` holds it for a moment, which isn't a collector
            if not free:
                time.sleep(0.1)
                free = locked(file, fcntl.LOCK_EX)
        if free:
            with store.plainly():
                file.truncate(0)        # only by who holds it, as the others read it
                file.write(FEW * few)
                file.flush()
        yield free


def only_a_few() -> bool:
    """Whether the collector at work was only asked for some."""
    with store.plainly():
        return store.place().with_name("collect.lock").read_text() == FEW


def collecting() -> bool:
    """Whether a collector is at work, in any program."""
    with store.plainly():
        try:
            file = store.place().with_name("collect.lock").open()
        except FileNotFoundError:
            return False
    with file:
        return not locked(file, fcntl.LOCK_SH)


def slow() -> int:
    """How many more minutes Yahoo's last word to slow down lasts."""
    until = store.noted("slow_until")
    with store.sense():
        left = (datetime.fromisoformat(until) - clock()).total_seconds() if until else 0
    return max(0, math.ceil(min(left, WAITS[-1]) / 60))          # the clock may have been set back since


def outcome(job: store.Job, download, figures, now: datetime) -> tuple[str, str | None]:
    """Do one job, and give its new state and why it failed. Trouble with the network or the store isn't the ticker's fault, so it raises."""
    try:
        if job.what == "prices":
            get_prices(job.ticker, download, now)
        else:
            get_reply(job.ticker, figures, now)
    except data.Garbled as error:
        return "failed", f"Yahoo's answer for {job.ticker} couldn't be used. {error}"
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


def lacking(ticker: str, now: datetime) -> bool:
    """Whether Yahoo said within the week that it has no company figures."""
    return any(job.ticker == ticker and job.what == "reply" and job.said == str(company.none(ticker)) and abs(now - job.tried) < OLD["reply"]
               for job in store.jobs("failed"))


class Collector:
    """One run. Its waits and pauses carry on if it lets go of the lock and takes it again. With a limit, in hours, it starts nothing after that but what was asked for by name, as whoever asked was told this run would get to it. That has an end too. With only, it does those tickers and leaves the rest waiting."""
    def __init__(self, download, figures, now, sleep, say, limit: int | None = None, only: set[str] | None = None):
        self.limit, self.since, self.late, self.sent = limit, time.monotonic(), False, 0         # the last is how many weren't already up to date
        self.download, self.figures, self.now, self.sleep, self.say = download, figures, now, sleep, say
        self.counts, self.tried, self.waits = {"done": 0, "failed": 0}, set(), iter(WAITS)
        self.lost, self.pause, self.stopped, self.reached, self.only = 0, 0, False, False, only
        self.began, self.crashed = clock(), False          # whether the last run ended partway through a ticker

    def clock(self) -> datetime:
        return self.now or clock()

    def stuck(self, job: store.Job) -> float:
        """When it stopped a collector, if it's to wait behind the others for that, or 0. Right after a crash all such do, or two of them could take every run between them."""
        return job.begun.timestamp() if job.begun and (self.crashed or abs(self.began - job.begun) < STUCK) else 0

    def waiting(self) -> list[store.Job]:
        """What's waiting that's this run's to do."""
        return [job for job in store.jobs("waiting") if self.only is None or job.ticker in self.only]

    def next(self) -> store.Job | None:
        """Looked up each time, so what's queued meanwhile is done too. A job is tried once each time it's asked for."""
        left = [] if self.stopped else [job for job in self.waiting() if (job.ticker, job.what, job.asked) not in self.tried]
        prices = {job.ticker for job in left if job.what == "prices"}
        if self.limit and (over := (time.monotonic() - self.since) / 60 / 60 - self.limit) > 0:
            kept = [job for job in left if job.named and over < EXTRA]
            if len(kept) < len(left) and not self.late:
                self.late = True        # and not stopped, or what's asked for from here until the lock is let go would be lost
                self.say(f"Argus has been collecting for {self.limit} hours, so the rest will wait until next time.")
            left = kept
        turn = store.noted("turn")
        ready = [job for job in left if job.what == "prices" or job.ticker not in prices]      # company figures use the prices held when they come
        # Those that stopped a collector go last, the longest ago first, as one may only have been cut off. If any were lost, one that was reached last time tells a lost network from a few tickers that never answer. Then by name and not, in turn.
        return min(ready, key=lambda job: (self.stuck(job), self.lost > 0 and job.said is not None, turn == ("named" if job.named else "daily")), default=None)

    def stop(self, why: str) -> None:
        self.stopped = True
        self.say(f"{why}, so the rest will wait until next time.")

    def do(self, job: store.Job) -> None:
        ticker, what = job.ticker, job.what
        state, said = "done", None
        if not store.begin_job(ticker, what, clock(), job.named):       # first, so whatever it does to the collector, it isn't first again
            return
        if not fresh(ticker, what, self.clock()):
            if left := 0 if self.reached else slow():
                self.say(f"Yahoo asked Argus to slow down earlier, so it's waiting {left} minute{'s' * (left > 1)} first.")
            if pause := max(self.pause, left * 60):
                store.begin_job(ticker, what, None)         # it can be cancelled in the pause
                self.sleep(pause)
                if not store.begin_job(ticker, what, clock(), job.named):
                    return
            self.pause, self.reached = PAUSE, True
            self.say(f"Getting {'prices' if what == 'prices' else 'company figures'} for {ticker}")
            try:
                state, said = outcome(job, self.download, self.figures, self.clock())
                said = company.plain(said)          # half an emoji can't be saved
                self.lost = 0
                self.sent += state == "done"
                if store.noted("slow_until"):
                    store.note("slow_until", None)
            except data.Busy:
                self.lost, wait = 0, next(self.waits, None)
                store.note("slow_until", (clock() + timedelta(seconds=wait or WAITS[-1])).isoformat())
                if wait:
                    self.say(f"Yahoo asked Argus to slow down, so it's waiting {wait // 60} minute{'s' * (wait > 60)}.")
                    store.begin_job(ticker, what, None)
                    self.sleep(wait)
                    self.pause = 0
                    return
                state = "waiting"
                self.stop("Yahoo keeps asking Argus to slow down")
            except data.Offline:
                state, said, self.lost = "waiting", UNREACHED, self.lost + 1
        self.tried.add((ticker, what, job.asked))
        held = store.latest(ticker) if what == "prices" and state != "waiting" else None
        if held and held.kind in company.KINDS and not fresh(ticker, "reply", self.clock()) and not lacking(ticker, self.clock()):
            store.queue([ticker], "reply", clock(), named=job.named, daily=job.daily)     # before the prices are ticked off, or a stop in between would lose it
        store.finish(ticker, what, state, said, self.clock())
        if state != "waiting":
            self.counts[state] += 1
        if state == "failed":
            self.say(said)
        if self.lost == LOST:
            self.stop("Argus couldn't reach Yahoo over the network")


def work(one: Collector) -> bool:
    """Do what's waiting. False if another collector is already doing it."""
    told = False
    while one.next():       # again once the lock is let go, as something queued just before that was told this run would get to it
        with alone(one.only is not None) as free:
            one.crashed |= free and store.noted("doing") is not None         # only now, as before this it may be another's that's still going
            while free and (job := one.next()):
                try:
                    one.do(job)
                except KeyboardInterrupt:       # by hand, so the ticker did nothing wrong
                    store.begin_job(job.ticker, job.what, None)
                    raise
        if not free and only_a_few():
            if not told:
                told = True
                one.say("Argus is already collecting a few tickers, so this waits for that.")
            one.sleep(PAUSE)
        elif not free:
            one.say("Argus is already collecting, and will get to these too.")
            return False
    return True


def run(download, figures, now: datetime | None = None, sleep=time.sleep, say=print, only: set[str] | None = None) -> dict:
    """Do what's waiting, or only some of it, unless another collector is. Gives how many of those are done, failed and still waiting."""
    one = Collector(download, figures, now, sleep, say, only=only)
    free, left = work(one), one.waiting()
    if free and not one.stopped and any(job.said == UNREACHED for job in left):
        say("Argus couldn't reach Yahoo, so what's waiting will be tried next time.")
    return one.counts | {"waiting": len(left)}


def unnamed(text: str) -> str:
    """Without the tickers kept for judging, as an agent could read the log."""
    from argus import door          # it needs this module first
    return re.sub(r"[A-Z0-9^](?:[A-Z0-9^.=-]*[A-Z0-9^=])?(?![a-z])", lambda word: "a ticker kept for judging" if door.reserved(word[0]) else word[0], text)


def dated(say):
    """For a log: each line starts with when it was said. Nothing about saying it can stop a run."""
    def line(text: str) -> None:
        try:
            say(f"{clock().astimezone():%Y-%m-%d %H:%M} {unnamed(company.plain(text))}")
        except OSError:         # a full disk, which the store says better
            pass
    return line


def trim(log: Path) -> None:
    """Begin a new log if this one is long, keeping one old one."""
    try:
        if log.stat().st_size > LOG:
            log.replace(log.with_suffix(".old.log"))
    except FileNotFoundError:       # none yet, or another agent has just moved it
        pass


def main() -> None:
    """What `start` runs. Its words go to the log, and why it stopped, if it had to, also goes to whoever started it."""
    say = dated(lambda text: print(text, flush=True))
    try:
        run(data.yahoo, company.yahoo, say=say)
        return
    except (store.Damaged, store.Copy) as error:
        why = str(error)
        say(why)
    except Exception as error:         # only its type, since its text may come from outside
        why = f"The collector hit a fault ({type(error).__name__}) and stopped."
        say(traceback.format_exc())
    if TOLD in os.environ:
        try:
            os.write(int(os.environ[TOLD]), why.encode())
        except OSError:         # whoever started it has gone
            pass
    sys.exit(1)


@dataclass(frozen=True)
class Started:
    """A collector in a program of its own."""
    process: subprocess.Popen
    words: int          # what it writes its last ones to

    def running(self) -> bool:
        return self.process.poll() is None

    def trouble(self) -> str | None:
        """Why it stopped, in Argus's own words, or None if it's running or ended well."""
        if not self.process.poll():
            return None
        return os.read(self.words, 10_000).decode() or "The collector was stopped partway."


def start() -> Started:
    """Collect what's waiting in a program of its own, which outlives this one and holds nothing of its open. If one is already collecting, it leaves it to that."""
    log = home() / "collect.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    trim(log)
    words, end = os.pipe()
    try:
        with log.open("a") as out:      # -P, or a file such as json.py in whatever folder this was run from would be used
            return Started(subprocess.Popen([sys.executable, "-P", "-X", "utf8", "-c", START], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                            start_new_session=True, pass_fds=[end], env={**os.environ, TOLD: str(end)}), words)
    except OSError:
        os.close(words)
        raise
    finally:
        os.close(end)
