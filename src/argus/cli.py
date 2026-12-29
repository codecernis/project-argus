"""argus run, list, remove, check, data and new."""
import argparse
import keyword
import os
import re
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path

from argus import attempt, collect, company, compare, daily, data, door, lookahead, move, report, search, store, watch
from argus.files import command, home, truth
from argus.strategy import FOLDER, find

STARTER = '''from argus.strategy import Slider, Strategy


class {cls}(Strategy):
    name = {name!r}
    description = "Say what it does and why anyone thinks it works."
    settings = [50, 100, 200]      # the choices; Argus picks one each quarter from the past two years
    sliders = [Slider("Days in the average", 10, 300, 5, (50, 50, 100, 200))]      # lowest, highest, step, and where it starts for weeks, months, years and longer

    def position(self, prices, setting):
        """0 is all cash, 1 is all in. Row N may only use rows up to N."""
        return (prices.Close > prices.Close.rolling(setting).mean()).astype(float)

    def label(self, setting):
        return f"{{setting}} days"

    def holding(self, setting):
        return f"Holding: the price is above its {{setting}}-day average."

    def cash(self, setting):
        return f"In cash: the price is not above its {{setting}}-day average."
'''


def out(text: str) -> None:
    print(text, flush=True)


def table(r: dict) -> list[str]:
    row = "{:<24}{:>8}{:>10}{:>12}{:>8}  {}".format
    lines = [f"{r['ticker']}, {r['name']}: tested {r['from']} to {r['through']}", *r["notes"], row("", "score", "a year", "worst drop", "luck", "")]
    for name, m, luck, word in [("Just holding", r["hold"]["measures"], None, "")] + [
            (s["name"], s["measures"], s["luck"], s["verdict"]) for s in sorted(r["strategies"], key=lambda s: -s["measures"]["risk"])]:
        lines.append(row(name, f"{m['risk']:.2f}", f"{m['annual']:.1%}", f"{m['drop']:.0%}", "-" if luck is None else f"{luck:.0%}", word).rstrip())
    return lines + [f"{name}: {problem}" for name, problem in r["failed"].items()]


def run(args, folder, download, now, say) -> int:
    bad = 0
    for ticker in args.ticker:
        try:
            for line in table(report.run(ticker, folder, download, now, say, args.figures)):
                say(line)
        except data.NoData as error:
            say(str(error))
            bad = 1
        except Exception as error:
            say(" ".join(f"Argus hit a fault testing {ticker}. {type(error).__name__}: {error}".split()))
            bad = 1
    return bad


def show(args, folder, download, now, say) -> int:
    found = report.index()
    if not found["tickers"]:
        say("Nothing tested yet. Try: argus run SPY")
        return 0
    for t in found["tickers"]:
        say(f"{t['ticker']:<12}{t['name'][:36]:<38}to {t['through']}  {t['beats']} clearly better")
    n = found["tally"]
    say(f"{n['tested']} results. {n['lucky']} beat {report.SURE:.0%} of random timings. Luck alone would give about {n['expected']:.0f}.")
    return 0


def remove(args, folder, download, now, say) -> int:
    try:
        kept = report.remove(args.ticker)
    except data.NoData as error:
        say(str(error))
        return 1
    if kept is None:
        say(f"{args.ticker.upper()} hasn't been tested.")
        return 1
    but = f", but kept old files that aren't in Argus's data: {' and '.join(', '.join(kept).rsplit(', ', 1))}" if kept else ""
    say(f"Removed {args.ticker.upper()}{but}.")
    return 0


def watches(args, folder, download, now, say) -> int:
    try:
        say(watch.run(args.what, args.json, now))
    except watch.Refused as error:
        say(str(error))
        return 1
    return 0


def follow() -> None:
    """Runs in each worker: when the main process is gone, however it went, stop too."""
    parent = os.getppid()

    def watch():
        while os.getppid() == parent:
            time.sleep(0.5)
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


def check_one(ticker: str, folder: Path, name: str | None) -> str | None:
    """What's wrong with one strategy on one ticker. No name means the planted cheat, which has to be caught."""
    p = data.get(ticker, data.saved_only)
    df = data.adjust(p.frame)
    if name is None:
        return None if lookahead.leak(df, lookahead.Planted(), p.market) else f"FAIL the check missed a planted cheat on {ticker}"
    s = next(s for s in find(folder)[0] if s.id == name)
    try:
        found = lookahead.leak(df, s, p.market)
        return f"FAIL {s.name} on {ticker} sees the future: {found}" if found else None
    except ValueError as error:
        return f"skip {s.name} on {ticker}: {error}"
    except (Exception, SystemExit) as error:
        return f"FAIL {s.name} on {ticker} crashed. {type(error).__name__}: {error}"


def check(args, folder, download, now, say) -> int:
    tickers = [t["ticker"] for t in report.index()["tickers"]]
    wanted = [data.clean(t) for t in args.ticker] or tickers[:3]
    if not wanted or set(wanted) - set(tickers):
        say("Test a ticker first, then check it. Try: argus run SPY")
        return 1
    strategies, broken = find(folder)
    said = [f"FAIL {name}: {problem}" for name, problem in broken.items()]
    jobs = [(t, folder, name) for t in wanted for name in [None, *(s.id for s in strategies)]]
    with ProcessPoolExecutor(min(4, len(jobs)), initializer=follow) as pool:
        said += [line for line in pool.map(check_one, *zip(*jobs)) if line]
    for line in said:
        say(line)
    bad = sum(line.startswith("FAIL") for line in said)
    skipped = sorted({line.split(": ")[0].removeprefix("skip ") for line in said if line.startswith("skip")})
    missed = f" Not checked: {', '.join(skipped)}." if skipped else ""
    say(f"{bad} failed.{missed}" if bad else
        f"No peeking found in the last two years on {', '.join(wanted)}, and the planted cheat was caught.{missed}")
    return 1 if bad else 0


def new(args, folder, download, now, say) -> int:
    slug = re.sub(r"[^a-z0-9]+", "_", args.name.lower()).strip("_")
    if not re.match(r"[a-z]", slug):
        say("The name needs to start with a letter.")
        return 1
    cls = "".join(w.capitalize() for w in slug.split("_"))
    path = folder / f"{slug}.py"
    if path.exists():
        say(f"{path.name} already exists.")
        return 1
    path.write_text(STARTER.format(cls=cls + "_" * keyword.iskeyword(cls), name=args.name), encoding="utf-8")
    say(f"Wrote {path}. Edit it, test a ticker, then run argus check.")
    return 0


def look(args, folder, download, now, say) -> int:
    search.quiet()
    got = search.answer({"words": " ".join(args.words), "exchange": args.exchange, "kind": args.type})
    for r in got["found"]:
        say(f"{r['ticker']:<14}{r['name'][:44]:<46}{r['kind']:<13}{r['exchange']}")
    if not got["found"]:
        say(got["trouble"] or "Nothing found.")
    return 0 if got["found"] else 1


def serve(args, folder, download, now, say) -> int:
    search.serve(sys.stdin, say)
    return 0


def tries(args, folder, download, now, say) -> int:
    attempt.serve(sys.stdin, say, folder)
    return 0


def compares(args, folder, download, now, say) -> int:
    compare.serve(sys.stdin, say)
    return 0


LONG = 30_000_000        # bytes, which take about 2 seconds to check


def forewarn(path: Path, say) -> None:
    """Of a check long enough to look stuck."""
    if path.is_file() and path.stat().st_size > LONG:
        say("Checking every price, which takes a few seconds.")


def backs_up(args, folder, download, now, say) -> int:
    now = now or datetime.now(timezone.utc)
    try:
        forewarn(Path(args.restore) if args.restore else truth(), say)
        if args.restore is None:
            say(f"Backed up to {store.backup(now.astimezone().date())}.")
        else:
            old = store.restore(Path(args.restore), now, say)
            say(f"Put back {args.restore}.{f' What was there before is now {old}.' if old else ''}")
    except (store.Damaged, store.Copy) as error:
        say(str(error))
        return 1
    return 0


def each_day(args, folder, download, now, say) -> int:
    return daily.run(download, args.figures, now, time.sleep, say)


def holds(args, folder, download, now, say) -> int:
    """What's held, or one of the things to do with it."""
    if args.at is not None and args.daily != "on":
        say("--at only goes with --daily on.")
        return 1
    try:
        if args.copy is not None:
            forewarn(truth(), say)
            store.copy(Path(args.copy), now or datetime.now(timezone.utc))
            say(f"Copied to {args.copy}. It can be read, but nothing can be saved to it.")
            return 0
        if args.daily:
            say(daily.on(daily.START if args.at is None else args.at) if args.daily == "on" else daily.off())
            return 0
        if args.check_move:
            return moved(say)
        if args.collect is not None:
            return collects(args, download, now, say)
        return summary(say)
    except (data.NoData, store.Damaged, store.Copy, daily.Refused) as error:
        say(str(error))
        return 1


def moved(say) -> int:
    wrong = move.check(home())
    for line in wrong or ["Everything matches."]:
        say(line)
    return 1 if wrong else 0


def collects(args, download, now, say) -> int:
    only = {data.clean(ticker) for ticker in args.collect} or None
    if only:
        collect.queue(only)
    else:
        collect.queue_all(time.sleep, say, now)
    got = collect.run(download, args.figures, now, time.sleep, say, only)
    say(f"{got['done']} done, {got['failed']} failed, {got['waiting']} waiting.")
    return 1 if got["failed"] or got["waiting"] else 0


def summary(say) -> int:
    if why := store.refused():          # first, as the damage can stop the rest being read
        say(why)
    held, jobs = store.fetched(), store.jobs()
    failed, waiting = ([job for job in jobs if job.state == state] for state in ("failed", "waiting"))
    if held:
        say(f"Prices for {len(held)} {'ticker' if len(held) == 1 else 'tickers'}, in {truth().stat().st_size / 1e6:.1f} MB.")
        (oldest, first), (newest, last) = held[0], held[-1]
        say(f"Newest download: {newest}, {data.day(last)}. Oldest: {oldest}, {data.day(first)}.")
    else:
        say(f"Nothing collected yet. Try: {command('data', '--collect')}")
    if waiting:
        say(f"{len(waiting)} waiting.")
    if failed:
        say(f"{len(failed)} failed:")
    for job in failed:
        say(f"  {job.said}")
    if marks := store.ask(store.COPIED):
        say(f"This is a copy from {data.day(datetime.fromisoformat(marks[0][0]))}, so nothing can be saved to it.")
    elif held:
        saved = store.backups(truth())
        if saved:
            say(f"Last backup: {data.day(date.fromisoformat(saved[-1].stem[-10:]))}.")
        elif not why:
            say(f"No backup yet. To make one: {command('backup')}")
    if status := daily.status():
        say(status)
    return 0


def agent(args, folder, download, now, say) -> int:
    answer = door.answer(args.words, sys.stdin)
    say(door.written(answer))
    return 1 if answer["trouble"] else 0


def main(argv=None, folder: Path = FOLDER, download=data.yahoo, now=None, say=out, figures=company.nothing) -> int:
    parser = argparse.ArgumentParser(prog="argus", description="Tests simple trading rules on any ticker, without letting them see the future.")
    commands = parser.add_subparsers(required=True, metavar="command")
    p = commands.add_parser("run", help="test every strategy on a ticker")
    p.add_argument("ticker", nargs="+")
    p.set_defaults(go=run)
    commands.add_parser("list", help="what's been tested").set_defaults(go=show)
    p = commands.add_parser("remove", help="forget a ticker")
    p.add_argument("ticker")
    p.set_defaults(go=remove)
    p = commands.add_parser("check", help="check that no strategy sees the future")
    p.add_argument("ticker", nargs="*")
    p.set_defaults(go=check)
    p = commands.add_parser("search", help="find a ticker by name, exchange or type")
    p.add_argument("words", nargs="*")
    p.add_argument("--exchange", choices=[search.ANY, *search.EXCHANGES], default=search.ANY, metavar="NAME", help="such as NYSE, or \"Bursa Malaysia\"")
    p.add_argument("--type", choices=[search.EVERYTHING, *search.KINDS], default=search.EVERYTHING, metavar="TYPE", help=", ".join(search.KINDS))
    p.set_defaults(go=look)
    commands.add_parser("serve", help="answer the app's searches").set_defaults(go=serve)
    commands.add_parser("try", help="answer the app's sliders").set_defaults(go=tries)
    commands.add_parser("compare", help="answer the app's comparisons").set_defaults(go=compares)
    p = commands.add_parser("watch", help="keep, rename or delete a watchlist")
    p.add_argument("what", choices=["save", "rename", "delete", "check"])
    p.add_argument("json")
    p.set_defaults(go=watches)
    p = commands.add_parser("data", help="what's been collected, collecting more, copies and the daily run")
    either = p.add_mutually_exclusive_group()
    either.add_argument("--collect", nargs="*", metavar="TICKER", help="download these, or with none the whole list, slowly")
    either.add_argument("--check-move", action="store_true", help="compare the files from before with what was moved out of them")
    either.add_argument("--copy", metavar="FILE", help="make a copy that can only be read")
    either.add_argument("--daily", choices=["on", "off"], help="switch the daily run on or off")
    p.add_argument("--at", metavar="HH:MM", help=f"when the daily run starts, {daily.START} unless you say")
    p.set_defaults(go=holds)
    p = commands.add_parser("backup", help="back up the data, or put a backup back")
    p.add_argument("--restore", metavar="FILE", help="the backup to put back")
    p.set_defaults(go=backs_up)
    commands.add_parser("daily").set_defaults(go=each_day)         # macOS runs it, so it's left out of the help
    p = commands.add_parser("agent", help="answer an AI agent, in JSON. Start with argus agent --list", prefix_chars="\0", add_help=False)      # no options, so every mistake is answered in JSON
    p.add_argument("words", nargs="*")
    p.set_defaults(go=agent)
    p = commands.add_parser("new", help="write a starter strategy file")
    p.add_argument("name")
    p.set_defaults(go=new)
    args = parser.parse_args(argv)
    args.figures = figures
    try:
        return args.go(args, folder, download, now, say)
    except KeyboardInterrupt:
        say("Stopped.")
        return 130
    except Exception as error:
        say(" ".join(f"Argus hit a fault. {type(error).__name__}: {error}".split()))
        return 1


def entry() -> int:
    return main(figures=company.yahoo)
