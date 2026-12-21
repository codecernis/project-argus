"""argus refresh, run, check and new."""
import argparse
import os
import re
import signal
import sys
from pathlib import Path

from argus import lookahead, prices, results
from argus.assets import ASSETS
from argus.strategy import FOLDER, find

STARTER = '''from argus.strategy import Strategy


class {cls}(Strategy):
    id = "{id}"
    number = "{number}"
    name = {name!r}
    kind = "Trend"
    description = "Say what it does and why anyone thinks it works."
    settings = [50, 100, 200]      # the choices; Argus picks one from the past two years

    def position(self, prices, setting):
        """0 is all cash, 1 is all in. Row N may only use rows up to N."""
        return (prices.Close > prices.Close.rolling(setting).mean()).astype(float)

    def holding(self, setting):
        return f"Holding: the price is above its {{setting}}-day average."

    def cash(self, setting):
        return f"In cash: the price is not above its {{setting}}-day average."
'''


def say(text: str) -> None:
    print(text, flush=True)


def refresh(args, folder, download, workers) -> int:
    report = prices.refresh(download, accept=args.accept)
    offline = set(report.problems.values()) == {prices.OFFLINE}
    if offline:
        say(f"Nothing new: {prices.OFFLINE}")
    for ticker, problem in ({} if offline else report.problems).items():
        say(f"{ticker}: kept the last good copy. {problem}")
    for ticker, what in report.corrected.items():
        say(f"{ticker}: {what}. Accepted.")
    saved = prices.latest()
    if saved is None:
        say("No prices could be saved.")
        return 1
    say(f"{'New prices saved' if report.changed else 'No new prices'}. {len(saved.through)} assets, up to {' or '.join(sorted(set(saved.through.values())))}.")
    return 1 if len(report.problems) == len(ASSETS) else 0


def run(args, folder, download, workers) -> int:
    report = results.run(args.strategy, args.asset, folder, workers, say)
    for name, problem in report.broken.items():
        say(f"Skipped {name}: {problem}")
    for ticker, failed in report.failed.items():
        for name, problem in failed.items():
            say(f"{name} failed on {ticker}: {problem}")
    return 0


def check(args, folder, download, workers) -> int:
    saved = prices.latest()
    if saved is None:
        raise results.CannotRun("There are no prices yet. Run argus refresh first.")
    strategies, broken = find(folder)
    for name, problem in broken.items():
        say(f"FAIL {name}: {problem}")
    bad = len(broken)
    for ticker in ("SPY", "SLV", "BTC-USD"):
        if ticker not in saved.through:
            say(f"FAIL {ticker} has no prices, so nothing was checked on it")
            bad += 1
            continue
        df = prices.adjust(saved.load(ticker))
        if lookahead.leak(df, lookahead.Planted(), ASSETS[ticker]) is None:
            say(f"FAIL the check itself missed a planted leak on {ticker}")
            bad += 1
        for s in strategies:
            try:
                found = lookahead.leak(df, s, ASSETS[ticker])
            except Exception as error:
                found = f"it crashed. {type(error).__name__}: {error}"
                say(f"FAIL {s.id} on {ticker}: {found}")
            else:
                say(f"FAIL {s.id} on {ticker} sees the future: {found}" if found else f"ok   {s.id} on {ticker}")
            bad += bool(found)
    say("All checks passed, and the planted leak was caught." if not bad else f"{bad} failed.")
    return 1 if bad else 0


def new(args, folder, download, workers) -> int:
    slug = re.sub(r"[^a-z0-9]+", "_", args.name.lower()).strip("_")
    if not re.match(r"[a-z]", slug):
        raise results.CannotRun("The name needs to start with a letter.")
    path = folder / f"{slug}.py"
    if path.exists():
        raise results.CannotRun(f"{path.name} already exists.")
    numbers = [int(s.number) for s in find(folder)[0] if s.number.isdigit()]
    cls = "".join(word.capitalize() for word in slug.split("_"))
    path.write_text(STARTER.format(cls=cls, id=slug, number=f"{max(numbers, default=0) + 1:03d}", name=args.name), encoding="utf-8")
    say(f"Wrote {path}. Edit it, then: argus check, argus run --strategy {slug}")
    return 0


def main(argv=None, folder: Path = FOLDER, download=prices.yahoo, workers=None) -> int:
    parser = argparse.ArgumentParser(prog="argus", description="A local pokedex of trading strategies.")
    commands = parser.add_subparsers(required=True, metavar="command")
    p = commands.add_parser("refresh", help="download, check and save prices")
    p.add_argument("--accept", action="append", default=[], metavar="ASSET", choices=list(ASSETS), help="take changed old prices for this asset")
    p.set_defaults(go=refresh)
    p = commands.add_parser("run", help="test strategies and save results")
    p.add_argument("--strategy", metavar="ID")
    p.add_argument("--asset", metavar="ID")
    p.set_defaults(go=run)
    commands.add_parser("check", help="prove no strategy can see the future").set_defaults(go=check)
    p = commands.add_parser("new", help="write a starter strategy file")
    p.add_argument("name")
    p.set_defaults(go=new)
    args = parser.parse_args(argv)
    try:
        return args.go(args, folder, download, workers)
    except results.CannotRun as error:
        print(error, file=sys.stderr)
        return 1


def entry() -> int:
    """The `argus` command. Stopping it stops its workers too; result files are swapped in whole, so none is left half written."""
    if not sys.stdin.isatty():
        os.setpgrp()
        signal.signal(signal.SIGTERM, lambda *_: os.killpg(0, signal.SIGKILL))
    return main()
