"""What Argus does once a day, and having macOS run it. A missed one is run when the Mac wakes."""
import os
import plistlib
import re
import subprocess
import sys
import sysconfig
import time
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path

from argus import collect, store
from argus.files import home

LABEL = "local.kyle.argus.daily"
START = "13:30"
TRIES = 5       # a second apart
LIMIT = 3       # hours of collecting. About 400 downloads at 5 seconds each, and every wait Yahoo can ask for, come to well under two, and the backup should still be made that day. What's asked for by name can add an hour
LOGS = ("daily.log", "daily-errors.log")


class Refused(Exception):
    """Its text is one plain sentence for Kyle."""


def tried(say, doing: str, use) -> bool:
    """Whether it worked. If not, why is said, and the run goes on."""
    try:
        use()
    except (store.Damaged, store.Copy) as error:
        say(str(error))
    except Exception as error:
        say(" ".join(f"Argus hit a fault {doing}. {type(error).__name__}: {error}".split()))
    else:
        return True
    return False


def run(download, figures, now: datetime | None, sleep, say) -> int:
    """Queue what's out of date, collect it, and back up whatever came of that. What an earlier run left is backed up first. The last line says how it went.

    It's 1 if there's no backup, or if collecting stopped early or got nothing. A few tickers that fail are only said, as some always will."""
    for log in LOGS:
        with suppress(OSError):         # what's said now still goes to the old one, which macOS has open
            collect.trim(home() / log)
    say = collect.dated(say)
    one, free, waiting = collect.Collector(download, figures, now, sleep, say, LIMIT), True, 0

    def gather():
        nonlocal free, waiting
        collect.queue_all(sleep, say, now)
        free = collect.work(one)
        waiting = len(store.jobs("waiting")) if free else 0

    def keep():
        say(f"Backed up to {store.backup((now or collect.clock()).astimezone().date())}.")
    tried(say, "backing up", lambda: store.unsaved() and keep())        # a run that's stopped, by switching off or a ticker that ends Python, never gets to the one below
    gathered = tried(say, "collecting", gather)
    kept = tried(say, "backing up", keep)
    done, failed = one.counts["done"], one.counts["failed"]
    if not gathered:
        did = ["couldn't finish collecting"]
    elif not free:
        did = ["left the collecting to another that was already running"]
    else:
        did = [f"brought {one.sent} download{'s' * (one.sent != 1)} up to date"] if one.sent else [] if failed or waiting else ["found everything up to date"]
        did += [f"failed on {failed}"] * (failed > 0)
        did += [f"left {waiting} {'' if did else 'download' + 's' * (waiting != 1) + ' '}for next time"] * (waiting > 0)
    link = " and " if gathered == kept else " but " if gathered else ", but "
    say(f"Argus {', '.join(did)}{link}{"backed up" if kept else "couldn't back up"} the data.")
    return 0 if gathered and kept and not waiting and (done or not failed) else 1


@contextmanager
def plainly():
    try:
        yield
    except OSError as error:
        raise Refused(f"The daily run couldn't be changed ({error}).") from error


def launchctl(*words: str) -> subprocess.CompletedProcess:
    return subprocess.run(["/bin/launchctl", *words], capture_output=True, text=True)


def engine() -> Path:
    """The installed argus of the Python that's running. scripts/build-app gives the app the same one."""
    return Path(sysconfig.get_path("scripts")) / "argus"


def names() -> tuple[Path, str, str]:
    """The file macOS reads, the user's domain, and the job's name in it."""
    if sys.platform != "darwin":
        raise Refused("The daily run needs a Mac.")
    domain = f"gui/{os.getuid()}"
    return Path.home() / f"Library/LaunchAgents/{LABEL}.plist", domain, f"{domain}/{LABEL}"


def job(hour: int, minute: int) -> dict:
    """What macOS is told. It starts in another folder and without Kyle's settings, so every path is whole."""
    folder = home().absolute()
    said = {"Label": LABEL, "ProgramArguments": [str(engine()), "daily"], "StartCalendarInterval": {"Hour": hour, "Minute": minute},
            "StandardOutPath": str(folder / LOGS[0]), "StandardErrorPath": str(folder / LOGS[1])}
    return said | ({"EnvironmentVariables": {"ARGUS_HOME": str(folder)}} if os.environ.get("ARGUS_HOME") else {})


@plainly()
def on(at: str) -> str:
    """Switch it on, or change its time."""
    file, domain, service = names()
    if not (found := re.fullmatch(r"([01]?[0-9]|2[0-3]):([0-5][0-9])", at)):
        raise Refused(f"Write the time like {START}.")
    if not os.access(engine(), os.X_OK):
        raise Refused(f"There's no Argus at {engine()}, so the daily run can't be switched on.")
    hour, minute = map(int, found.groups())
    home().mkdir(parents=True, exist_ok=True)       # macOS makes the logs, but not their folder
    file.parent.mkdir(parents=True, exist_ok=True)
    new = file.with_suffix(".new")
    try:
        new.write_bytes(plistlib.dumps(job(hour, minute)))
        os.replace(new, file)
    finally:
        new.unlink(missing_ok=True)
    launchctl("bootout", service)       # only now, so a failure above leaves it on. Fails if it wasn't, which is fine
    for turn in range(TRIES):
        if turn:
            time.sleep(1)       # macOS can take a moment to let go of the old one
        got = launchctl("bootstrap", domain, str(file))
        if got.returncode == 0:
            return f"The daily run is on, at {hour:02}:{minute:02}."
    raise Refused(f"macOS wouldn't start the daily run ({got.stderr.strip()}). Try again, or it should start when you next log in.")


@plainly()
def off() -> str:
    file, _, service = names()
    got = launchctl("bootout", service)
    if got.returncode and launchctl("print", service).returncode == 0:
        raise Refused(f"macOS wouldn't switch the daily run off, so it's still on ({got.stderr.strip()}).")
    was = file.exists() or got.returncode == 0
    file.unlink(missing_ok=True)
    return "The daily run is off." if was else "The daily run wasn't on."


@plainly()
def status() -> str | None:
    """Whether it's on, or nothing anywhere but a Mac."""
    if sys.platform != "darwin":
        return None
    file, _, service = names()
    again = "To fix that: argus data --daily on"
    if not file.exists():
        return "The daily run is off. To switch it on: argus data --daily on"
    try:
        at = plistlib.loads(file.read_bytes())["StartCalendarInterval"]
        at = f"{at['Hour']:02}:{at['Minute']:02}"
    except OSError:
        raise
    except Exception:
        return f"The daily run's file is damaged. {again}"
    if launchctl("print", service).returncode:
        return f"The daily run is set for {at}, but macOS isn't running it. {again}"
    return f"The daily run is on, at {at}."
