"""Has macOS run `argus daily` once a day. It runs a missed one when the Mac wakes."""
import os
import plistlib
import re
import subprocess
import sys
import sysconfig
import time
from contextlib import contextmanager
from pathlib import Path

from argus.files import home

LABEL = "local.kyle.argus.daily"
START = "13:30"
TRIES = 5       # a second apart


class Refused(Exception):
    """Its text is one plain sentence for Kyle."""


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
            "StandardOutPath": str(folder / "daily.log"), "StandardErrorPath": str(folder / "daily-errors.log")}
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
