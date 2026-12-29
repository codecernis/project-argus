"""Where Argus keeps its data, and safe writing."""
import json
import os
import shlex
import sysconfig
import tempfile
from pathlib import Path


def home() -> Path:
    custom = os.environ.get("ARGUS_HOME")
    return Path(custom) if custom else Path.home() / "Library/Application Support/Argus"


def truth() -> Path:
    """The one file that holds the data."""
    custom = os.environ.get("ARGUS_STORE")
    return Path(custom) if custom else home() / "argus.db"


def engine() -> Path:
    """The installed argus of the Python that's running. scripts/build-app gives the app the same one."""
    return Path(sysconfig.get_path("scripts")) / "argus"


def command(*words: str) -> str:
    """What to paste, whatever folder that's in. `argus` alone isn't a command on Kyle's Mac, and one meant for other data must never reach his own."""
    moved = [f"{key}={shlex.quote(str(Path(custom).absolute()))}" for key in ("ARGUS_HOME", "ARGUS_STORE") if (custom := os.environ.get(key))]
    return " ".join([*moved, shlex.join([str(engine()), *words])])


def write_text(path: Path, text: str) -> None:
    """Swap the finished file in, so nobody ever reads half of one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")     # one each, for threads too
    try:
        with open(handle, "w", encoding="utf-8") as file:
            file.write(text)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def write_json(path: Path, data) -> None:
    write_text(path, json.dumps(data, separators=(",", ":"), allow_nan=False))
