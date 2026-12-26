"""Where Argus keeps its data, and safe writing."""
import json
import os
import tempfile
from pathlib import Path


def home() -> Path:
    custom = os.environ.get("ARGUS_HOME")
    return Path(custom) if custom else Path.home() / "Library/Application Support/Argus"


def truth() -> Path:
    """The one file that holds the data."""
    custom = os.environ.get("ARGUS_STORE")
    return Path(custom) if custom else home() / "argus.db"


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
