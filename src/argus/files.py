"""Where Argus keeps its data, and safe writing."""
import json
import os
from pathlib import Path


def home() -> Path:
    custom = os.environ.get("ARGUS_HOME")
    return Path(custom) if custom else Path.home() / "Library/Application Support/Argus"


def write_json(path: Path, data) -> None:
    """Swap the finished file in, so nobody ever reads half of one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
