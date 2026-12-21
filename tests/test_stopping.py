import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from argus import files, prices
from argus.assets import ASSETS
from tests.helpers import Home, raw


class Stopping(Home):
    def test_stopping_a_run_leaves_nothing_behind(self):
        prices.refresh(lambda t: raw(3000, freq="D" if ASSETS[t].always_open else "B"), datetime(2040, 1, 1, tzinfo=timezone.utc))
        run = subprocess.Popen([Path(sys.executable).parent / "argus", "run"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(3)
        self.assertIsNone(run.poll(), "it finished before it could be stopped")
        workers = [int(p) for p in subprocess.run(["pgrep", "-P", str(run.pid)], capture_output=True, text=True).stdout.split()]
        self.assertGreater(len(workers), 1)
        run.send_signal(signal.SIGTERM)
        run.wait(5)
        time.sleep(0.5)
        for pid in workers:
            with self.subTest(pid), self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)
        for path in (files.home() / "results").glob("[!.]*.json"):
            json.loads(path.read_text())
