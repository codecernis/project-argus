import os
import plistlib
import subprocess
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest import mock

from argus import cli, daily, store
from argus.files import home, truth
from tests.test_data import NOW, Home, facts, made


class Commands(Home):
    def setUp(self):
        super().setUp()
        self.said = []

    def argus(self, *words, now=NOW):
        self.said.clear()
        return cli.main(list(words), now=now, say=self.said.append)

    def fill(self):
        store.save_prices("SPY", made(60), facts(), NOW)


class Backup(Commands):
    def test_back_up_and_put_back(self):
        self.assertEqual(self.argus("backup"), 1)
        self.assertIn("no data yet", self.said[0])
        self.fill()
        day = NOW.astimezone().date()           # the day where Kyle is
        saved = home() / "backups" / f"argus-{day}.db"
        self.assertEqual((self.argus("backup"), self.said), (0, [f"Backed up to {saved}."]))
        self.fill()
        self.assertEqual(self.argus("backup", "--restore", str(saved)), 0)
        self.assertRegex(self.said[0], r"^Put back .*\. What was there before is now .*argus\.replaced-.*\.db\.$")
        self.assertEqual(store.latest("SPY").id, 1)
        truth().unlink()
        self.assertEqual((self.argus("backup", "--restore", str(saved)), self.said), (0, [f"Put back {saved}."]))
        self.assertEqual((self.argus("backup", "--restore", "nothing.db"), self.said), (1, ["There's no file nothing.db."]))

    def test_backups_set_aside_are_named(self):
        for day in range(2):
            self.fill()
            self.argus("backup", now=NOW + timedelta(days=day))
        first, second = sorted((home() / "backups").iterdir())
        self.argus("backup", "--restore", str(first))
        self.assertEqual(len(self.said), 2)
        aside = next(path for path in (home() / "backups").iterdir() if ".kept-" in path.name)
        self.assertEqual(self.said[0], f"{second.name} has more downloads than {first.name}, so it's now called {aside.name}, and is never cleared away.")

    def test_a_copy(self):
        self.fill()
        copy = home() / "copy.db"
        self.assertEqual((self.argus("data", "--copy", str(copy)), self.said), (0, [f"Copied to {copy}. It can be read, but nothing can be saved to it."]))
        self.assertEqual((self.argus("data", "--copy", str(copy)), self.said), (1, [f"{copy} already exists, so nothing was copied."]))
        self.assertEqual(self.argus("backup", "--restore", str(copy)), 1)
        self.assertIn("is a copy", self.said[0])

    def test_the_daily_run_backs_up(self):
        self.fill()
        self.assertEqual(self.argus("daily"), 0)
        self.assertEqual(len(list((home() / "backups").iterdir())), 1)
        self.assertTrue(self.said[-1].startswith("Backed up"))
        truth().write_bytes(b"")
        self.assertEqual(self.argus("daily", now=NOW + timedelta(days=1)), 1)
        self.assertIn("missing or empty", self.said[-1])


class Daily(Commands):
    """With a pretend Mac: its home folder, and its launchctl, which knows what's loaded."""
    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.asked, self.loaded, self.fails = [], None, 0
        self.engine = Path(folder.name) / "bin" / "argus"
        self.engine.parent.mkdir()
        self.engine.touch(0o755)
        for patched in (mock.patch.dict(os.environ, HOME=folder.name), mock.patch.object(daily.sys, "platform", "darwin"),
                        mock.patch.object(daily, "launchctl", self.launchctl), mock.patch.object(daily, "engine", lambda: self.engine),
                        mock.patch.object(daily.time, "sleep", lambda _: None)):
            patched.start()
            self.addCleanup(patched.stop)
        self.file = Path(folder.name) / "Library/LaunchAgents/local.kyle.argus.daily.plist"

    def launchctl(self, what, *rest):
        self.asked.append((what, *rest))
        if what == "bootstrap":
            self.fails -= 1
            if self.fails >= 0 or self.loaded:
                return subprocess.CompletedProcess(what, 5, "", "Bootstrap failed: 5: Input/output error\n")
            self.loaded = plistlib.loads(Path(rest[1]).read_bytes())
        elif not self.loaded:
            return subprocess.CompletedProcess(what, 3, "", "Boot-out failed: 3: No such process\n")
        elif what == "bootout":
            self.loaded = None
        return subprocess.CompletedProcess(what, 0, "", "")

    def test_the_daily_file(self):
        self.assertEqual((self.argus("data", "--daily", "on"), self.said), (0, ["The daily run is on, at 13:30."]))
        job = plistlib.loads(self.file.read_bytes())
        self.assertEqual(job, self.loaded)
        self.assertEqual((job["Label"], job["ProgramArguments"]), ("local.kyle.argus.daily", [str(self.engine), "daily"]))
        self.assertEqual(job["StartCalendarInterval"], {"Hour": 13, "Minute": 30})
        self.assertEqual(job["EnvironmentVariables"], {"ARGUS_HOME": str(home())})
        for key in ("StandardOutPath", "StandardErrorPath"):
            self.assertEqual(Path(job[key]).parent, home())
        domain = f"gui/{os.getuid()}"
        self.assertEqual(self.asked, [("bootout", f"{domain}/local.kyle.argus.daily"), ("bootstrap", domain, str(self.file))])

    def test_without_a_home_of_its_own(self):
        with mock.patch.dict(os.environ):
            del os.environ["ARGUS_HOME"]
            self.argus("data", "--daily", "on")
            job = plistlib.loads(self.file.read_bytes())
            self.assertNotIn("EnvironmentVariables", job)
            self.assertEqual(Path(job["StandardOutPath"]).parent, home())
            self.assertTrue(home().is_dir())        # or launchd couldn't write its log

    def test_a_home_written_short_is_written_in_full(self):
        """launchd starts it in another folder."""
        with mock.patch.dict(os.environ, ARGUS_HOME=os.path.relpath(home())):
            self.argus("data", "--daily", "on")
        self.assertTrue(Path(self.loaded["EnvironmentVariables"]["ARGUS_HOME"]).is_absolute())
        self.assertTrue(Path(self.loaded["StandardOutPath"]).is_absolute())

    def test_on_twice_changes_the_time(self):
        self.argus("data", "--daily", "on")
        self.assertEqual((self.argus("data", "--daily", "on", "--at", "7:05"), self.said), (0, ["The daily run is on, at 07:05."]))
        self.assertEqual(self.loaded["StartCalendarInterval"], {"Hour": 7, "Minute": 5})

    def test_a_time_that_is_not_one(self):
        for at in ("24:00", "12:60", "1pm", "13", "", "13:30\n"):
            with self.subTest(at):
                self.assertEqual((self.argus("data", "--daily", "on", "--at", at), self.said), (1, ["Write the time like 13:30."]))
        for words in (("--daily", "off"), ("--check-move",)):
            self.assertEqual((self.argus("data", *words, "--at", "13:30"), self.said), (1, ["--at only goes with --daily on."]))
        self.assertEqual((self.asked, self.file.exists()), ([], False))

    def test_off(self):
        self.argus("data", "--daily", "on")
        self.assertEqual((self.argus("data", "--daily", "off"), self.said), (0, ["The daily run is off."]))
        self.assertEqual((self.loaded, self.file.exists()), (None, False))

    def test_off_when_it_was_never_on(self):
        self.assertEqual((self.argus("data", "--daily", "off"), self.said), (0, ["The daily run wasn't on."]))

    def test_macos_is_asked_again_while_it_lets_go_of_the_old_one(self):
        self.fails = 2
        self.assertEqual(self.argus("data", "--daily", "on"), 0)
        self.assertTrue(self.loaded)

    def test_macos_refuses(self):
        self.fails = 99
        self.assertEqual(self.argus("data", "--daily", "on"), 1)
        self.assertEqual(self.said, ["macOS wouldn't start the daily run (Bootstrap failed: 5: Input/output error). Try again, or it should start when you next log in."])
        self.assertTrue(self.file.exists())
        self.fails = 0
        self.argus("data", "--daily", "on")
        real = self.launchctl
        with mock.patch.object(daily, "launchctl", lambda what, *rest: subprocess.CompletedProcess(what, 1, "", "No\n") if what == "bootout" else real(what, *rest)):
            self.assertEqual((self.argus("data", "--daily", "off"), self.said), (1, ["macOS wouldn't switch the daily run off, so it's still on (No)."]))
        self.assertTrue(self.file.exists())

    def test_a_file_that_cannot_be_written_leaves_it_on(self):
        self.argus("data", "--daily", "on")
        before = self.file.read_bytes()
        for where, step in ((Path, "write_bytes"), (daily.os, "replace"), (Path, "mkdir")):
            with self.subTest(step), mock.patch.object(where, step, side_effect=PermissionError(13, "Permission denied")):
                self.assertEqual(self.argus("data", "--daily", "on", "--at", "9:00"), 1)
                self.assertRegex(self.said[0], "^The daily run couldn't be changed .*Permission denied")
            self.assertEqual(self.loaded["StartCalendarInterval"]["Hour"], 13)
            self.assertEqual([(path.name, path.read_bytes()) for path in self.file.parent.iterdir()], [(self.file.name, before)])

    def test_an_engine_that_is_not_there(self):
        self.engine.unlink()
        self.assertEqual((self.argus("data", "--daily", "on"), self.said), (1, [f"There's no Argus at {self.engine}, so the daily run can't be switched on."]))
        self.assertFalse(self.file.exists())

    def test_anywhere_but_a_mac(self):
        with mock.patch.object(daily.sys, "platform", "linux"):
            for how in ("on", "off"):
                self.assertEqual((self.argus("data", "--daily", how), self.said), (1, ["The daily run needs a Mac."]))
        self.assertEqual(self.asked, [])


class Engine(unittest.TestCase):
    def test_it_is_where_the_app_looks(self):
        """scripts/build-app gives the app .venv/bin/argus."""
        with mock.patch.object(daily.sysconfig, "get_path", lambda name: {"scripts": "/argus/.venv/bin"}[name]):
            self.assertEqual(str(daily.engine()), "/argus/.venv/bin/argus")


if __name__ == "__main__":
    unittest.main()
