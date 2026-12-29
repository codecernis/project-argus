import os
import plistlib
import re
import sqlite3
import subprocess
import sysconfig
import tempfile
import unittest
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

from argus import basket, cli, collect, daily, data, door, search, store
from argus.files import command, home, truth
from tests.test_collect import Yahoo
from tests.test_data import LATER, NOW, Home, facts, made


def stopwatch():
    """Only what the collector goes by. The real one times the waits for a lock."""
    return mock.patch.object(collect, "time", mock.Mock(monotonic=mock.Mock(return_value=0.0)))


class Commands(Home):
    def setUp(self):
        super().setUp()
        self.said = []
        patched = mock.patch.object(store, "WAIT", 2)       # a backup that waits for itself fails, and doesn't hang
        patched.start()
        self.addCleanup(patched.stop)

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
        first, second = store.backups(truth())
        self.argus("backup", "--restore", str(first))
        self.assertEqual(len(self.said), 2)
        aside = store.backups(truth(), store.ASIDE)[0]
        self.assertEqual(self.said[0], f"{second.name} has more downloads than {first.name}, so it's now called {aside.name}, and is never cleared away.")

    def test_a_copy(self):
        self.fill()
        copy = home() / "copy.db"
        self.assertEqual((self.argus("data", "--copy", str(copy)), self.said), (0, [f"Copied to {copy}. It can be read, but nothing can be saved to it."]))
        self.assertEqual((self.argus("data", "--copy", str(copy)), self.said), (1, [f"{copy} already exists, so nothing was copied."]))
        self.assertEqual(self.argus("backup", "--restore", str(copy)), 1)
        self.assertIn("is a copy", self.said[0])


class Running(Commands):
    """The whole of what macOS runs, with a pretend Yahoo and pretend waits."""
    def setUp(self):
        super().setUp()
        self.slept = []
        for patched in (mock.patch.object(basket, "OPEN", ("SPY", "GLD")), mock.patch.object(basket, "RESERVED", ()), mock.patch.object(basket, "CONTEXT", ()),
                        mock.patch.object(search, "find", self.find)):
            patched.start()
            self.addCleanup(patched.stop)
        self.exchanges = 0

    def find(self, words, exchange, kind):
        self.exchanges += 1
        return [{"ticker": f"X{self.exchanges}"}]

    def go(self, yahoo, now=NOW):
        self.said.clear()
        code = daily.run(yahoo, yahoo.figures, now, self.slept.append, self.said.append)
        for line in self.said:
            self.assertRegex(line, r"^\d{4}-\d\d-\d\d \d\d:\d\d ")
        return code, self.said[-1][17:]

    def backups(self):
        return [store.fetches(path) for path in store.backups(truth())]

    def test_a_whole_run(self):
        yahoo = Yahoo("EQUITY")
        count = 2 + len(search.EXCHANGES)
        with mock.patch.object(collect, "SIZE", count):
            self.assertEqual(self.go(yahoo), (0, f"Argus brought {2 * count} downloads up to date and backed up the data."))
        self.assertEqual((len(yahoo.asked), len(yahoo.figured), self.backups()), (count, count, [2 * count]))
        self.assertEqual(set(self.slept), {collect.PAUSE})

    def test_twice_on_the_same_day(self):
        with mock.patch.object(collect, "SIZE", 2):
            self.go(Yahoo())
            again = Yahoo()
            self.assertEqual(self.go(again), (0, "Argus found everything up to date and backed up the data."))
        self.assertEqual((again.asked, self.backups()), ([], [2]))
        with mock.patch.object(collect, "SIZE", 2):
            self.go(again, LATER)
        self.assertEqual((sorted(again.asked), self.backups()), (["GLD", "SPY"], [2, 4]))

    def test_downloads_a_stopped_run_left_are_backed_up_before_collecting(self):
        """However many days running it's stopped, and whatever stopped it."""
        class Dies(Yahoo):
            def __call__(yahoo, ticker):
                if yahoo.asked:
                    raise SystemExit        # as good as switched off, as nothing after it is done
                return super().__call__(ticker)
        with mock.patch.object(collect, "SIZE", 2):
            for day in range(3):
                with self.assertRaises(SystemExit):
                    self.go(Dies(), NOW + timedelta(days=day))
                self.assertEqual(self.backups(), [1, 2][:day])
            self.go(Yahoo(), NOW + timedelta(days=2))
            self.assertEqual(self.backups(), [1, store.fetches(truth())])        # the same day's is replaced

    def test_nothing_new_is_not_backed_up_twice(self):
        with mock.patch.object(collect, "SIZE", 2), mock.patch.object(store, "backup", wraps=store.backup) as backup:
            self.go(Yahoo())
            self.go(Yahoo(), LATER)
            self.assertEqual(backup.call_count, 2)
            store.save_prices("SPY", made(60), facts(), LATER)
            self.go(Yahoo(), LATER + timedelta(days=1))
            self.assertEqual(backup.call_count, 4)

    def test_no_network(self):
        self.fill()
        lost = Yahoo(**{ticker: data.Offline("No network") for ticker in ("SPY", "GLD", "A", "B")})
        collect.queue(["A", "B"])
        with mock.patch.object(search, "find", side_effect=OSError("No network")):
            code, last = self.go(lost, LATER)
        self.assertEqual((code, last), (1, "Argus left 4 downloads for next time and backed up the data."))
        self.assertTrue(any("couldn't reach Yahoo over the network" in line for line in self.said))
        self.assertEqual((len(lost.asked), self.backups()), (3, [1]))

    def test_no_network_on_the_first_day(self):
        lost = Yahoo(SPY=data.Offline("No network"), GLD=data.Offline("No network"))
        with mock.patch.object(search, "find", side_effect=OSError("No network")):
            code, last = self.go(lost)
        self.assertEqual((code, last, self.backups()), (1, "Argus left 2 downloads for next time and backed up the data.", [0]))

    def test_another_collector_is_running(self):
        self.fill()
        yahoo = Yahoo()
        with collect.alone(), mock.patch.object(collect, "SIZE", 2):
            self.assertEqual(self.go(yahoo, LATER), (0, "Argus left the collecting to another that was already running and backed up the data."))
        self.assertEqual((yahoo.asked, self.backups()), ([], [1]))
        self.assertEqual(len(store.jobs("waiting")), 2)

    def test_one_that_stopped_the_last_collector_goes_last(self):
        """Whichever collector it was, as the daily run and those agents start share the marks."""
        collect.queue(["BAD"])
        store.begin_job("BAD", "prices", collect.clock() - timedelta(days=3), True)
        yahoo = Yahoo()
        with mock.patch.object(collect, "SIZE", 2):
            self.go(yahoo)
        self.assertEqual((yahoo.asked[-1], len(yahoo.asked), store.noted("doing"), self.backups()), ("BAD", 3, None, [3]))

    def test_half_an_emoji_in_a_name_stops_nothing(self):
        class Odd(Yahoo):
            def __call__(self, ticker):
                frame, facts = super().__call__(ticker)
                return frame, facts | {"name": f"{ticker} \ud83d"}
        with mock.patch.object(collect, "SIZE", 2):
            self.assertEqual(self.go(Odd()), (0, "Argus brought 2 downloads up to date and backed up the data."))
        self.assertEqual(store.latest("GLD").name, "GLD ?")

    def test_its_log_is_kept_as_the_collectors_is(self):
        """No ticker kept for judging, and neither half an emoji nor a full disk stops the backup."""
        def say(text):
            text.encode()
            self.said.append(text)
            raise OSError(28, "No space left on device")
        with mock.patch.object(door, "KEPT", {"KEPT"}), mock.patch.object(collect, "queue_all", side_effect=RuntimeError("KEPT \ud83d")):
            self.fill()
            self.assertEqual(daily.run(None, None, NOW, self.slept.append, say), 1)
        self.assertIn("RuntimeError: a ticker kept for judging ?", self.said[-3])
        self.assertEqual(self.backups(), [1])

    def test_a_ticker_that_fails_is_said_but_is_not_a_failed_run(self):
        with mock.patch.object(collect, "SIZE", 2):
            self.assertEqual(self.go(Yahoo(GLD=data.unknown("GLD"))), (0, "Argus brought 1 download up to date, failed on 1 and backed up the data."))
            self.assertEqual(self.go(Yahoo(GLD=data.unknown("GLD"), SPY=data.unknown("SPY")), LATER), (1, "Argus failed on 2 and backed up the data."))

    def test_it_is_cut_short_after_three_hours(self):
        class Slow(Yahoo):
            def __call__(yahoo, ticker):
                clock.monotonic.return_value += 2 * 60 * 60
                return super().__call__(ticker)
        collect.queue([f"T{n}" for n in range(5)])
        with stopwatch() as clock, mock.patch.object(collect, "SIZE", 2):
            yahoo = Slow()
            self.assertEqual(self.go(yahoo), (1, "Argus brought 2 downloads up to date, left 5 for next time and backed up the data."))
        self.assertIn("Argus has been collecting for 3 hours, so the rest will wait until next time.", [line[17:] for line in self.said])
        self.assertEqual((len(yahoo.asked), self.backups()), (2, [2]))

    def test_what_is_asked_for_by_name_gets_past_the_limit_but_not_for_ever(self):
        """Whoever asked was told this run would get to it."""
        class Slow(Yahoo):
            def __call__(yahoo, ticker):
                clock.monotonic.return_value += yahoo.hours * 60 * 60
                if len(yahoo.asked) < 30:
                    collect.queue([f"MINE{len(yahoo.asked)}"])
                return super().__call__(ticker)
        for hours in (3.5, 0.4):
            with self.subTest(hours), stopwatch() as clock, mock.patch.object(collect, "SIZE", 2):
                yahoo = Slow()
                yahoo.hours = hours
                before = len(self.backups()) if store.fetched() else 0
                code, last = self.go(yahoo, LATER if before else NOW)
                self.assertEqual(code, 1)
                self.assertTrue(last.endswith("for next time and backed up the data."))
                late = [ticker for n, ticker in enumerate(yahoo.asked) if n * hours > daily.LIMIT]
                self.assertTrue(late and all(ticker.startswith("MINE") for ticker in late), yahoo.asked)
                self.assertLessEqual(len(yahoo.asked) * hours, daily.LIMIT + collect.EXTRA + 2 * hours)
                self.assertEqual(sum("collecting for 3 hours" in line for line in self.said), 1)
        self.assertEqual(len(self.backups()), 2)

    def test_what_is_asked_for_as_a_run_lets_go_is_done_too(self):
        """Between its last look and letting the lock go, past the limit."""
        with stopwatch() as clock:
            one = collect.Collector(yahoo := Yahoo(), yahoo.figures, NOW, self.slept.append, self.said.append, 3)
            collect.queue(["A"])
            store.queue(["B"], "prices", NOW)
            real, turns = collect.alone, []

            @contextmanager
            def alone(*few):
                with real(*few) as free:
                    clock.monotonic.return_value = 3.5 * 60 * 60
                    yield free
                    if not turns:
                        turns.append(1)
                        collect.queue(["LATE"])
            with mock.patch.object(collect, "alone", alone):
                self.assertTrue(collect.work(one))
        self.assertEqual((yahoo.asked, [job.ticker for job in store.jobs("waiting")]), (["A", "LATE"], ["B"]))

    def test_a_fault_while_collecting_still_backs_up(self):
        self.fill()
        for error, words in ((RuntimeError("odd"), "Argus hit a fault collecting. RuntimeError: odd"), (store.Damaged("The disk is full."), "The disk is full.")):
            for where, name in ((collect, "queue_all"), (collect.Collector, "next")):
                with self.subTest(name, error=error), mock.patch.object(where, name, side_effect=error), mock.patch.object(collect, "SIZE", 2):
                    self.assertEqual(self.go(Yahoo()), (1, "Argus couldn't finish collecting, but backed up the data."))
                    self.assertIn(words, [line[17:] for line in self.said])
        self.assertEqual(self.backups(), [1])

    def test_a_backup_refused_for_damage_is_said_everywhere(self):
        self.fill()
        good = store.backup(NOW.date() - timedelta(days=1))
        con = sqlite3.connect(truth(), autocommit=True)
        self.addCleanup(con.close)
        con.execute("drop trigger price_no_update")
        con.execute("update price set volume = 1 where day = (select min(day) from price)")
        with mock.patch.object(collect, "SIZE", 2):
            self.assertEqual(self.go(Yahoo(), LATER), (1, "Argus couldn't finish collecting and couldn't back up the data."))
        why = f"The data file {truth()} is damaged, so it wasn't backed up. Put the fullest backup back with: {command("backup", "--restore", str(good))}"
        self.assertIn(why, [line[17:] for line in self.said])
        self.assertEqual(self.argus("data"), 0)
        self.assertRegex(self.said[0], rf"^The backup on \d+ January 2030 was refused\. {re.escape(why)}$")
        (bad := home() / "bad.db").write_bytes(truth().read_bytes())
        self.assertEqual((self.argus("backup", "--restore", str(bad)), self.said), (1, [f"{bad} is damaged, so it wasn't used."]))
        self.assertEqual((self.argus("backup", "--restore", str(good)), self.argus("data")), (0, 0))
        self.assertFalse(any("refused" in line for line in self.said))

    @mock.patch.object(daily.sys, "platform", "linux")      # a Mac also says how its own daily run is
    def test_a_refused_backup_is_not_also_said_to_be_missing(self):
        self.fill()
        truth().write_bytes(truth().read_bytes().replace(b"2030-01-01T", b"2030-91-01T"))
        self.assertEqual(self.argus("backup"), 1)
        with mock.patch.object(store, "fetched", lambda: [("SPY", NOW)]):       # the damage is somewhere this doesn't look
            self.argus("data")
        self.assertRegex(self.said[0], "was refused")
        self.assertFalse([line for line in self.said if "No backup yet" in line])
        truth().rename(home() / "old.db")
        self.assertEqual((self.argus("data"), self.said), (0, ["Nothing collected yet. Try: " + command("data", "--collect")]))
        self.fill()
        self.argus("data")
        self.assertEqual(self.said[2:], ["No backup yet. To make one: " + command("backup")])

    def test_a_long_check_is_said_first(self):
        self.fill()
        with mock.patch.object(cli, "LONG", 1):
            self.argus("backup")
        self.assertEqual((self.said[0], len(self.said)), ("Checking every price, which takes a few seconds.", 2))

    def test_a_backup_that_fails(self):
        with mock.patch.object(store, "backup", side_effect=OSError(28, "No space left on device")), mock.patch.object(collect, "SIZE", 2):
            self.assertEqual(self.go(Yahoo()), (1, "Argus brought 2 downloads up to date but couldn't back up the data."))
        self.fill()
        store.backup(NOW.date())
        truth().write_bytes(b"")
        self.assertEqual(self.go(Yahoo()), (1, "Argus couldn't finish collecting and couldn't back up the data."))
        self.assertTrue(any("missing or empty" in line for line in self.said))

    def test_the_logs_do_not_grow_for_ever(self):
        for name in ("daily.log", "daily-errors.log"):
            (home() / name).write_text("x" * 2_000_000)
        with mock.patch.object(collect, "SIZE", 2):
            self.go(Yahoo())
        for name in ("daily", "daily-errors"):
            self.assertFalse((home() / f"{name}.log").exists())
            self.assertEqual((home() / f"{name}.old.log").stat().st_size, 2_000_000)

    def test_the_command_macos_runs(self):
        yahoo = Yahoo()
        with mock.patch("time.sleep"), mock.patch.object(collect, "SIZE", 2):
            self.assertEqual(cli.main(["daily"], download=yahoo, now=NOW, say=self.said.append, figures=yahoo.figures), 0)
        self.assertTrue(self.said[-1].endswith("and backed up the data."))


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

    def test_what_argus_data_says(self):
        self.assertEqual((self.argus("data"), self.said), (0, ["Nothing collected yet. Try: " + command("data", "--collect"), "The daily run is off. To switch it on: " + command("data", "--daily", "on")]))
        self.fill()
        self.argus("data")
        self.assertEqual(self.said[2:], ["No backup yet. To make one: " + command("backup"), "The daily run is off. To switch it on: " + command("data", "--daily", "on")])
        for day in (1, 3):
            store.backup(date(2030, 1, day))
        self.argus("data", "--daily", "on", "--at", "9:05")
        self.argus("data")
        self.assertEqual(self.said[2:], ["Last backup: 3 January 2030.", "The daily run is on, at 09:05."])
        self.loaded = None
        self.argus("data")
        self.assertEqual(self.said[3], "The daily run is set for 09:05, but macOS isn't running it. To fix that: " + command("data", "--daily", "on"))
        self.file.write_bytes(b"rubbish")
        self.argus("data")
        self.assertEqual(self.said[3], "The daily run's file is damaged. To fix that: " + command("data", "--daily", "on"))
        with mock.patch.object(daily.sys, "platform", "linux"):
            self.argus("data")
            self.assertEqual(self.said[2:], ["Last backup: 3 January 2030."])

    def test_a_copy_has_no_backups_to_speak_of(self):
        self.fill()
        store.copy(home() / "copy.db", NOW)
        with mock.patch.dict(os.environ, ARGUS_STORE=str(home() / "copy.db")), mock.patch.object(daily.sys, "platform", "linux"):
            self.assertEqual(self.argus("data"), 0)
        self.assertEqual(self.said[2:], ["This is a copy from 1 January 2030, so nothing can be saved to it."])

    def test_things_that_do_not_go_together(self):
        for words in (("--collect", "SPY", "--copy", "x"), ("--check-move", "--daily", "on"), ("--copy", "x", "--daily", "off"), ("--daily", "maybe")):
            with self.subTest(words), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                self.argus("data", *words)
        self.assertEqual((self.argus("data", "--at", "9:00"), self.said), (1, ["--at only goes with --daily on."]))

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
        with mock.patch.object(sysconfig, "get_path", lambda name: {"scripts": "/argus/.venv/bin"}[name]):
            self.assertEqual(str(daily.engine()), "/argus/.venv/bin/argus")


if __name__ == "__main__":
    unittest.main()
