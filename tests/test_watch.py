import json
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from argus import watch
from tests.test_report import Home

NOW = datetime(2026, 12, 26, 14, 30, 5)
KEPT = "watchlists.damaged-2026-12-26-143005.json"
EXAMPLE = Path(__file__).parent / "examples/watchlists.json"
BANKS, MAYBE = json.loads(EXAMPLE.read_text(encoding="utf-8"))["lists"]
MIX = {"weights": [60, 40], "strategy": "hold", "reset": False}


class Watched(Home):
    def setUp(self):
        super().setUp()
        self.path = self.home / "watchlists.json"

    def watch(self, what, **asked):
        return watch.run(what, json.dumps(asked), NOW)

    def save(self, **change):
        return self.watch("save", **{"id": None, "name": "Tech", "tickers": ["NVDA", "AMD"], "currency": "USD", "mix": None} | change)

    def lists(self):
        return json.loads(self.path.read_text(encoding="utf-8"))["lists"]

    def names(self):
        return [x["name"] for x in self.lists()]

    def files(self):
        return {p.name: p.read_bytes() if p.is_file() else None for p in self.home.iterdir()}

    def put(self, content):
        self.path.write_bytes(content if isinstance(content, bytes) else json.dumps(content).encode())
        return self.path.read_bytes()

    def refused(self, sentence, what, text=None, **asked):
        before = self.files()
        with self.assertRaises(watch.Refused) as caught:
            watch.run(what, json.dumps(asked) if text is None else text, NOW)
        self.assertEqual(str(caught.exception), sentence)
        self.assertEqual(self.files(), before)


class Saving(Watched):
    def test_saved_the_newest_first(self):
        self.assertEqual(self.save(name="  Tech  ", tickers=[" nvda", "amd "]), 'Saved "Tech".')
        self.save(name="Chips 🚀", mix=MIX)
        new, old = self.lists()
        self.assertEqual((old["name"], old["tickers"], old["currency"], old["mix"]), ("Tech", ["NVDA", "AMD"], "USD", None))
        self.assertEqual((new["name"], new["mix"]), ("Chips 🚀", MIX))
        self.assertNotEqual(new["id"], old["id"])
        self.assertRegex(old["id"], r"^[0-9a-f]{8}$")
        self.assertEqual(set(new), {"id", "name", "tickers", "currency", "mix"})

    def test_replaced_in_its_place(self):
        self.put(EXAMPLE.read_bytes())
        self.assertEqual(self.save(id=BANKS["id"], name="banks"), 'Saved "banks".')
        self.assertEqual(self.lists(), [{"id": BANKS["id"], "name": "banks", "tickers": ["NVDA", "AMD"], "currency": "USD", "mix": None}, MAYBE])

    def test_renamed(self):
        self.put(EXAMPLE.read_bytes())
        self.assertEqual(self.watch("rename", id=MAYBE["id"], name=" Perhaps "), 'Renamed "Maybe" to "Perhaps".')
        self.assertEqual(self.lists(), [BANKS, MAYBE | {"name": "Perhaps"}])
        self.assertEqual(self.watch("rename", id=MAYBE["id"], name="PERHAPS"), 'Renamed "Perhaps" to "PERHAPS".')

    def test_deleted(self):
        self.put(EXAMPLE.read_bytes())
        self.assertEqual(self.watch("delete", id=BANKS["id"]), 'Deleted "Banks".')
        self.assertEqual(self.lists(), [MAYBE])
        self.watch("delete", id=MAYBE["id"])
        self.assertEqual(self.lists(), [])

    def test_the_apps_example_is_sound_and_is_how_argus_writes_it(self):
        before = self.put(EXAMPLE.read_bytes())
        self.assertEqual(self.watch("check"), "Your watchlists are fine.")
        self.assertEqual(self.path.read_bytes(), before)
        self.watch("rename", id=MAYBE["id"], name="Maybe")
        self.assertEqual(self.path.read_bytes(), before.strip())

    def test_check_with_no_file_writes_nothing(self):
        self.assertEqual(self.watch("check"), "Your watchlists are fine.")
        self.assertEqual(self.files(), {})


class Refusing(Watched):
    def setUp(self):
        super().setUp()
        self.put(EXAMPLE.read_bytes())

    def test_every_refusal_is_one_sentence_and_changes_nothing(self):
        good = {"id": None, "name": "Tech", "tickers": ["NVDA", "AMD"], "currency": "USD", "mix": None}
        cases = [
            ("A watchlist needs a name.", {"name": "   "}),
            ("A name can have 40 characters at most.", {"name": "x" * 41}),
            ("A name has to fit on one line.", {"name": "two\nlines"}),
            ("A name has to fit on one line.", {"name": "two\u2028lines"}),
            ('You already have a watchlist called "Banks".', {"name": "BANKS"}),
            ('You already have a watchlist called "Banks".', {"name": "Banks", "id": MAYBE["id"]}),
            ("A watchlist needs two tickers or more.", {"tickers": ["NVDA"]}),
            ("A watchlist needs two tickers or more.", {"tickers": "NVDA"}),
            ("Eight tickers is the most.", {"tickers": list("ABCDEFGHI")}),
            ("The same ticker is in the list twice.", {"tickers": ["nvda", "NVDA "]}),
            ("'no way' isn't a ticker Argus can look up.", {"tickers": ["NVDA", "no way"]}),
            ("Argus can't compare in that currency.", {"currency": "XXX"}),
            ("That watchlist has gone.", {"id": "00000000"}),
            ("Argus couldn't read that watchlist.", {"tickers": ["NVDA", 7]}),
            ("Argus couldn't read that watchlist.", {"name": 7}),
            ("Argus couldn't read that watchlist.", {"name": "\ud800"}),
            ("Argus couldn't read that watchlist.", {"id": 7}),
        ]
        for sentence, change in cases:
            with self.subTest(change=change):
                self.refused(sentence, "save", **good | change)
        self.refused("That watchlist has gone.", "rename", id="00000000", name="Tech")
        self.refused('You already have a watchlist called "Banks".', "rename", id=MAYBE["id"], name="banks")
        self.refused("A watchlist needs a name.", "rename", id=MAYBE["id"], name="")
        self.refused("That watchlist has gone.", "delete", id="00000000")

    def test_broken_arguments(self):
        for what in ("save", "rename", "delete", "check"):
            for text in ("{", "[]", "null", "", "[" * 100_000):
                with self.subTest(what, text=text[:5]):
                    self.refused("Argus couldn't read that watchlist.", what, text)
        self.refused("Argus couldn't read that watchlist.", "delete")
        self.refused("Argus couldn't read that watchlist.", "rename", id=BANKS["id"])

    def test_an_unsound_mix(self):
        sentence = "A mix needs two to four tickers, with a weight for each in steps of 5 that add up to 100."
        three = ["NVDA", "AMD", "SPY"]
        for tickers, change in [
                (three, {}), (None, {"weights": [60, 41]}), (None, {"weights": [62, 38]}), (None, {"weights": [110, -10]}),
                (None, {"weights": [60.0, 40]}), (None, {"weights": [True, 99]}), (None, {"weights": "6040"}), (None, {"weights": [60, 30]}),
                (None, {"strategy": ""}), (None, {"strategy": None}), (None, {"reset": 1}), (None, {"more": 1}),
                (list("ABCDE"), {"weights": [20] * 5})]:
            with self.subTest(change=change, tickers=tickers):
                self.refused(sentence, "save", name="Tech", tickers=tickers or three[:2], currency="USD", mix=MIX | change)
        for mix in ([], "half", {"weights": [60, 40]}):
            with self.subTest(mix=mix):
                self.refused(sentence, "save", name="Tech", tickers=three[:2], currency="USD", mix=mix)

    def test_a_file_that_cannot_be_opened_is_left_alone(self):
        sentence = "Argus couldn't open your watchlists file, so nothing has changed."
        with mock.patch.object(Path, "read_bytes", side_effect=PermissionError):
            for what, asked in [("check", "{}"), ("delete", json.dumps({"id": BANKS["id"]}))]:
                with self.assertRaises(watch.Refused) as caught:
                    watch.run(what, asked, NOW)
                self.assertEqual(str(caught.exception), sentence)
        self.assertEqual(self.files(), {"watchlists.json": EXAMPLE.read_bytes()})
        self.path.chmod(0)
        self.addCleanup(lambda: self.path.exists() and self.path.chmod(0o600))
        with self.assertRaises(watch.Refused):
            self.save()
        self.path.chmod(0o600)
        self.assertEqual(self.files(), {"watchlists.json": EXAMPLE.read_bytes()})

    def test_a_folder_in_its_place(self):
        self.path.unlink()
        self.path.mkdir()
        self.refused("Argus couldn't open your watchlists file, so nothing has changed.", "check")
        self.assertTrue(self.path.is_dir())

    def test_a_write_that_fails_changes_nothing(self):
        for content in (EXAMPLE.read_bytes(), b"broken"):
            self.put(content)
            with mock.patch.object(watch, "write_json", side_effect=OSError):
                self.refused("Argus couldn't write your watchlists file, so nothing has changed.", "save",
                             name="Tech", tickers=["NVDA", "AMD"], currency="USD")


class Damaged(Watched):
    NONE = f"Your watchlists file was damaged, so Argus kept it as {KEPT} and started a new one, but couldn't read any lists in it."

    def test_every_sort_is_set_aside_with_its_bytes_unchanged(self):
        for content in (b"", b"{", b"\xff\xfe\x00", b"[]", b"null", b'{"lists":{}}', b'{"other":[]}', b'{"lists":[NaN]}',
                        b"[" * 100_000, b'{"lists":[7,null,"x",[]]}'):
            with self.subTest(content=content[:20]):
                before = self.put(content)
                self.assertEqual(self.watch("check"), self.NONE)
                self.assertEqual((self.home / KEPT).read_bytes(), before)
                self.assertEqual(self.lists(), [])
                (self.home / KEPT).unlink()

    def test_the_sound_lists_are_kept(self):
        bad = [BANKS | {"id": ""}, BANKS | {"id": 7}, BANKS | {"name": " Banks "}, BANKS | {"name": ""},
               BANKS | {"tickers": ["1155.kl", "U11.SI"]}, BANKS | {"tickers": ["1155.KL"]}, BANKS | {"tickers": None},
               BANKS | {"currency": ["MYR"]}, MAYBE | {"mix": MIX}, {"id": "aa"}, MAYBE | {"name": "Twin"}]
        for one in bad:
            with self.subTest(one=one):
                before = self.put({"lists": [MAYBE, one]})
                self.assertEqual(self.watch("check"), f"Your watchlists file was damaged, so Argus kept it as {KEPT} and started a new one with the 1 list it could still read.")
                self.assertEqual((self.home / KEPT).read_bytes(), before)
                self.assertEqual(self.lists(), [MAYBE])
                (self.home / KEPT).unlink()

    def test_set_aside_before_a_change_and_said_in_the_same_sentence(self):
        before = self.put({"lists": [BANKS, 7, MAYBE]})
        self.assertEqual(self.save(), f'Saved "Tech", and your watchlists file was damaged, so Argus kept it as {KEPT} and started a new one with the 2 lists it could still read.')
        self.assertEqual((self.home / KEPT).read_bytes(), before)
        self.assertEqual(self.names(), ["Tech", "Banks", "Maybe"])

    def test_a_refused_change_leaves_a_damaged_file_where_it_is(self):
        self.put({"lists": [BANKS, 7]})
        self.refused('You already have a watchlist called "Banks".', "save", name="banks", tickers=["NVDA", "AMD"], currency="USD")

    def test_two_damaged_in_the_same_second(self):
        kept = [self.put(b"one")]
        self.watch("check")
        kept.append(self.put(b"two"))
        self.assertIn("watchlists.damaged-2026-12-26-143005-2.json", self.watch("check"))
        kept.append(self.put(b"three"))
        self.watch("check")
        names = [KEPT, "watchlists.damaged-2026-12-26-143005-2.json", "watchlists.damaged-2026-12-26-143005-3.json"]
        self.assertEqual([(self.home / n).read_bytes() for n in names], kept)


class CommandLine(Watched):
    def test_argus_watch(self):
        asked = {"id": None, "name": "Tech", "tickers": ["NVDA", "AMD"], "currency": "USD", "mix": None}
        self.assertEqual(self.argus("watch", "save", json.dumps(asked)), 0)
        self.assertEqual(self.argus("watch", "save", json.dumps(asked)), 1)
        ident = self.lists()[0]["id"]
        self.assertEqual(self.argus("watch", "rename", json.dumps({"id": ident, "name": "Chips"})), 0)
        self.assertEqual(self.argus("watch", "check", "{}"), 0)
        self.assertEqual(self.argus("watch", "delete", json.dumps({"id": ident})), 0)
        self.assertEqual(self.argus("watch", "delete", "{"), 1)
        self.assertEqual(self.said, ['Saved "Tech".', 'You already have a watchlist called "Tech".', 'Renamed "Tech" to "Chips".',
                                     "Your watchlists are fine.", 'Deleted "Chips".', "Argus couldn't read that watchlist."])


if __name__ == "__main__":
    unittest.main()
