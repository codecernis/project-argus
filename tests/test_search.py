import json
import unittest

from argus import search

FOUND = [("TSLA.F", "Tesla", "FRA", "equity"), ("TSLA", "Tesla, Inc.", "NMS", "equity"), ("TSLT", "Two times Tesla", "PCX", "etf"),
         ("STSLA=F", "Tesla single stock", "CME", "future"), ("GC=F", "Gold", "CMX", "future"), ("GCZ27.CMX", "Gold Dec", "CMX", "future"),
         ("GCT=F", "Gold TAS Futures", "CMX", "future"), ("ZN=F", "10 year note", "CBT", "future"), ("OPT", "An option", "OPR", "option")]


class Asked:
    def __init__(self, answers=FOUND):
        self.calls, self.answers = [], answers

    def __call__(self, *args):
        self.calls.append(args)
        return self.answers


class Find(unittest.TestCase):
    def tickers(self, *args, **kw):
        kw.setdefault("lookup", Asked())
        return [r["ticker"] for r in search.find(*args, **kw)]

    def test_known_exchanges_first_and_no_clutter(self):
        self.assertEqual(self.tickers("tesla"), ["TSLA", "TSLT", "GC=F", "TSLA.F"])

    def test_an_exact_ticker_comes_first(self):
        self.assertEqual(self.tickers(" tslt ")[0], "TSLT")

    def test_an_exchange_narrows_it(self):
        self.assertEqual(self.tickers("tesla", "NYSE"), ["TSLT"])

    def test_an_exchange_means_nothing_to_what_is_not_on_one(self):
        self.assertIn("GC=F", self.tickers("gold", "NYSE", "Commodities"))

    def test_the_type_is_asked_of_yahoo_and_a_dot_becomes_a_dash(self):
        asked = Asked([])
        search.find("brk.b", kind="Shares", lookup=asked)
        self.assertEqual(asked.calls, [("brk-b", "equity")])

    def test_built_in_names_are_found_without_yahoos_wording(self):
        self.assertEqual(self.tickers("ringgit", kind="Currencies", lookup=Asked([])), ["MYR=X", "SGDMYR=X"])

    def test_nothing_typed_lists_the_biggest_or_the_built_in(self):
        asked = Asked([("LLY", "Lilly", "NYQ", "equity")])
        self.assertEqual(self.tickers("", "NYSE", biggest=asked), ["LLY"])
        self.assertEqual(asked.calls, [(["NYQ", "PCX", "ASE"], "equity")])
        for kind in search.BROWSE:
            self.assertGreater(len(self.tickers("", kind=kind)), 9)
        self.assertIn("BTC-USD", self.tickers(""))

    def test_a_future_is_not_called_after_a_month(self):
        self.assertEqual(search.find("gold", lookup=Asked())[1], {"ticker": "GC=F", "name": "Gold futures", "exchange": "", "kind": "Commodities"})

    def test_each_row_says_where_and_what(self):
        self.assertEqual(search.find("tesla", lookup=Asked())[0], {"ticker": "TSLA", "name": "Tesla, Inc.", "exchange": "Nasdaq", "kind": "Shares"})


class Serve(unittest.TestCase):
    def ask(self, *questions, find):
        said = []
        search.serve(iter(questions), said.append, find, ready=lambda: None)
        return [json.loads(s) for s in said]

    def test_menus_then_answers_to_the_newest(self):
        def find(words, exchange, kind):
            return [words]
        import threading
        gate = threading.Event()
        def lines():
            yield "rubbish\n"
            yield json.dumps({"id": 1, "words": "a"}) + "\n"
            yield json.dumps({"id": 2, "words": "ab"}) + "\n"
            gate.wait(5)
        said = []
        def say(text):
            said.append(json.loads(text))
            if said[-1].get("id") == 2:
                gate.set()
        search.serve(lines(), say, find, ready=lambda: None)
        self.assertEqual(said[0]["exchanges"][:2], ["All exchanges", "NYSE"])
        self.assertEqual(said[0]["unlisted"], ["Commodities", "Crypto", "Currencies", "Indexes"])
        self.assertEqual(said[-1], {"id": 2, "found": ["ab"], "trouble": None})

    def test_no_network_is_a_sentence(self):
        def broken(*_):
            raise OSError("no route")
        self.assertEqual(search.answer({"id": 3, "words": "x"}, broken), {"id": 3, "found": [], "trouble": search.OFFLINE})


if __name__ == "__main__":
    unittest.main()
