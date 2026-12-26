import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from argus import talk
from argus.files import write_json


class Questions(unittest.TestCase):
    def test_a_question_is_answered_when_the_input_ends_at_once(self):
        for _ in range(200):
            self.assertEqual(list(talk.newest(['{"id":1}'])), [{"id": 1}])


class Files(unittest.TestCase):
    def test_threads_writing_one_file_never_clash(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "one.json"
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(lambda n: write_json(path, {"n": n}), range(400)))
            self.assertEqual(set(json.loads(path.read_text())), {"n"})
            self.assertEqual(list(Path(temp).iterdir()), [path])
