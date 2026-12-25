"""Questions from the app, one JSON object a line."""
import json
import queue
import threading


def newest(lines):
    """Each question, until the app goes away. Only the newest matters, so older ones still waiting are skipped."""
    waiting = queue.SimpleQueue()

    def read():
        for line in lines:
            waiting.put(line)
        waiting.put(None)
    threading.Thread(target=read, daemon=True).start()
    while (line := waiting.get()) is not None:
        while not waiting.empty():
            newer = waiting.get()
            if newer is None:
                return
            line = newer
        try:
            question = json.loads(line)
        except ValueError:
            continue
        if isinstance(question, dict):
            yield question
