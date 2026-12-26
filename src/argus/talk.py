"""Questions from the app, one JSON object a line."""
import json
import queue
import threading


def newest(lines, kind=lambda question: None):
    """Each question, until the app goes away. Only the newest of each kind matters, so older ones still waiting are skipped."""
    waiting = queue.SimpleQueue()

    def read():
        for line in lines:
            waiting.put(line)
        waiting.put(None)
    threading.Thread(target=read, daemon=True).start()
    held, ended = {}, False
    while True:
        while not ended and (not held or not waiting.empty()):
            if (line := waiting.get()) is None:
                ended = True        # what's held is still answered
                break
            try:
                question = json.loads(line)
            except ValueError:
                continue
            if isinstance(question, dict):
                held.pop(kind(question), None)
                held[kind(question)] = question
        if not held:
            return
        yield held.pop(next(iter(held)))
