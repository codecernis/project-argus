# Throwaway page

A rough version of one hidden-history run, for finding out whether it's fun. Not the start of the real app. Delete it when that question is answered.

- `make_data.py` fetches prices and writes `data.json`, which isn't committed. Run it with Argus's Python.
- `engine.js` does the sums, `app.js` draws the screens, `check.py` redoes three runs separately.
- Open it with `python3 -m http.server 8765 --bind 127.0.0.1 --directory spike`, then http://localhost:8765.

Rough on purpose: dividends before 1988 are a flat 4% guess, bonds are worked out from yields, no tax, and events are a short list written from memory.
