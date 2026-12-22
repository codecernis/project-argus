# Throwaway page

A rough version of one hidden-history run, for finding out whether it's fun. Not the start of the real app. Delete it when that question is answered.

- `make_data.py` fetches prices and writes `data.json`, which isn't committed. Run it with Argus's Python.
- `engine.js` does the sums, `app.js` draws the screens, `engine.test.js` tests the sums (run it with node), `check.py` redoes three runs separately, and `risk.py` measures each strategy over every 10-year run. The risk labels follow from those numbers: safe is a typical worst fall under 15%, medium 15% to 30%, high over 30%.
- Open it with `python3 spike/serve.py`, then http://localhost:8765.

Rough on purpose: dividends before 1988 are a flat 4% guess, bonds are worked out from yields, no tax, and events are a short list written from memory.
