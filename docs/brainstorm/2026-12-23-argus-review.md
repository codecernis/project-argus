# Review of Argus before a restart, 2026-12-23

Kyle's idea: scrap the current Argus and build it elsewhere, after a review. **Nothing is scrapped, and what replaces it isn't decided.**

## Verdict
The engine is sound. The purpose was never settled. A new folder fixes neither the purpose nor anything wrong in the code, so write the purpose first.

## February version (tag `v3.3-bitcoin`)
Read in full except parts of `main.py`; no tests exist. Faults seen in the code:
- `optimizer.py` tunes settings on the whole history, then `main.py` tests on that same history.
- The tuned win and loss levels are never used: features are made before tuning and not made again.
- The four "on-chain" signals are made from price and volume. The code warns about it; the README doesn't mention it.
- Trades fill at the same closing price that triggers them.

Partial replay on the saved Bitcoin prices, 2017-10-13 to 2026-12-20, default settings, with the tuner, market-mood model and LightGBM off (the last two aren't installed): it bought once, 2.2% of the money, and never traded again. 1.0% a year, against 25.8% for holding. The full version may differ, and the README's ~1,000% wasn't reproduced.

## Current version (`main`)
- 90 Python tests and 15 Swift tests pass; `argus check` passes and catches the planted leak.
- 66 results (six strategies, 11 assets): 20 beat holding on return for risk, 10 on money made. 3 beat 95% of random timings, 1 beats 99%. Luck alone gives about 3.
- Tickers are fixed at 11, one at a time. No portfolio, no amount of money.
- Prices come only from Yahoo, and trading costs are guesses.

## If there is a restart
| Keep | Leave behind |
| --- | --- |
| `prices.py` (its checks), `walk.py`, `lookahead.py`, `luck.py`, their tests, `CHECKS.md` | The forest, best-strategy picks, `spike/`, the February code |

The Swift app depends on the answer to what Argus is for.
