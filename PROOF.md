# Proof

Step 1 of 3, the engine. Checked on 2026-12-21.

| Claim | Evidence |
|---|---|
| The tests pass | `uv run python -m unittest`: 67 tests, OK, about 5 s |
| Identical prices give identical results | `argus run` twice on real prices: all 12 files identical apart from the run time |
| No strategy sees the future | `argus check` passes both on SPY, SLV and Bitcoin, and catches the planted leak. The tests also catch a quieter leak on 8 price histories |
| Holding matches last open / first open | On made-up prices, `test_holding_matches_the_opens`. The prototype did it on all 11 real assets, and the engine's holding matches the prototype's to 0.002% |
| Matches the prototype | Every balance of moving average cross and holding, on all 11 assets, within 0.002% |
| Bad downloads are refused | One test per kind, in `tests/test_prices.py` |
| Today's unfinished day is left out | A real refresh at 10:33 New York time on Monday 21 December saved funds up to Friday the 18th |
| No network keeps the last good prices | Yahoo blocked: exit 1, one plain message, results still run |
| Fast enough | Real refresh 4 s, run 3 s, check 2 s, with two strategies |

## Not shown yet

- Whether Yahoo's prices are right. They haven't been compared with a second source.
- Whether the trading costs are realistic. They're guesses.
- The forest's running time, the luck check and the app. Those are steps 2 and 3.
- [ ] Kyle: look over step 1.
