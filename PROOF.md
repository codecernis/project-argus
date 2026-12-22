# Proof

Evidence for each "Done means" item in the [design](docs/superpowers/specs/2026-12-23-walk-forward-design.md), gathered on 23 December 2026. Tests run with `scripts/test`: 8 Python files and the Swift tests, all passing.

| Done means | Evidence |
|---|---|
| Same prices, same results | 11 real tickers run twice in separate folders: every file identical. `test_same_prices_same_file` |
| No strategy sees the future, and a planted cheat is caught | `argus check` on SPY, 1155.KL, BTC-USD, CL=F, EURUSD=X and M&M.NS: "No peeking found in the last two years… and the planted cheat was caught." The forest can't run on EURUSD=X, which has no volume, and the check says so |
| Every kind of ticker runs | Live from Yahoo: SPY and GLD (funds), NVDA (share), 1155.KL and M&M.NS (foreign shares), VFIAX (mutual fund), BTC-USD (crypto), GC=F and CL=F (futures), EURUSD=X (currency), ^GSPC (index) |
| Too little history, a wrong ticker and no network each give one plain sentence | Live: "ARM needs 5 years of daily prices, and has 3.2." and "Yahoo has no daily prices for NOTATICKER…". No network is tested with a made-up failure: `test_no_network_and_no_copy`, `test_no_network_uses_the_saved_copy` |
| A strategy is one new file | `test_new_writes_one_file_that_works_at_once` |
| The numbers match a separate rebuild | An agent rebuilt the engine from the design alone, without reading the code. Five strategies and holding on 11 tickers: money within 0.00001%, scores to 14 decimals, same settings, trades and verdicts. The two differences it found: 12 fake prices in M&M.NS (since removed; the engine now gets its corrected figures), and a trade on the very last day, which is left out on purpose because nothing after it can be scored. The verdict rule changed afterwards, which moved one verdict and no numbers |
| The app was looked at | Pictures of the app's own window with real results for all 11 tickers, plus UVXY: wide, narrow, empty, running and an error |

Also done:

- A second agent tried to break it and reported 20 faults. The real ones are fixed, each with a test in `tests/test_outside.py` unless [CHECKS.md](CHECKS.md) says otherwise.
- The app's own code was run against the real engine without its window: test GLD, a wrong ticker, stop SPY halfway, remove GLD. All did what they should, and Stop left nothing running.

## What this doesn't show

- **That any strategy will make money.** 9 of 63 results beat 95% of random timings. Luck alone would give about 3, and SPY, VFIAX and ^GSPC are nearly the same thing.
- **That Yahoo's prices are right.** Nothing was compared with a second source.
- **That the forest's numbers are right.** The rebuild didn't cover it. It gave the same answers as the last version's code on made-up prices.
- **That every cheat is caught.** The check misses a strategy that reads the price files itself, or one that bets on something that didn't happen in the last two years.
- **A perfectly fair start.** In the first five quarters or so, slow settings such as 252 days have too little history and are picked less often than they should be. On short histories the luck score is also slightly generous: on made-up prices with nothing to find, steady risk passed 8% of the time, not 5%.

## Only Kyle can tick these

- [ ] Type a ticker in the real window, press Return, and watch it finish.
- [ ] Press Stop halfway through one.
- [ ] Remove a ticker from the list.
- [ ] Shrink the window as small as it goes and check nothing is cut off.
