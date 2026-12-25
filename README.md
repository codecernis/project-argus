# Project Argus

Search for anything with a price. Argus tests five simple trading strategies on its history, without letting any of them peek at the future, and tells you whether you'd have been better off doing nothing. Usually, yes.

![Bitcoin this year with all five strategies drawn over it, and beside it a panel with the best two in green, the worst two in red, a search and a list](docs/bitcoin.png)

No live trading. No advice. Mostly humility.

## What Is This

A walk-forward engine with a small Mac app on top. "Walk-forward" means each strategy:

1. learns from the past two years, picking whichever of its settings did best,
2. trades the next three months with that setting, on prices it has never seen,
3. rolls forward and does it again, until today.

Only step 2 counts. That's the difference between a test and a brag.

It works on anything [Yahoo Finance](https://finance.yahoo.com) has at least five years of daily prices for: shares (`NVDA`), foreign shares (`1155.KL`), funds (`GLD`), crypto (`BTC-USD`), futures (`GC=F`), currencies (`EURUSD=X`) and indexes (`^GSPC`).

This is the fifth Argus. The first was a Bitcoin bot with a Random Forest and big dreams. With its cheating fixed, the forest beat holding on 2 tickers of 8 and was most of the wait, so it has been let go.

## Using It

1. **Search** by name or ticker, once Argus has finished being dry about 1929. The menus in the bar pick an exchange and a type: shares, funds, commodities, crypto, currencies or indexes. The last few you tested are underneath.
2. **Click one.** The first time takes a few seconds. After that it opens at once.
3. **Scroll down.** Under a short chart, the page answers plain questions: what is it, is the business healthy, is it expensive, how rough is the ride, does it pay you, what's coming, and what's it doing lately. Say how long you might hold it, and the questions that matter most move to the top. Press the **?** beside a number for what it means.
4. **Press *Strategies*,** top right. The page moves over for a panel: the best two this year in green, the worst two in red, then all five against just holding. Search by name, by numbers, or both: `breakout`, `>20%`, `20<` (also more than 20), `drop<30`, `>holding`. Choose one to see what it does, when it struggles and where the idea comes from.
5. **Pick a date range** above the chart: this year, 1 year, 5 years or everything. The worst drop and the swing follow it. **Full chart** makes it fill the window, and Escape puts it back.

Each strategy starts two years after the price does, because it needs those to learn from. It starts with exactly one share's worth, so if its line ends above the price, it made more than holding.

## The Strategies

| Strategy | The idea | Better for the risk* | Probably not luck |
| --- | --- | --- | --- |
| Steady risk | Hold less when prices get wild | 10 of 11 | 3 |
| Moving average cross | Hold while the short average is above the long one | 6 of 11 | 1 |
| Momentum | What went up keeps going up, until it doesn't | 4 of 11 | 1 |
| Breakout | Buy new highs, sell new lows | 2 of 11 | 2 |
| Buy the dip | Wait for a crash. Buy it. Regret it | 1 of 11 | 1 |

<sub>*On return for risk, not on money made, and only if it made any. Over 11 tickers up to 21 December 2026.</sub>

Before you quit your job: "probably not luck" means it beat 95% of 1,000 copies of itself with the timing shuffled. That happened in 8 of 55 results. Luck alone would give about 3, and three of the 11 tickers are more or less the same American shares, so they tend to win together.

## Why You Can (Mostly) Trust It

- **It can't see the future.** `argus check` hides the future one day at a time, then scrambles it, and makes sure no decision from the last two years changes. It also plants a cheat, to prove the check works. A strategy that reads the price files itself could still fool it, so don't write one.
- **It decides at the close and trades at the next open,** because you can't buy at a price you've only just seen.
- **It pays costs and collects dividends.**
- **It doesn't trust Yahoo.** Impossible prices, missing days and history that quietly changed are dropped, or pointed out above the chart.
- **It keeps the losers.** Hiding them is how backtests lie. The app counts how many combinations you've tried, because if you try enough of them, something always wins.

What it can't do:

- **Know your real costs.** They're guesses: 0.03% a trade for funds, 0.05% for shares, 0.15% for crypto.
- **Earn interest on cash.** Strategies that sit in cash look a bit worse than they should.
- **Check Yahoo against anyone else.** That goes for sales, profit, debt and dividends too.
- **Handle futures properly.** `GC=F` jumps whenever one contract hands over to the next. For commodities, use a fund such as `GLD`.
- **Forgive hindsight.** You picked NVDA knowing how it turned out.

## Build It

You need an Apple silicon Mac on macOS 15 or newer, Python 3.14, [uv](https://docs.astral.sh/uv/) and Apple's Command Line Tools. Not Xcode. Nobody should need Xcode.

```bash
scripts/build-app --install
```

The app runs the Python engine from this folder, so if you move the folder, build it again.

## Add Your Own Strategy

```bash
uv run argus new "My Genius Idea"
```

That writes one file in `strategies/`. Edit it, run `uv run argus check`, then test a ticker again. There's nothing else to change.

## Working On It

| Command | Does |
| --- | --- |
| `uv run argus run NVDA GLD` | Tests every strategy on each ticker |
| `uv run argus search maybank` | Finds a ticker. `--exchange` and `--type` narrow it |
| `uv run argus list` | Lists what's been tested |
| `uv run argus remove NVDA` | Forgets a ticker |
| `uv run argus check` | Checks that no strategy sees the future |
| `scripts/test` | Runs the Python and Swift tests |
| `scripts/build-app` | Builds the app into `dist/` |

- `src/argus/` is the engine (Python). `app/` is the window (SwiftUI). Results pass between them as files in `~/Library/Application Support/Argus/tickers/`, and searches through `argus serve`, which runs while the app is open.
- [Engine design](docs/superpowers/specs/2026-12-23-walk-forward-design.md) · [Window design](docs/superpowers/specs/2026-12-23-search-and-price-design.md) · [Opening design](docs/superpowers/specs/2026-12-25-dry-opening-design.md) · [Status](docs/STATUS.md) · [Proof](PROOF.md) · [Decisions](DECISIONS.md) · [Checks](CHECKS.md) · [Ideas](IDEAS.md)

## Why "Argus"

I name my projects after Greek mythology. Argus was a giant with a hundred eyes who never fully slept, which is also a fair description of people who trade Bitcoin. When he died, his eyes ended up on the peacock's tail.

## Disclaimer

This is for research and entertainment. It is emphatically not financial advice, and past performance is not a promise of anything, especially here.

## Licence

[MIT](LICENSE)
