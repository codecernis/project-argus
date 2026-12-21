# Project Argus

A Mac app that collects trading strategies like Pokémon, runs each one through up to 32 years of history, and shows you how badly it would have gone. No live trading. No advice. Mostly humility.

![Four strategies compared on SPY, with just holding as the dashed line](docs/compare.png)

## What Is This

Everyone on the internet has a trading strategy. Argus is where I put them to find out which ones work. Each strategy gets a number, a type, a plain description and the same unforgiving test. Tick up to four, press Space, and watch them live through 2008 together.

It used to be a Bitcoin bot with a Random Forest and big dreams. That's now entry No. 007. It does not win.

![The catalogue of seven strategies](docs/strategies.png)

## The Collection

| No. | Strategy | The idea | Beat just holding* |
| --- | --- | --- | --- |
| 001 | Buy and hold | Do nothing, forever | It *is* just holding |
| 002 | Moving average cross | Hold while the short average is above the long one | 6 of 11 assets |
| 003 | Momentum | What went up keeps going up, until it doesn't | 3 of 11 |
| 004 | Breakout | Buy new highs, sell new lows | 3 of 11 |
| 005 | Buy the dip | Wait for a crash. Buy it. Regret it | 0 of 11 |
| 006 | Steady risk | Hold less when prices get wild | 6 of 11 |
| 007 | Argus forest | 200 decision trees vote on it | 2 of 11 |

<sub>*On return for risk, not on money made, on prices up to 18 December 2026 (Bitcoin to the 20th).</sub>

Before you quit your job: I also slid each one's trades to 1,000 other dates and ran them again. Out of 66 results, 4 beat 95% of the shuffled versions. Luck alone would give you about 3.

## Why You Can (Mostly) Trust It

- **It can't see the future.** Each strategy learns from the past two years, trades the next three months, then rolls on. `argus check` hides the future, then rewrites it, and makes sure no decision changes. It also plants a cheat, to prove the check works.
- **It decides at the close and trades at the next open,** because you can't buy at a price you've only just seen.
- **It pays costs and collects dividends.**
- **It refuses bad data.** Missing prices, impossible prices, history that quietly changed. It keeps the last good copy and tells you.
- **It keeps the losers.** Hiding them is how backtests lie.

What it doesn't do: earn interest on cash, know your real trading costs (they're guesses), or check Yahoo's prices against anyone else's.

## The Assets

SPY, QQQ, IWM, EFA, EEM, TLT, GLD, SLV, USO, DBC and Bitcoin. One price a day, from Yahoo.

These are the big names, and I picked them today, knowing they survived. That flatters every result here.

## Build It

You need an Apple silicon Mac on macOS 15 or newer, Python 3.14, [uv](https://docs.astral.sh/uv/) and Apple's Command Line Tools. Not Xcode. Nobody should need Xcode.

```bash
scripts/build-app --install
```

The app runs the Python engine from this folder, so if you move the folder, build it again. The first launch downloads every price and tests every strategy, which takes about a minute. After that it catches up once a day by itself.

## Add Your Own

```bash
uv run argus new "My Genius Idea"
```

That writes one file in `strategies/`. Edit it, run `uv run argus check`, then press **Refresh now** in the app. There's nothing else to change.

## Working On It

| Command | Does |
| --- | --- |
| `uv run argus refresh` | Downloads, checks and saves prices |
| `uv run argus run` | Tests every strategy on every asset |
| `uv run argus check` | Checks that no strategy sees the future |
| `scripts/test` | Runs the Python and Swift tests |
| `scripts/build-app` | Builds the app into `dist/` |

- `src/argus/` is the engine (Python). `app/` is the window (SwiftUI). They only talk through files in `~/Library/Application Support/Argus/`.
- [Design](docs/superpowers/specs/2026-12-21-argus-strategy-pokedex-design.md) · [Status](docs/STATUS.md) · [Proof](PROOF.md) · [Decisions](DECISIONS.md) · [Checks](CHECKS.md)

## Why "Argus"

I name my projects after Greek mythology. Argus was a giant with a hundred eyes who never fully slept, which is also a fair description of people who trade Bitcoin. When he died, his eyes ended up on the peacock's tail. Here, each strategy is an eye. Ninety-three to go.

## Disclaimer

This is for research and entertainment. It is emphatically not financial advice, and past performance is not a promise of anything, especially here.

## Licence

[MIT](LICENSE)
