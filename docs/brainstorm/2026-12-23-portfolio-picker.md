# The portfolio picker: Kyle's direction, 2026-12-23

**This is the current direction.** It replaces [the crisis-by-crisis vision](HANDOVER.md) and [the one-slot draft](2026-12-23-one-slot-draft.md). Not a design yet, nothing approved to build.

## Kyle's words
> We didn't steer too far, it just confirmed what I don't want.
>
> I want a picker for modern stocks with historical data. This engine will search and download for any tickers that are not installed, out of date and up to date. We build a portfolio with X amount of money, and we implement different strategies for each ticker/ETF, and it recommends what to look at with bear and bull cases with the Pokedex of strategies

So games, turns, crises as levels, and guessing are what Kyle doesn't want.

## What today's Argus already has
| Part | Today |
| --- | --- |
| Search and download any ticker | No. Eleven tickers are fixed in `src/argus/assets.py`; the first design ruled out typing in others |
| Out of date and up to date | Partly. Refreshes daily, refuses bad data, keeps the last good copy |
| Portfolio with an amount of money | No. Each strategy is tested on one ticker alone |
| A strategy per ticker | The results exist for every strategy on every ticker; nothing combines them |
| Pokedex of strategies | Yes, seven |
| Bull and bear cases, recommendations | No |

## Known problem
Recommending whichever strategy did best on a ticker would mostly recommend luck: in the README's check, 4 of 66 results beat 95% of shuffled versions, and luck alone would give about 3.

## Open
- What "recommends what to look at" means: asked on 2026-12-23.
