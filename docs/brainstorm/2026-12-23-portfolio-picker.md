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

## Refined the same day: an advisor
> I think it boils down to a system that recommends and is an advisor. If I select NVDA and install historical data and news, its stored temporarily and will tell me; Yea Jensen kinda cooked the whole AI market up, I don't really recommend it but here are what others are saying... And if you do decide to buy, here is the min and max, here is the entry, here is the bull and bear case, here is the strategy. According to what you have now, its not really advisable but hey you do you, keep an eye on these things

So: Kyle picks a ticker, and it gives an opinion in a blunt, friendly voice, then what others say, then a plan if they buy anyway, judged against what they already hold.

## What's there to build on
- `yfinance` 1.9.0, already installed, has calls for news, analyst price targets, upgrades and downgrades, and earnings dates. Seen in its code; not called, so what they return is unknown.
- Ticker search and quotes for any Yahoo ticker: `~/developer/project/hermes-2027/markets/`.
- Hermes with `qwen3.5:9b` runs on the Mac. It was tested on logging and lookups, never on weighing up news.

## Claude's proposals, not confirmed by Kyle
- Code works out every number; the model only writes the opinion, and names its sources.
- A looked-up ticker is dropped later unless it's added to the portfolio.
- "Min and max" read as the price range to buy in. It could mean the amount of money.
- Keep each verdict with its date and price, to check later whether the advisor was any good.

## Open
- Who writes the opinion: Claude, or the model on the Mac. Asked on 2026-12-23.
