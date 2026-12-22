# The portfolio picker: Kyle's direction, 2026-12-23

**Now written up as [a design](../superpowers/specs/2026-12-23-argus-advisor-design.md), waiting on Kyle's approval.** These are the notes behind it.

**This is the current direction.** It replaces [the crisis-by-crisis vision](HANDOVER.md) and [the one-slot draft](2026-12-23-one-slot-draft.md). Nothing approved to build.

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
- "Min and max" read as the price range to buy in. It could mean the amount of money.
- Keep each verdict with its date and price, to check later whether the advisor was any good.

## Two models: Kyle, 2026-12-23
> I think this is a gateway for Hermes honestly, it runs the Qwen model for data then it scrapes the facts into a .MD/JSON etc basically gives a full history of whatever, and a frontier model like Sonnet/Opus will recommend it. Its a router

This settles who writes the opinion: Sonnet or Opus, from facts Qwen has collected on the Mac.

Claude's proposals on top, not confirmed:
- Prices, ranges and dates come from code, never through Qwen. Qwen only turns news into short facts, each with its link, date and the original words.

## Ways to build it
| Way | For | Against |
| --- | --- | --- |
| **A. A facts file in the middle (Claude's pick).** Argus gathers, Qwen adds news facts, Claude reads the file and writes the verdict, the Argus app shows it | Each step can be checked and swapped; Hermes can read the same files later | Most parts to build |
| B. Hermes in charge. You ask in chat, and it calls the tools and Claude | No new screens | Qwen decides what to fetch and when to ask Claude, which is untested; portfolios are hard to see in chat |
| C. Claude only, no Qwen | Simplest, one less place for mistakes | No free daily history; more use of Claude |

**Kyle picked A, the Argus app, on 2026-12-23.**

## Storage: Kyle, 2026-12-23
> If its a one-off session then it deletes the information, if I want to keep it then it stores the information and date into a cheap and small file, if I want to compare then it maintains full context?

| Mode | On disk |
| --- | --- |
| One-off | Everything deleted when the session ends. Claude proposes keeping one line: ticker, date, price, verdict |
| Keep | One small dated facts file, with the original words and links. Prices deleted and fetched again when needed |
| Compare | Facts files of the tickers being compared, with prices fetched again for the session, then deleted |

Measured on 2026-12-23: 11 tickers take 6.1 MB a price copy and 12 MB of results. That's about 0.55 MB and 1.1 MB a ticker. The engine keeps ten price copies (`KEEP` in `prices.py`), so a ticker grows to about 6.7 MB. Portfolio tickers should keep one or two copies. This replaces the earlier proposal to keep every facts file.

## End game, not the first version
> Long term scalability here, eventually I think the end game is to run four max finds and one last model to consolidate

> each finder for each ticker is what I have in mind

So: up to four tickers at once, one finder on each, and a last model that compares them. This is Compare mode with the finders filled in. Claude's proposals:
- Every finder does the same job over the same dates and writes the same kind of facts file, so the comparison is fair.
- The last model reads the four files and Kyle's holdings. It says which it would look at first and why, and may say none of them.
- One story that hits several tickers counts once, and is shown as a shared risk.
- The finders take turns on one loaded copy of Qwen. Running them at the same time is untested.
- The first version does one ticker. The same finder then runs up to four times.

## The full loop: Kyle, 2026-12-23
> yes and the upfront model will recommend a strategy with some handpicked tickers and then the four models run to verify and get back with the facts

1. **Suggest.** Sonnet or Opus proposes a strategy and up to four tickers.
2. **Verify.** One Qwen finder per ticker gets the facts.
3. **Decide.** The frontier model reads the facts and Kyle's holdings and gives a verdict.

Claude's proposals:
- Each suggestion comes with two or three claims that can be checked. Finders mark each one backed up, contradicted or not found, with the source. Code checks claims about prices and the strategy.
- The last step may drop its own suggestions, and shows which claims failed.
- Kyle can skip step 1 and type in tickers.
- A model picking from memory favours famous past winners and may be out of date. The screen says so.
- Build order: one ticker Kyle picks; the portfolio; up to four compared; suggestions last.

## The news test
Fetch about ten NVDA news items (headline, summary, link) from Yahoo with the installed `yfinance`. Give `qwen3.5:9b` six claims written after reading them: two backed up, two contradicted, two not mentioned. Throwaway, kept out of the repo, news deleted afterwards.
- Pass: all six marked correctly, each with the right link.
- Fail: Claude reads the news directly, and Qwen is dropped.
- Then the written design.

**Result, 2026-12-23: failed.** Same six claims five times, order shuffled after the first, temperature 0. All six right in 2 of 5 runs; 25 of 30 answers right.

| Claims | Right |
| --- | --- |
| Backed up | 10 of 10 |
| Not mentioned | 10 of 10 |
| Contradicted | 5 of 10 |

- Four of the five misses said "not found" when the news said the opposite; the fifth cited the wrong item. One right answer came with a quote that wasn't in the news.
- About 9 to 13 seconds for six claims.
- **Yahoo's news is thin.** All ten items were from one six-hour stretch of 22 December, four were videos, and each was a headline and a sentence or two. Nothing on sales or profits.
- Only one ticker, one day and one prompt. Checking one claim at a time wasn't tried.

**Kyle, 2026-12-23: "Yes, use Sonnet".** Sonnet then took the same test on the same ten items: 30 of 30, and 30 of 30 on six new claims.

**How it will work:** code saves the headlines and links, which needs no AI. Sonnet checks the claims, one call per ticker, seeing only public news. The last model alone sees holdings.

## Open
- How Argus calls Claude (his plan or a paid key), and what it costs: not checked.
- A better source than Yahoo's headlines, such as company filings.
