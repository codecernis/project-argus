# Is the advisor just a wrapper? Three agents, 2026-12-23

Kyle asked "Is this essentially a Sonnet wrapper?", then for agents to find what would make it more. One gathered outside evidence (Sonnet), one looked for what only Argus could do (Opus), one argued against building it (Opus). **Claude's recommendation is below. Kyle hasn't decided.**

## Answer
As drafted, mostly yes. A chat with web search already does the opinion, with better news than Yahoo's. What a chat does badly is remember, repeat the same sums, and know what Kyle holds.

**Recommended purpose: Argus remembers why you bought, and tells you whether it's still true.**

## All three said drop
| Part of the draft | Why |
| --- | --- |
| Buy range and entry | No edge. Buying inside it, averaged over ten funds, was 0.3 points worse than any day over 3 and 12 months. From above the range, SPY didn't come back to it within a year 36% of the time |
| Best strategy for a ticker | 3 of today's 66 results beat 95% of random timings, 1 beats 99%. That's luck. The pokedex stays as a reference |
| Suggested tickers | Models lean to tech and large companies, and suggestions push towards buying more |

Two of the three would also drop analyst counts and stop leading with the verdict. The critic found that step 3 checks claims against figures step 2 had already seen, so those ticks prove little.

## What to build on
1. **The buying note.** Before any opinion is shown, Kyle writes why, and what would make them sell. It's dated and can't be quietly reworded.
2. **What it does to the whole pot,** at three sizes: yearly swings and worst past fall. On a made-up 60% SPY, 40% QQQ pot (20.1%, 53.8%), adding 20% gold gives 16.8% and 43.4%; adding 20% emerging markets gives 20.9% and 54.9%.
3. **Is this fall odd?** Splits a fall into the market's part and its own. Last 63 days: QQQ fell 9.3%, about 7.6 of it with the market. Silver fell 37.6%, about 9.6 with the market. It works for share funds, not for gold or silver.
4. **Has anything changed?** Sonnet checks new facts against Kyle's own reasons. Needs a better source than Yahoo's headlines.
5. **A diary, not a score.** What was bought and passed on, beside SPY. Telling a 60% hit rate from a coin flip takes about 194 independent verdicts, so it can't grade the advisor.

The opinion stays, blunt voice included, but last, and it argues against Kyle's own reason.

## Evidence, read at the source page (abstracts)
- [Most active fifth of households earned 10.0% a year after costs, the average one 15.3%](https://faculty.haas.berkeley.edu/odean/papers/returns/returns.html).
- [Robinhood users' most-bought stocks returned 4.7% less than expected over the next 20 days](https://ideas.repec.org/a/bla/jfinan/v77y2022i6p3141-3190.html).
- [55.2% of US stocks did worse than Treasury bills, 1991 to 2020](https://wpcarey.asu.edu/department-finance/faculty-research/do-stocks-outperform-treasury-bills).
- [In a lab, automatic sell orders cut the habit of holding losers. Reminders of the plan didn't](https://ideas.repec.org/a/oup/rfinst/v30y2017i6p2110-2129..html). **This counts against idea 1:** a note that only reminds may change nothing.
- Two papers the agent read and Claude confirmed exist but didn't check in detail: [model bias](https://arxiv.org/abs/2507.20957), [daily forecasts no better than chance](https://arxiv.org/abs/2612.04972).

## Weak spots
- Nobody has tested a tool like this on beginners, and no trial of investment journals was found.
- Similar "thesis tracker" apps exist, so the idea isn't new.
- It's empty until Kyle holds something and writes notes.
- All the price tests used the 11 saved assets. No single companies.
- Claude rebuilt the figures above separately. The product agent had given silver's fall as 47%; it had mixed up two kinds of percentage.

## Test before building
A throwaway script and two or three real holdings, or things Kyle is truly considering. Kyle writes the note, asks plain Claude, then sees ideas 2 and 3. **If the sheet changes nothing they'd do that plain Claude hadn't, stop.**
