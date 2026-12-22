# Argus as hidden history: the idea so far

**Replaced on 2026-12-23 by [the handover](HANDOVER.md).** Kept for its research.

Status: **brainstorm, not an approved design.** Nothing here is built. Written 2026-12-22 on `brainstorm/next`.

## Purpose

Argus teaches a beginner to prepare for a crisis they can't see coming, by living through real market history with simple strategies they chose.

It promises to show how strategies behave and whether you stick to a plan. It doesn't promise to make you good at trading: we found no evidence that simulators do.

## What Kyle said

- Today's Argus isn't what he had in mind. He asked for a research app, not a game, that gives him the way of working he loved in Epic Seven: fitting a build to a need.
- The portfolio is the build. He wants to prepare it for a crisis.
- Simple, disciplined strategies that are easy to keep in mind, from 5 to 10 reputable sources, settings left alone for now.
- He wants to see where each strategy failed and why, with notable events.
- History since the start of modern trading. He has no real trading experience and wants to learn.
- Also wanted: ticker search and download, a summary and key events per ticker, update-all, bulk delete, and pokedex-style pages for strategies and tickers.
- Challenge him. Purpose before shape, walk through it before approving, define the key word.

## One run

1. **Set up.** New York, year hidden, $50,000. Choose the biggest fall from the peak you could live with, up to three strategies, and a share in cash. Write what you'll do if you're down 10%, and why.
2. **Live through 10 years,** a quarter at a time. The strategies trade by their own rules.
3. **Pause** when the portfolio is down 10% from its peak, and again at each further 10%. Keeping the plan is the default. Changing it needs a reason.
4. **Reveal.** Real dates and events, then the review.

```text
REVIEW                                  It was 19xx to 19xx
Loss limit 20%      worst fall 23%      MISSED
Growth goal         cash + 2% a year    MET

                    Worst fall   Money   Where it failed, and why
Your run            ..           ..
Changed nothing     ..           ..
Plain mix, same     ..           ..      did the rules help, or did
  amount in shares                       you just own less?

Your starting plan, decade by decade:  o o x o x o   (one dot each)
Could any mix have passed this one?    yes / no
```

## Rules the evidence forced

| Rule | Why |
|---|---|
| A growth goal beside the loss limit: cash + 2% a year | All cash never breaks a loss limit. It would have beaten holding shares in 95% of 10-year runs at a 20% limit |
| A plain mix with the same amount in shares beside every result | The 50/200 average had a smaller worst fall than holding in 84% of runs, but only 55% against a plain mix |
| Count separate decades, never a percentage of start dates | About 98 years of prices is about 10 separate decades |
| Pause again at each further 10% | Otherwise 1929 to 1932 can pause just once |
| Say when no mix could have passed | At limits of 20% or more, no mix passed in 12% of runs. Runs starting in the 1960s nearly always failed |
| Never grade one run alone | One run is mostly luck |
| No streaks, badges, daily prompts or score for money made | They encourage more trading, and Kyle has gone off them |

## Does one mix always win?

No. 121 mixes of five strategies and cash, 647 overlapping 10-year runs starting 1963 to 2016:

| Loss limit | Best mix | Passed | Typical mix passed |
|---|---|---|---|
| 10% | three tied, each 75% cash | 44% | 0% |
| 15% | 60/40 25, 10-month 25, cash 50 | 55% | 11% |
| 20% | 60/40 25, 10-month 25, dip 25, cash 25 | 70% | 31% |
| 25% | 60/40 25, 10-month 50, dip 25 | 77% | 52% |
| 30% | 10-month 75, dip 25 | 79% | 61% |

The best mix changes with the limit, and it's nearly always a blend. Two warnings: many mixes score close to the best, and from 1980 on, the best mixes at 25% and 30% pass nearly every time, so those runs may be too easy.

Rough: shares are the S&P 500 plus a flat 3% a year for dividends, bonds are worked out from the 10-year yield, 60/40 is reset daily, and there's no tax. Script: `checks/mixes.py`.

## Starter strategies

| Strategy | Rule | Fails when |
|---|---|---|
| Buy and hold | Buy, never sell | Every crash, in full |
| 60/40 | 60% shares, 40% bonds, reset yearly | Both fall together, as in 2022 |
| 10-month average | In shares while the month ends above its 10-month average, otherwise cash | Choppy markets, and crashes that are over quickly |
| Steady risk | Hold less when prices get wild | Sudden crashes from calm, then fast rebounds |
| Buy the dip | Buy after a sharp fall, sell on recovery | Long slides |

- The permanent portfolio (shares, bonds, gold, cash) joins when gold does.
- Set aside: moving average cross, momentum and breakout (they fail much like the 10-month average) and the forest (can't be kept in mind). They'd stay in today's catalogue.
- Sources so far: Graham, Perold and Sharpe, Faber, Moreira and Muir, Wilder, Browne. Several were read only as summaries, so each needs opening before its page is written. Buy the dip has no source for its exact rule: label it a folk rule.

## Data

| You can hold | Daily from | Source |
|---|---|---|
| Shares and cash | July 1926 | Kenneth French data library, dividends included |
| Plus bonds | January 1962 | Returns worked out from the Fed's 10-year yield |
| Plus gold | November 2004 | GLD. From 1975 if gold may update monthly |

- **French's data can't be passed on, "including in software that is distributed".** Download it to the Mac; never commit it, even in tests.
- The Fed's download page goes on 1 July 2027, so don't build on it.
- US history flatters buying the dip. Japan's index peaked in December 1989 and got back there in February 2024. Japan is the second market.

## Calls Claude made, for Kyle to overturn

- First version: New York, 1962 onwards, shares, bonds and cash. Without bonds there are too few real choices. 1926 comes later as a shares-and-cash mode.
- Pretend money, in dollars.
- Extend today's Argus instead of starting again.
- Remixed history comes later, if at all. Shuffling breaks the trends some strategies need, so it could only be for practising nerves.

## Roadmap

1. **Throwaway page** to try the run. Stop here if a third run isn't tempting.
2. **The run,** properly built: long history, five strategies, pauses, review.
3. **Strategy pages** with rule, source, and every past failure explained.
4. **Tickers:** search, download, update, delete, summary and events.
5. **Japan,** then Singapore with SGD.

## What Kyle said after playing (2026-12-22)

Two runs, 1970 to 1980 and 2004 to 2014. "Actually quite entertaining."

| He said | What changed |
|---|---|
| Don't end the run at the loss limit, let it play out | It never did end there, but it jumped straight to the results after ten years. Now it plays as a moving line, says when the limit is passed, carries on, and has its own ending. The limit is a line on the chart, not a pass mark |
| Not enough sensitivity in choosing, and not clear | 5% steps, and a live summary of what the split did over every past 10 years |
| Find safe, medium and high risk strategies, and label them | Three added: government bonds, 30/70 and double shares. Labels come from the typical worst fall over 647 ten-year runs: under 15%, 15% to 30%, over 30% |

Also: "steady risk" measured as high risk (typical worst fall 30%), so it's now called "Step back". Double shares borrows money, which the old design ruled out. It's Claude's call, as the clearest high-risk example.

## What the design team changed (2026-12-22)

Kyle asked for game designers, with Opus as advisor, and for their ideas to be built. [Their reports](team/REPORTS.md), [the spec](team/SPEC.md).

- **A need each run:** $60,000 in 3 years, $75,000 in 5, or $125,000 in 10. This replaces "cash plus 2% a year" and the fixed ten years.
- **Lanes** show when each strategy is in shares, bonds or cash. **Pauses** also come halfway and on first reaching the need.
- **The 10-month average is the strongest all-rounder.** Checked by the lead and the advisor. Easy needs made it an automatic win, so the amounts were raised, and its card says it has grown more slowly than holding since 1987. Nothing was handicapped.
- **Broken on purpose:** setup says "About 7 in 10" of start dates, though the rule above says never to use a share of start dates. Separate stretches are too few for the sliders to move. If Kyle only chases that number, hide it until the review.

## Kyle's first run with a need (2026-12-22)

University, Apr 1977 to Apr 1987. Started 30% 10-month average, 35% Step back, 35% Double shares, limit 30%. In Apr 1985, with about $123,000 of the $125,000, changed to all 30/70: "Time to save". Ended with $195,123; worst fall 25.3%.

- **The review judged that change wrongly.** It said only "$38,893 worse off". From about $123,000 (mid-April; the exact day isn't saved) with two years left, 30/70 reached the need from 93% of starts against 84% for staying, and the least it ended with was $104,099 against $75,867. Same rough method as the setup odds.
- **It blames strategies for falls before they were held.** 30/70 was shown falling in 1979-80, five years before Kyle bought it.
- These were easy years: 424 of 425 splits got there. The starting split did both in 0 of 6 separate stretches.
- **Then asked for the best and worst case, with reasons from world events. Built.** The review shows the best split, the best within the limit and the worst, from 69,321 left alone, with what shares did and the news of the time. This reverses the advisor's "no best mix". Each case also shows how that split did from other starts, and the page says news isn't proof of cause.
- The second fault above is fixed: strategies are only judged while held. The first is not.
- Event dates were checked on the web. Recession months came from a summary of Wikipedia's table, because NBER's page refused.
- Not known yet: what Kyle was thinking, or whether the years were recognised.

## Back to the build: the workshop (2026-12-22)

Kyle noticed we'd drifted from Epic Seven: we had built the fight, not the place to gear up for it. Each run started from zero, and the stat sheet had been cut. Kyle chose "workshop first", ahead of the [second round's](team/ROUND2.md) five changes.

- **One saved portfolio**, with every version kept, a note on what each was fixing, and how its runs went.
- **Three slots.** Swap a piece and see what gets better and worse, next to the saved version.
- **A stat sheet:** slow slide, sudden crash, rates jump, choppy years, long rise. Each figure is the average of three past examples, chosen by what shares and bonds did (the rule is in `engine.js`), not by which strategy they suit.
- **The loop:** workshop, hidden run, what broke, back to the workshop.
- **The risk:** tuning for these fifteen examples only prepares you for the past, and the hidden runs draw on the same years. The page says the hidden run is the real test.
- Strategy settings still can't be changed. A run's own changes don't alter the saved portfolio.

## Still unknown

- Whether it's any fun. Only trying it will tell.
- Whether 2 to 5 pauses a run is enough to do.
- Whether Kyle will recognise the years anyway.
- Closest existing app: [Blindfolio](https://blindfolio.app/en), which hides real history and has you pick stocks. An agent read its page; nobody has tried it.

## Evidence

`checks/` holds the scripts. `redteam/` was written by an agent; its headline numbers were rerun separately in `verify.py`. Findings on learning come mostly from summaries of papers.
