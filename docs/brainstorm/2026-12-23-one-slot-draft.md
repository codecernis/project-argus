# Draft 2: one slot, one rule, one crisis

**Replaced later on 2026-12-23 by [the portfolio picker](2026-12-23-portfolio-picker.md).** Kept for its findings.

Status: **on hold. A second review found it drifted from the vision; Kyle is choosing between this and a small portfolio version (see the end).** Not approved, nothing built. A throwaway page to answer one question before six slots are built: **is the loop fun, and does it teach you to build a rule?**

## Why
Kyle set two objectives on 2026-12-23: teach the player to build a strategy, and make learning to invest fun. Where they meet is this loop:

**set your rule → guess how it does → face the crisis and recovery → see what your rule did → change one thing, go again**

Kyle asked for this draft after seeing the loop. They have not confirmed the details below; those are Claude's proposals.

## The rule: two dials
> Sell when SPY is down **20%** from its high. Buy back when it's up **20%** from its low.

- Sell dial: 5, 10, 15, 20%. Buy-back dial: 5, 10, 15, 20, 25, 30%. That makes 24 rules. Both start at 20%.
- All in or all out. Out means cash earning interest.
- The rule watches, and the chart shows, SPY with dividends added back, not the bare price. This matters: on the bare price some results change.
- Decided at one day's close, traded at the next, 0.05% cost per trade. No cost for the first buy.
- "High" is the highest close since it last bought, counting from the day it traded (or since the start). "Low" is the lowest close since it last sold, counted the same way.

## The two goals, shown from the first screen
1. **Don't fall more than 20%** from your highest point.
2. **Don't trail SPY:** end no more than 2 points behind simply holding it.

Meet both and the rule holds up. The second goal is there because sitting in cash would pass the first every time. Both numbers are fixed for this test.

## The screens
**1. Set and guess**
```
SPY                                   v1
Sell when down      ○──○──○──●   20%
Buy back when up    ○──○──○──●──○──○  20%

Goals:  fall 20% at most  ·  don't trail SPY

[Holds up]  [Falls too far]  [Trails SPY]
            Stretch 1 of 5
```
If it does both, either of those guesses is right.

**2. Watch** (about 15 seconds, with a skip). Your line and SPY draw themselves from 100. No name or dates yet. A dot marks each sale and each buy-back.

**3. What your rule did** (real result for 20/20 in 2020)
```
Covid crash, 2020        You guessed: Holds up ✗

✗ Fell 27%        (SPY fell 34%)
✗ Made 26%        (SPY made 32%)

Sold 13 Mar → bought back 9 Apr, 4% higher

                          [ Change my rule ]
```
It shows the facts and doesn't name the guilty dial. **You decide which one to change; that is the lesson.** If the rule held up, the button says "Next". If it never sold: "Your rule never sold. SPY's deepest fall was 13%."

**4. Change one dial, or keep it.** One change per stretch, saved as v2. Every stretch already faced is run again, so you see what the change cost. Then on to the next stretch with a new guess.
```
        2020   2015-16
v1       ✗       ✓
v2       ✓       ✗
```
**5. After five:** the full grid of your versions, how many stretches held up **first time**, and how many guesses were right. Reruns don't score, because by then you know the answer. Last line: "None of the 24 rules holds up in all five."

## The five stretches
Each includes the calm before, the fall and the recovery. Two are mild on purpose: a rule that sells too easily pays for it there. Played in this order, once:

| Stretch | Dates | SPY's worst fall | SPY ended | Rules that hold up |
| --- | --- | --- | --- | --- |
| 1. 2020 | 2019-08-19 to 2020-12-31 | 34% | +32% | 11 of 24 |
| 2. 2015-16 | 2014-11-20 to 2016-12-30 | 13% | +14% | 12 of 24 |
| 3. 2008 | 2007-04-09 to 2012-08-31 | 55% | +9% | 3 of 24 |
| 4. 2018 | 2018-03-20 to 2019-10-31 | 19% | +15% | 7 of 24 |
| 5. 2022 | 2021-07-01 to 2024-01-31 | 24% | +17% | 1 of 24 |

## Checked: every fix has a price
Moving only the sell dial from 20% to 10%, with buy-back at 20%:

| | 2020 | 2015-16 | 2008 | 2018 | 2022 |
| --- | --- | --- | --- | --- | --- |
| 20/20 | both | holds | too far (34%) | holds | both |
| 10/20 | holds | trails | holds (fell 17%) | trails | holds |

A second script, written from scratch by a reviewer, matched these results ([one_slot.py](checks/one_slot.py), which tries all 36 rules of the first draft). No rule holds up in all five, and that stayed true with other limits, margins and start dates. **10/20 is not a secret answer:** it manages three, but in 2022 it beat SPY by only 0.7 points, so the page must not call it the best rule.

## What the reviews changed
| Found | Change |
| --- | --- |
| "Sell half failed / buy-back half failed" often blamed the wrong dial (two reviewers) | Labels removed. The page shows the trades and you decide |
| You could twiddle dials until every box was ticked | One change per stretch; only first attempts score |
| The 20% limit wasn't shown before you guessed | Both goals are on screen 1 |
| Selling at 25% or 30% breaks the 20% goal whenever it sells | Those settings are gone |
| Four guess buttons were confusing | Three |
| No screen for a rule that passed or never sold | Added |
| The sums didn't say whether dividends count | Stated above |
| A second run is a memory test | One run only; no shuffling |

## Weak spots left
- **2008 and 2022 are very hard.** Nearly every rule breaks, so the guess there is mostly about how it breaks.
- **Selling at 20% can't pass a deep fall,** because it sells after the damage. I kept it as the starting setting so the first crash teaches that. It may feel like a trap.
- Five stretches of one ticker can't prove a rule is good. This tests the loop, not the strategy.
- Kyle may recognise 2020 from its shape.

## Ways to build it
| Way | For | Against |
| --- | --- | --- |
| **A. One slot, new throwaway page (Claude's pick)** | Cheapest way to find out whether the loop is fun | Not yet a portfolio |
| B. All six slots straight away | Closest to the vision | If it misses, we won't know which part did |
| C. Into the real app | Nothing thrown away | Slow, and the idea is unproven |

If A works, the next step is six slots, each with its own rule.

## Not in this version
More tickers, position sizes, six slots, points, a money goal, moving averages, made-up crises, replays, saving between days.

## For the builder
- New files only: `spike/slot.html`, `spike/slot-engine.js`, `spike/slot.test.js`, `spike/make_slot_data.py`. Leave the other pages alone. Output is `spike/slot.json`, added to `.gitignore`.
- Prices: newest folder in `~/Library/Application Support/Argus/prices/` holding `SPY.csv`. Daily return is (`Close` + `Dividends`) / previous `Close` - 1, as in `make_team_data.py`. Cash interest: `cash` in `spike/data.json`.
- News on screen 3: at most one line from `EVENTS` in `spike/app.js`. The 2018 stretch has none, so leave the line out there.
- Few words: screen 3 stays under 40.
- Test on port 8766. No downloads, merge or push.

## Done means
- The sums match a separate Python rebuild for all 24 rules on all five stretches.
- Played through on screen, all five stretches, light and dark.
- Kyle plays it and answers: Did you want another go? Can you say why your last rule failed? Did you change a dial for a reason?

## Second review, 2026-12-23
A game designer and an educator (Sonnet), then an Opus critic who judged the draft and both reports.

**Verdict: it drifted.** The agreed vision is a handpicked portfolio with strategies slotted in. This draft has one fixed ticker and two dials: no picking, no portfolio, no "which slot broke". Ask Kyle to point at one:
- **A:** this draft, two dials on SPY.
- **B:** a small portfolio, a few slots with Kyle's tickers and a strategy in each. **Claude's pick:** B, with A's "change the rule" screen opening from the slot that broke.

**Take, whichever wins**
- Guess after changing something ("will v2 hold up?"), not before the first stretch, when there is nothing to go on. Kyle liked a loop that guessed first, so tell them.
- After a change, replay the same crisis with the new line over the faded old one.
- Draw the level where the rule will act, so there's something to watch for.
- Say when the damage came: "Fell 27% before you sold", only when true.
- Grid cells say Fell, Trailed or Both, not a cross. A rule that never traded says "Not tested", not a tick.
- Nothing preset: the player sets the rule.
- No "held up" total. Leaving 20/20 alone passes 2 of 5, only 10/20 beats that, and 18 of the 34 passes are rules that never traded.

**Skipped:** live dials at the end (invites hunting for the answer), a before-and-after test (too formal for one player), cutting 2015-16 (all 12 rules selling at 5% or 10% fail there, so it charges for the obvious 2020 fix).

**Still a risk:** in a simulation by the critic, a player making sensible one-notch fixes passed 1 of 5, worse than never touching the dials. The loop could teach luck. Kyle has also seen the 10/20 results, so their own play of A is less of a test.
