# Build spec: a need, a clock, and a clear view of what the strategies do

Everything is in `/Users/kyle-osx/developer/project/argus-brainstorm/spike`. Throwaway page: plain HTML, CSS, JS, no libraries, no network beyond local files. Match the existing dense style.

| | Builder A | Builder B |
|---|---|---|
| Owns | `engine.js`, new `engine.test.js` | `app.js`, `style.css` |
| Budget (lines added or changed) | 75 + 75 | 170 + 25 |

Neither touches `index.html`, `live.js`, `progress.json`, `data.json`, `make_data.py`, `check.py`, `risk.py`, `serve.py` or `README.md`. `data.json` isn't in git: if you work in a separate worktree, copy it from the folder above. The page won't run until both halves are in. B builds to the contract in section 2 and doesn't edit `engine.js`.

## 1. What is being built

1. **A need.** Each run deals one of three: an amount and a date. The run lasts exactly that long.
2. **Pauses that tell the truth**, with two equal buttons, plus two new pauses: halfway, and the first time he has what he needs.
3. **Lanes** under the chart replacing the table: when each strategy was in shares, bonds or cash.
4. **A review about the need**, saying what each change did. The hindsight "best mix" goes.
5. **An honest note on the 10-month average.**
6. **Pace and keys:** similar running time for every length, Space to play and stop, focus kept, reduced motion.

Double shares stays. The loss limit stays a marker, never an ending.

### The needs

| id | Years | Amount |
|---|---|---|
| `home` | 3 | $60,000 |
| `cafe` | 5 | $75,000 |
| `university` | 10 | $125,000 |

Always $50,000 to start. Measured with separate Python over every month start with enough years after it, splits left alone. These are the reference values for A's tests:

| Reached the need | 3y $60k (731 starts) | 5y $75k (707) | 10y $125k (647) |
|---|---|---|---|
| bonds | 0.4720 | 0.2277 | 0.2226 |
| cautious | 0.5458 | 0.3479 | 0.3338 |
| mix | 0.6895 | 0.5007 | 0.4359 |
| trend | 0.7332 | 0.6054 | 0.5085 |
| dip | 0.3995 | 0.1980 | 0.1314 |
| steady | 0.7606 | 0.6209 | 0.5070 |
| hold | 0.7579 | 0.6393 | 0.5595 |
| double | 0.7100 | 0.6322 | 0.5827 |
| cash | 0.2585 | 0.1018 | 0.0000 |
| cautious .35, trend .30, double .35 | 0.7059 | 0.5898 | 0.5688 |
| that split: typical shortfall when missed | 6314 | 13727 | 33920 |
| that split: least it ended with | 38543 | 45955 | 58386 |
| Starts where no split tried got there | 3% | 18% | 30% |

## 2. The contract between the two files

A plan is unchanged: `{bonds, cautious, mix, trend, dip, steady, hold, double, cash}`, fractions adding to 1. Missing keys count as 0.

**Unchanged:** `RULES`, `load(d)`, `data()`, `change(r, plan, why)`, `plainMix(r)`, `failure(k, start, end)`, `total(pots)`, `worst(path)`.

**Removed:** `YEARS` from the exports (keep it inside for the 10-year risk labels), `goal`, `GOAL`, `decades`.

**New or changed:**

```js
E.NEEDS   // [{id:'home',years:3,amount:60000},{id:'cafe',years:5,amount:75000},{id:'university',years:10,amount:125000}]

E.deal(runs, random = Math.random)      // -> one item of NEEDS
// Count saved runs by run.need (an id). Return a need with the lowest count; break ties with random().
// Runs with no `need` are ignored.

E.starts(years = 10)                    // -> [dayIndex]  first trading day of each month with that many years after it

E.outlook(plan, ask = null)
// Always: { typical, deepest, risk }   exactly as now: falls over every 10-year stretch
// (drop the old `money` and old `least`)
// With ask = { amount, money, years } or { amount, money, days }, also:
//   reach: fraction of starts ending at or above ask.amount
//   short: middle value of (amount - ending) over the starts that missed; null if none missed
//   least: lowest ending money
// `years`: from each of starts(years), ending at that need's date.
// `days`:  from every first trading day of a month i with i + days inside the data, ending at i + days.

E.begin(start, plan, limit, need, money = 50000)   // -> run r
// As now, plus r.need = need, r.years = need.years, r.end = the need's date, r.halfDone = false, r.thereDone = false.

E.advance(r, days = 63)                 // -> 'pause' | 'there' | 'half' | 'quarter' | 'end'

E.untouched(start, plan, need, money = 50000)      // -> r, played to the end with no changes

E.judge(path, limit, amount)            // -> { worst, money, kept, met, pass }
// kept: worst >= -limit.  met: money >= amount.  pass: both.

E.stretches(plan, limit, need)          // replaces decades: back-to-back stretches of need.years from the first day,
// never overlapping -> [{ from, to, worst, money, kept, met, pass }]   from/to are date strings

E.anyMix(start, limit, need)            // -> { tried, met, passed }   three counts. Same quarter-step splits as now. No plans returned.

E.lane(r, k)                            // -> [{ from, to, shares, bonds }]
// Day offsets from r.start, so they line up with r.path. Covers only days strategy k was held, up to today.

E.choices(r)                            // -> [{ day, plan, why, money, fall }]   one per change, in order
// money: ending money with changes 1..n, minus ending money with changes 1..n-1
// fall:  worst fall with 1..n, minus worst fall with 1..n-1 (negative means deeper)
```

## 3. Builder A

**`advance`.** Per day, after `oneDay(r)` and only if `r.day < r.end`, check in this order:
1. Down a further 10% (the existing rule, unchanged): the result is `'pause'`.
2. `!r.thereDone` and value >= `r.need.amount`: set `thereDone`; the result is `'there'`.
3. `!r.halfDone` and `r.day - r.start >= (r.end - r.start) / 2`: set `halfDone`; the result is `'half'`.

Evaluate all three every day so a flag is set even when a higher one wins, then return the first result. So halfway landing on a fall gives one pause, not two. Never pause on the last day. `'there'` fires once, even if he falls back and returns.

**`lane`.** Use `D.held[k][i]` for day `i`. `shares` is that value rounded to the nearest 0.05 (`double` gives 2). `bonds` is `1` for `bonds`, `1 - shares` for `mix` and `cautious`, `0` for the rest. Merge neighbouring equal days: day `i` covers offsets `i-1` to `i`. A change made on day `d` trades at the close of `d+1`, so its plan earns from day `d+2`; before that the earlier plan applies. The first plan is `r.plan`. Skip days where the plan holds none of `k`, so dropping and returning leaves a gap.

**`choices`.** Replay from `r.start` with the first n changes, setting `pending` at each change's day exactly as `change` does. Call it after the run ends. No changes gives `[]`.

**Speed.** `outlook` runs on every slider move. Find month starts once in `load`.

**`engine.test.js`:** plain node with `require('node:assert')`, `require('./engine.js')` (it sets `globalThis.Engine`) and `data.json` from its own folder. Write the tests first. Run with `/Users/kyle-osx/.local/share/mise/installs/node/26/bin/node spike/engine.test.js`; print one line per test. Cover:
1. Every row of the table above: `reach` within 0.002, `short` and `least` within $5, start counts exact.
2. `risk` labels unchanged: bonds and cautious safe; mix, trend and dip medium; steady, hold and double high.
3. For all three needs and 40 spread-out starts, a run played with `advance` ends on the need's date; `half` fires at most once, `there` at most once and only at or above the amount; no pause on the last day.
4. Every path value, `worst` and `peak` from `advance` equals `untouched` for the same split.
5. With three changes on different days, `money` in `choices` sums to the final value minus the untouched final value within a cent, and replaying all changes gives `r.path` exactly.
6. `lane` with no changes covers 0 to today with no gaps or overlaps. After dropping a strategy on day `d`, its last segment ends at offset `d + 1 - r.start`.
7. `deal`: `[]` can return each need; one `home` run never returns `home`; old entries with no `need` don't break it.
8. `outlook` with `days`: all cash, money already at the amount, gives `reach` 1 and `short` null.
9. `stretches` don't overlap.
10. No look-ahead: change every `ret`, `cash` and `held` value after day X in a copy of the data; everything up to X, including pauses, is identical.

## 4. Builder B

Money uses `usd`, percentages `pct`. "Months left" words: move `months` out of `story` to the top level and use it everywhere (24 months or more shows as years).

### 4.1 Setup

Order: need, limit, strategies, pledge, start, past runs. Call `E.deal(past())` once when setup opens and keep it.

```text
New run
New York. The year is hidden. It could be any time since 1963.

+--------------------------------------------------------------+
| Buying a home                                                |
| You have $50,000. In 3 years you need $60,000 for a deposit. |
| Luck matters: in fewer than 1 in 10 starts since 1963, no    |
| split I tried got there.                                     |
+--------------------------------------------------------------+

1. The biggest fall you think you could live with
   Only a line on the chart. The run carries on if you pass it.
   [slider]  20%, or $10,000 of your first $50,000

2. Pick up to three strategies
   (cards as now)
   +-- This split: [High risk] ---------------------------------+
   | Reached $60,000   When it didn't,   Least it     Typical   |
   |                   typically         ended with   worst fall|
   | About 7 in 10     $6,314 short      $38,543      36%       |
   | From every month since 1963. ...                           |
   +------------------------------------------------------------+

3. When I'm down 10%, I will...   (as now)
[Start the 3 years]
```

| id | Heading | Sentence | Luck phrase |
|---|---|---|---|
| `home` | Buying a home | You have $50,000. In 3 years you need $60,000 for a deposit. | fewer than 1 in 10 |
| `cafe` | Opening a café | You have $50,000. In 5 years you need $75,000 to open it. | about 2 in 10 |
| `university` | Your child’s university | You have $50,000. In 10 years you need $125,000 to pay for it. | about 3 in 10 |

Luck line: `Luck matters: in {phrase} starts since 1963, no split I tried got there.`

**Summary panel.** `splitter(first, changed, ask)` passes `ask` to `E.outlook`. Setup uses `{amount, money: 50000, years}`.
- First label `Reached {amount}`. Value: exactly 1 `Every start`; exactly 0 `No start`; otherwise round to tenths: 0 `Fewer than 1 in 10`, 10 `Nearly every start`, else `About N in 10`. Never show a percentage here: the starts overlap, so it would look more exact than it is.
- `When it didn’t, typically`: `{short} short`. Leave it out when `short` is null.
- `Least it ended with`: `least`. `Typical worst fall`: `typical`.
- Setup footer: `From every month since 1963, left alone. Starts close together share most of the same years, so this is rough. Risk and worst fall are over 10 years.` Keep the existing "three strategies, the most you can hold" sentence after it.
- Make it shorter: tag and facts on one wrapping row, 8px padding, facts at 16px. Aim for under 110px at 960px wide.

Add "over 10 years" to the three risk band descriptions: `Usually falls less than 15% at worst over 10 years. Safer, not risk free.` / `Usually falls 15% to 30% at worst over 10 years.` / `Usually falls more than 30% at worst over 10 years.`

**10-month average card.** Add a third dim line to that card only: `From 1963 to 1986 it grew faster than Buy and hold. Since 1987 it has grown more slowly, with smaller falls.` (Checked: 11.3% a year against 9.9%, then 9.4% against 11.3%.) Don't limit or weaken the strategy.

**Past runs.** Columns: When, Need, Starting plan, Worst fall, Your limit, Ended with. Need shows `$60,000 in 3 years: got there` or `: fell short`. Entries without `need` show `None set`. Old entries still display; never delete or rewrite them.

### 4.2 The run

```text
Year 2 of 3                                     <- h1
$54,310                                         <- big number
You need $60,000. $5,690 to go, 14 months left.
$4,120 more to fall before you pass your limit.
[chart, with a dashed line at $60,000: "What you need"]
[Stop]  [ ] Faster

30/70             $18,409  34%   26% shares, the rest bonds
[shares+bonds bar on the chart's time scale]
10-month average  $20,642  38%   Waiting in cash
[####      ########   ##]
Cash              $5,000    9%   Earning interest
Dark: shares. Light: bonds. Empty: waiting in cash.
```

- Need line, always: `You need {amount}. {gap} to go, {time} left.` At or above it: `You need {amount} at the end. You’re {gap} above it now, with {time} left.` Before the first move: `Your strategies trade by themselves. You decide the split.` above it.
- Limit line, always: `{gap} more to fall before you pass your limit.` Past it, in the `bad` colour: `{fall} below your high, past the {limit} you said you could live with. The run carries on.`
- **Chart:** `chart` takes `years` and `need`. Year labels: each year when `years` is 5 or less, else every second. The scale always includes the need amount. Class `needline`, key `What you need`. Red circles only for `'pause'`; rename that key `Down another 10%`.
- **Lanes:** one row per strategy ever held in this run, in `E.RULES` order, then cash if its pot is over $1. Each is a text line plus an SVG with `viewBox="0 0 900 16"`, left 62 and right 10 as in `chart`, so time lines up. From the bottom, fill `min(shares, 1)` of the height with `var(--accent)`, then `bonds` in the same colour at 35% opacity. Outline the elapsed span in `var(--line)`. No red or green: being out of shares isn't good or bad. The SVG is `aria-hidden`; the text carries the meaning. Text for a strategy no longer held: `Not held now`. Delete the table, `r.last` and `r.lastDay`.
- **Pace:** days per tick = `Math.max(1, Math.round(span / 500))`, three times that when Faster is ticked. Tick stays 40ms. Don't slow down in falls.

### 4.3 Pauses

All three stop play. Same two buttons, same size and style, neither highlighted: `Keep my split` then `Change my split`. Hide the other controls. Keep plays on. The chart stays in view.

**Fall (`'pause'`)**, red left edge:
```text
Year 5 of 10: you’re down 20%
That’s $15,044 below your high of $75,221.
You’re still $10,177 above the $50,000 you started with.     (or: You’re now {x} below the $50,000 you started with.)
{need line}
{limit line}
Before this started you said: move some to cash. Your reason: “...”
```
**There (`'there'`)**, accent left edge:
```text
Year 2 of 3: you have what you need
You have $60,240 and you need $60,000 at the end, 11 months from now. It could grow, or fall back below.
```
**Halfway (`'half'`)**, accent left edge:
```text
Halfway: {time} left
{need line}
{limit line}
```
No advice in any of them, and nothing about what usually happens next.

**Changing.** As now (reason required, `Never mind` returns to the same pause with the same buttons), except:
- `ask` is `{amount, money: current value, days: r.end - r.day}`. Footer: `From the {value} you have now, over the {time} left, tried from every month since 1963. Rough. Risk and worst fall are over 10 years.`
- Hide the lanes while editing. Put focus on the `New split` heading and scroll it to the centre, so part of the chart stays visible.
- After saving, show `Your new split is in place.` If that one-day move itself returns a pause or the end, show that instead.

**End:** `Your 3 years are up`, then `You needed {amount}. You have {value}.` Button: `Reveal the years`.

### 4.4 Review

```text
Your 3 years were really
Feb 2004 to Feb 2007

Needed $60,000 for a home      Worst fall (your limit was 20%)
Got there, with $1,200 over    12.4%
(or: $3,100 short)

[chart with need line, years = r.years]
{story, using r.years}

Did your changes help?
You never changed your split.  /  Your changes left you $4,200 better off / worse off than leaving it alone.
- Mar 2005: changed to Cash 100%. “reason”
  It left you $4,200 worse off than carrying on without it, and made your worst fall 3 points smaller.
Each change is judged as if you’d made no more after it. One run is mostly luck: the same change could do the opposite in other years.
[table: You / Changed nothing / Plain mix]

Where each strategy hurt most, and why     (as now)

Was it you, or the times?
Of 425 splits I tried over these same years, 210 got to $60,000 and 180 of those stayed within your limit too.
Your starting split, left alone, did both in 11 of 20 separate 3-year stretches:
[grid]
```
(Numbers above are examples.)

- Verdict labels: `for a home`, `for the café`, `for university`. Exactly on the amount: `Got there exactly`.
- Fall part of each change: under half a point either way, `and barely changed your worst fall`; otherwise `and made your worst fall {n} point(s) deeper` or `smaller`. Money within $1: `It made no difference to your money`.
- If no split got there: `None of the {tried} splits I tried got to {amount} over these years. These were hard years for everyone.` Delete the "The best: ..." sentence: it reads as a recipe, and it's hindsight.
- Table colours: ended with is `good` when `met`, worst fall is `good` when `kept`.
- Grid labels: `Did both`, `Fell too far`, `Fell short`, `Fell too far and short`.
- Rough-numbers footnote and `New run` button stay.
- **Save** as now, adding fields: `{when, plan, limit, worst, money, pass, need: id, needed: amount, years, met}`. `pass` means met and within the limit. Append only, once per run.

### 4.5 Keys, focus, motion

- Build the buttons once per run and change their text and `hidden`, so focus survives Play and Stop. Play and Stop are the same element.
- On any pause and at the end, move focus to the `h1` (`tabIndex = -1`) so it's read out. Not on ordinary ticks. When a pause is answered with Keep, focus goes to the Play/Stop button.
- Space plays and stops. Ignore it when a button, input or label has focus (they handle it themselves), on key repeat, while editing, and **at a pause or the end**: a press meant as Stop must not answer the question. Prevent page scrolling when it's used. Use one `document.onkeydown`, and do nothing if the run is no longer on screen. Show `Space plays and stops` in dim text beside the controls.
- `prefers-reduced-motion: reduce`: no timer. The main button reads `Next 3 months` and moves 63 days, stopping at pauses. Hide Faster, the Space hint and `One quarter`. Otherwise `One quarter` stays as now.
- Don't put `aria-live` on anything that changes every tick.
- At 375px wide nothing scrolls sideways except tables.

## 5. Done when

**A:** all tests print as passing. **B:** `node --check` passes on `app.js`. Then the lead, in a separate browser profile so his saved runs aren't touched:
1. Plays each need to the end once and sees a fall pause, a halfway pause and a "there" pause.
2. At a pause, presses Space: nothing happens. Tabs to both buttons. Plays and stops with Space.
3. Changes the split twice; the review lists both and their amounts add up to the total.
4. Puts three old-shape entries in `localStorage.argusRuns`, finishes a run, and finds all three unchanged and displayed, with the new one added.
5. Turns on reduced motion: no moving line, everything reachable.
6. Checks light and dark, 960px and 375px, and an empty console.
7. No year or date appears anywhere before the reveal, apart from "since 1963" and the 1986/1987 note.
8. `git diff --stat` shows about 350 changed lines or fewer, in the four files only.

## 6. Not being built

| Idea | Why not |
|---|---|
| 2-year deposit, $54,000 | Cash alone gets there 67% of the time and most splits land between 72% and 82%, so choosing barely matters |
| 5-year $60,000, 10-year $80,000, living off it | The 10-month average alone wins 96%, 100% and 96% of the time |
| Resistance sheet | A second summary beside one that now answers "will it do the job?" |
| Pledge as an automatic rule | A strategy builder in disguise. The halfway pause gives one more chance to go back in |
| Slower play in falls | Buy and hold is over 5% down on 44% of days and Double shares on 70%, so it would mostly just be slow |
| Waiting for a 10% recovery before pausing again | Median 9 pauses to 6 for his kind of split, but it silently skips real 10% falls |
| Pauses tied to the limit | The limit line is always on screen now |
| Judging "keep" choices, or a change across all of history | There's no fair thing to compare keeping with. "This usually works" would teach a trading rule |
| Field notebook, note to self | Worth having only if he wants more runs. That's what this page is finding out |
| "I think I know this one" button | Ask him after the session |
| Removing Double shares | He asked for high risk. It gives different results: the most likely to reach $125,000 alone, and the worst when it misses |
| Limiting or handicapping the 10-month average | Dishonest. The needs and the note deal with it openly |
