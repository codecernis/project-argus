# Handover: the next Argus, as of 2026-12-23

**Replaced later on 2026-12-23 by [the portfolio picker](2026-12-23-portfolio-picker.md).** Kept for its findings.

Start here. This replaces [the hidden-history idea](2026-12-22-hidden-history.md) as the direction. The older notes still hold the research.

## Where it stands
- **Kyle agreed the vision below on 2026-12-23:** "Yes, that sounds right. Its a handpicked portfolio that can have strategies slotted in".
- **Not approved yet:** building it. The last question to Kyle was whether to build this version as a throwaway page. They haven't answered.
- Not approved at all: changing the real app, merging, pushing, downloads.

## The vision
One portfolio, handpicked by Kyle, that they keep improving over months. Each pick has a strategy slotted in to run it. Its purpose is to prepare for a crisis in advance and measure how the build holds up.

1. **Six slots.** Each holds a ticker, a strategy and a share of the money.
2. **A turn is one crisis,** such as 2008, 2020, 2022 or a made-up future one. It isn't a stretch of months.
3. **See which slot broke and why,** with the world events of the time.
4. **Regear:** change something, save it as the next version, face the next crisis.
5. A "character" is a saved version of the build. Nothing is swapped mid-crisis, and there is no money goal.

Kyle's words behind it: "Thinking of my portfolio as one big build, and I want to prepare for it in advance"; "Im not looking to build a game, I want to build an app that lets me do this in a similar concept"; "select 10 tickers back in 2010 ... these 10 tickers might use different strategies"; "I want to examine each strategy on where it failed and why".

## The screen last shown (made-up results)
```
MY BUILD                             v3
[SPY 25% 10-month] [QQQ 15% Buy dips] [TLT 20% Hold]
[GLD 15% Hold]     [DBC 10% 10-month] [Cash 15%]
              [ Face next crisis ]
2008 ▓▓░░░   2020 ▓▓▓░░   2022 ▓░░░░
Broke first: TLT in 2022, rates jumped
```

## Proposed by Claude, not yet confirmed by Kyle
- Slot strategies work on one ticker: hold, 10-month average, buy the dip, step back. 60/40 becomes a starter build.
- Score every version on every crisis faced so far, so fixing one can't quietly ruin another. If you can see which crisis is coming you gear for that one, so some should be unseen.
- Show each build beside simply holding SPY. Handpicking invites hindsight.
- Start with the 11 saved tickers. Single companies come later, with a download list to approve.
- A new throwaway page. Leave `spike/index.html` and `spike/team.html` alone.

## Why earlier pages missed
| Page | What was wrong |
| --- | --- |
| Hidden-history run | "Quite entertaining", but it played itself, and nothing was handpicked |
| Workshop with three slots | "too word heavy and my eyes glaze over" |
| `spike/team.html` | "its lost its original vision": a game with a goal, three characters and swaps, and no strategies or tickers |

Liked along the way: watching it get built; best and worst case with reasons from world events; safe, medium and high risk labels.

## Kept for later
Pokedex-style pages for tickers and strategies; ticker search, download, update-all and bulk delete; roguelite starts with a home currency such as SGD. See `IDEAS.md`.

## What to build with
- Saved daily prices, read only: `~/Library/Application Support/Argus/prices/`, newest folder holding `SPY.csv`. SPY, QQQ, IWM, EFA, EEM, TLT, GLD, SLV, USO, DBC, BTC-USD. All but Bitcoin (2014-09) go back to 2006-04. `Close` leaves out dividends; `spike/make_team_data.py` shows how to add them. The folder also holds `status.json`.
- They cover 2007-09, the 2014-16 oil slump, 2020 and 2022. A 10-month average needs ten months of prices before a crisis: check this for 2007.
- Strategy rules: `spike/engine.js` and, read only, `~/developer/project/argus/strategies/`.
- Checked event dates: `EVENTS` and `TURNS` in `spike/app.js`.
- Node: `~/.local/share/mise/installs/node/26/bin/node`. Kyle's page runs from `spike/serve.py` on port 8765. Test on another port, because Kyle's saved runs live in the browser storage of 8765.
- Prices never go in git.

## Findings worth keeping
- Going to cash at every 10% fall was the worst habit tested ([round two](team/ROUND2.md)).
- No piece held up in 2008, 2020 and 2022 alike, and no six-slot build led in both halves of 2006-2026 ([round three](team/ROUND3.md); the second is the agent's figure, not rechecked).
- Monthly prices back to 1972 may be possible with six downloads, some with strict terms. Nothing was downloaded.

## Working with Kyle
- They want to be challenged: purpose first, walk through using it, define the key word.
- Few words on screen: shapes, icons, movement. Play it on screen before handing it over.
- `/buh` style was on in the last session. It doesn't carry over by itself.

## Next step
Ask Kyle for a yes or no on building the throwaway page above, then build it.
