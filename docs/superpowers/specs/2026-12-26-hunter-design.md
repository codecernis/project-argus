# Argus 5.9: a hunter's tool

Status: **waiting for Kyle's yes.** He picked the approach on 26 December 2026. Nothing is built.

## Why

Kyle, 26 December: "modularise the system so that an independant AI agent can use Argus as a tool for hunting while maintaining the same functions right now for humans", with "rich documentation if needed", and "I want the strategies to keep evolving so the hunters can find".

The agent thinks. Argus tests, remembers and judges. Still true: no score, no "buy", no advice, no trading.

## Goals

1. Any AI agent can use Argus knowing nothing beforehand.
2. Strategies evolve: each new one can be bred from earlier ones, over many sessions and by different agents.
3. A strategy that's called a catch has earned it.
4. The Mac app does what it does now, with the same numbers.

**Not in it:** an AI inside Argus, a chat box, a hunt that starts itself, new screens in the app, options (parked), intraday prices.

**It has failed if** it hands over lucky winners with confidence, or changes anything in Kyle's library without his say.

## Approaches

| | Trade-off |
|---|---|
| **A. One engine, two doors (picked)** | Smallest change and one set of numbers. Engine changes must keep both doors working |
| B. A separate hunter project | The app is barely touched, but two things must be kept in step |
| C. An always-on service | Best for many agents at once, but the app is rewired and something always runs |

How agents write strategies (Claude's call):

| | Trade-off |
|---|---|
| **Recipes: building blocks written as data (picked)** | Safe to run, can't see the future, easy to change and combine. Can only say what the blocks can say |
| Python files, as today | Can say anything, including "read the price files" or "delete a folder". Hard to breed |

## The parts

```
Mac app ── argus run / serve / try / compare / watch ─┐
                                                      ├─ engine ─┬─ Kyle's library
Agent ──── argus agent  or  argus mcp ── the door ────┘          └─ hunt library
```

| Part | Does |
|---|---|
| **The door** | One table of tools: name, description, inputs, function. Nothing else describes a tool, so the two ways in can't disagree |
| `argus agent <tool> '<json>'` | One question, one JSON answer, then exit. For agents with a command line |
| `argus mcp` | The same table over MCP, on standard input and output. For Claude and other apps |
| **Recipes** | Reads a recipe, checks it, and gives an ordinary `Strategy`, so the walk-forward test is unchanged |
| **The logbook** | Every recipe tried, its parents, its results. Only ever added to |
| **The exam** | The final test, on tickers and years the hunt never saw |

The app's own commands keep their inputs and outputs. The agent door doesn't use `talk.newest`, which skips older questions: on 26 December, a single question piped to `argus compare` got no answer 7 times in 8.

## The tools

| Tool | Does |
|---|---|
| `guide` | How to use Argus. With a topic: blocks, hunting, exam, reading results, limits |
| `search` | Finds tickers, as the app does |
| `test` | The full test of one ticker with Argus's strategies |
| `result` | A finished result: a summary, or one named part. Never the whole file, which is mostly daily prices |
| `try` | One strategy with chosen settings |
| `compare`, `mix` | As in the app |
| `start_hunt` | Opens a hunt with a goal in words. Returns its id and the open tickers |
| `propose` | Tests one recipe on the open tickers and logs it |
| `family` | The logbook: what's been tried, by parent, with results. Read before proposing |
| `examine` | Sends one recipe to the exam. Once only |
| `catches` | What passed, and how each has done since |

`test`, `try`, `compare` and `mix` use the hunt library, so nothing appears in the app. There's no tool to delete, to change Kyle's library or watchlists, or to keep a catch.

Every answer has the dates it covers, its warnings, and `next`: a sentence on what makes sense now. Every refusal says what was wrong and gives an input that would work.

## Recipes

```json
{"name": "Calm breakout",
 "why": "New highs matter more when prices are calm.",
 "parents": ["r12", "r31"],
 "settings": [{"high": 55, "low": 20}, {"high": 100, "low": 50}],
 "hold": {"latch": {"enter": {"above": ["price", {"highest_before": "$high"}]},
                    "leave": {"below": ["price", {"lowest_before": "$low"}]}}},
 "size": {"steady": 0.15}}
```

- **Values:** price, average, highest, lowest, price some days ago, RSI, swing (yearly volatility), volume against its average, month, days into and left in the month, plain numbers.
- **Rules:** above, below, and, or, not, latch (enter on one rule, leave on another), monthly (decide once a month), average of several rules.
- **Size:** all in, or steady risk.
- **Limits:** up to 5 settings, 12 blocks, and 300 days of looking back, because that's all the warm-up a test gets.
- Every block uses only that day and earlier. The two calendar blocks use the date, never a price.
- A price can only be compared with a price, so a rule such as "under 5 dollars" is refused.
- **The nine strategies become the first ancestors,** rewritten as recipes. Each must give the same positions as its Python version. That's also the test that the blocks work.

An agent that needs a missing block is told so, and the wish is logged. Adding a block is a code change that Kyle approves.

## Evolving

1. The agent reads `family`, then proposes a child: a number changed, a rule swapped, two parents joined, or something new.
2. Argus tests it on the open tickers and returns: how it did against holding on each, typical worst drop, trades a year, how it differs from its parents, and what happened in each five-year stretch.
3. It also says how many recipes this hunt has tried, and how many would beat 99% of random timings on a ticker by luck alone.
4. A recipe whose positions match an earlier one's at least 95% of the time is called a near copy. It's still logged.
5. The next agent, next week, starts from the same family.

There's one family, shared by every hunt, so evolution carries on. Argus never picks the next idea; the guide teaches good habits, such as saying why before testing, and preferring simple.

## The exam

**What's hidden.** Argus ships a basket of 48 tickers across shares, foreign shares, funds, commodities, crypto and currencies, chosen for variety before any recipe is run. 16 are hidden, taken evenly from each kind. On the 32 open ones, `propose` ends two years before the first hunt began. That date never moves.

**To pass, a recipe needs all three:**

1. On the 16 hidden tickers, it makes money on most and its average return for risk is above holding's.
2. That average beats enough shuffled copies of itself. A copy cuts the positions into stretches of about three months and reorders them the same way on every ticker, since tickers move together. Each copy pays the real recipe's trading costs, or the cuts would make it look worse than it is.
3. Over the hidden two years, it's better than holding for the risk on more than half of all 48.

**The bar rises with each exam.** Exam number k must have a chance of luck below 1% ÷ (k × (k + 1)): 0.5%, then 0.17%, then 0.08%. Added up forever, that's 1%. Trying ideas on open tickers is free, because the exam uses prices they never touched. Copies are added until there are at least 20 times as many as the bar needs.

**One go each.** The agent hears only passed or failed. Details would teach the next recipe the hidden answers. Kyle can see them with `argus catches --full`. A near copy of an examined recipe is refused.

**Then it's followed.** `catches` shows how each has done on prices after the day it passed, with a note that under a year means little. This is the only evidence nobody could have known in advance. It's worked out when asked for; nothing runs in the background.

## Keeping a catch

`argus keep r57` is a person's command and isn't in the door. It writes one ordinary file in `strategies/`, which the app picks up like any strategy Kyle adds. Until then the nine stay nine.

## What it can't promise

- **An agent already knows some history.** It has read that NVIDIA went up. Hidden tickers help; only following a catch forward settles it.
- **An agent with a command line could read the hidden prices** or use Kyle's commands. An agent with only the connector can't. The guide says not to, and the logbook can't prove it didn't.
- **The basket is made of survivors.** Yahoo has few prices for dead companies.
- **Most hunts will catch nothing.** The bar is meant to be hard, and it will turn down some good ideas too.

## Setting up

- `python-preference` changes from `only-system` to `system`, so uv fetches Python 3.14 where it's missing. Tried here on 26 December: the engine then starts in a Claude cloud session. A Mac that has it keeps using its own.
- A cloud agent also needs Yahoo's addresses allowed. This session's network refuses them.
- `AGENTS.md` at the top of the repo is one page: what Argus is, how to connect, and "call `guide`". The rest lives in `guide`, so agents without the repo get it too. The README gets a short section.
- MCP uses the official Python package, as an optional extra the app doesn't install.

## Order

1. **The door:** tools, `guide`, the hunt library, setup. Useful alone.
2. **Recipes, `family` and `propose`,** with the nine as ancestors.
3. **The exam, `catches` and `keep`.** Until this is done, `propose` says plainly that nothing has been proven.

## Done means

1. The app's commands give the same output as before on saved prices, for `run`, `try`, `compare`, mixes and `watch`. All existing tests pass.
2. After a full hunt, not one file in Kyle's library or `strategies/` has changed.
3. All nine recipes give the same positions as the Python versions on the test tickers, and pass the look-ahead check.
4. On made-up random prices, 200 random recipes sent to separate first exams pass about as often as the bar says. A planted real edge passes.
5. Both ways in give the same answer to the same question, and a single piped question is always answered.
6. A fresh agent given only the connector and "find a calmer way to hold shares" finishes a hunt without help, and reports the result honestly. Kyle reads the transcript.

## Claude's calls worth checking

1. Agents write recipes, not Python.
2. 48 tickers, 16 hidden, and two hidden years.
3. The agent only hears passed or failed.
4. 1% as the total chance of ever calling luck a catch.
5. Nothing new in the app yet. Seeing hunts there could come next.
6. This takes 5.9, and options goes to the ideas list.

## Left to the builder

File names, exact block names and JSON fields, the basket's tickers within the kinds above, speed, and the guide's wording.
